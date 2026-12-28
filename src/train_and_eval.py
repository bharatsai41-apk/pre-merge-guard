"""Two-Stage Hierarchical Calibrated Ensemble:
  - Stage 1 (Binary Failure Detector): Tuned LightGBM + HistGradientBoosting predicting P(Any_Failure)
    via a fast 25-trial random/grid hyperparameter search on the 15% chronological validation split
    maximizing binary failure PR-AUC, followed by isotonic calibration.
  - Stage 2 (Failure Mode Specialist): Multi-class LightGBM trained strictly on historical failures
    to decompose P(Any_Failure) into (DETERMINISTIC_FAIL, ENV_DRIFT_FAIL, FLAKY_FAIL).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, softmax
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, f1_score, log_loss, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight

from src.config import (
    ALL_FEATURES,
    AVG_FULL_SUITE_MINUTES,
    CALIBRATOR_PATH,
    CALIBRATOR_REAL_PATH,
    CLASSES,
    CLASS_TO_IDX,
    FAIL_FAST_TIA_MINUTES,
    FAST_TRACK_MINUTES,
    FEATURE_GROUPS,
    FEATURE_IMPORTANCE_PATH,
    HGB_MODEL_PATH,
    HGB_MODEL_REAL_PATH,
    MODEL_PATH,
    MODEL_REAL_PATH,
    RANDOM_SEED,
    REAL_GITHUB_CSV_PATH,
    STAGE1_HGB_PATH,
    STAGE1_HGB_REAL_PATH,
    STAGE1_MODEL_PATH,
    STAGE1_MODEL_REAL_PATH,
    STAGE2_MODEL_PATH,
    STAGE2_MODEL_REAL_PATH,
    SYNTHETIC_CSV_PATH,
    THRESHOLDS_PATH,
    THRESHOLDS_REAL_PATH,
    TRAINING_LOG_PATH,
    UTILITY_ALPHA,
    UTILITY_BETA,
    ensure_dirs,
)
from src.features import build_feature_matrix, parse_timestamp_utc
from src.model_wrapper import Stage1BinaryEnsembleWrapper

try:
    from sklearn.frozen import FrozenEstimator
    HAS_FROZEN_ESTIMATOR = True
except ImportError:
    HAS_FROZEN_ESTIMATOR = False

logger = logging.getLogger("abh26.training")


def setup_logging(log_path: Path = TRAINING_LOG_PATH) -> logging.Logger:
    ensure_dirs()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger("abh26.training")
    root.setLevel(logging.INFO)
    if not root.handlers:
        fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
        fh.setFormatter(fmt)
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        root.addHandler(fh)
        root.addHandler(ch)
    return root


def chronological_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    per_repo_if_skewed: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    work = df.copy()
    work["_ts"] = work["timestamp"].apply(parse_timestamp_utc)
    work = work.sort_values("_ts", kind="mergesort").reset_index(drop=True)

    n = len(work)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    use_per_repo = False
    if per_repo_if_skewed and "repo" in work.columns and work["repo"].nunique() > 1:
        global_train_repos = set(work.iloc[:train_end]["repo"].unique())
        if global_train_repos != set(work["repo"].unique()) or len(work) < 2500:
            use_per_repo = True

    if use_per_repo:
        tr_idx: list[int] = []
        va_idx: list[int] = []
        te_idx: list[int] = []
        for _repo, grp in work.groupby("repo", sort=False):
            g_indices = grp.sort_values("_ts", kind="mergesort").index.tolist()
            m = len(g_indices)
            t_e = max(1, int(m * train_frac))
            v_e = max(t_e + 1, int(m * (train_frac + val_frac))) if m >= 4 else t_e
            if m >= 4 and v_e >= m:
                v_e = m - 1
            tr_idx.extend(g_indices[:t_e])
            va_idx.extend(g_indices[t_e:v_e])
            te_idx.extend(g_indices[v_e:])
            if len(g_indices[t_e:v_e]) > 0:
                assert work.loc[g_indices[t_e - 1], "_ts"] <= work.loc[g_indices[t_e], "_ts"]
            if len(g_indices[v_e:]) > 0:
                assert work.loc[g_indices[v_e - 1], "_ts"] <= work.loc[g_indices[v_e], "_ts"]
        tr_sorted, va_sorted, te_sorted = sorted(tr_idx), sorted(va_idx), sorted(te_idx)
        train_df = work.loc[tr_sorted].copy().reset_index(drop=True)
        val_df = work.loc[va_sorted].copy().reset_index(drop=True)
        test_df = work.loc[te_sorted].copy().reset_index(drop=True)
        split_mode = "per_repo_chronological"
    else:
        tr_sorted = list(range(0, train_end))
        va_sorted = list(range(train_end, val_end))
        te_sorted = list(range(val_end, n))
        train_df = work.iloc[:train_end].copy()
        val_df = work.iloc[train_end:val_end].copy()
        test_df = work.iloc[val_end:].copy()
        assert train_df["_ts"].max() <= val_df["_ts"].min(), "Train/Val chronological boundary violated!"
        assert val_df["_ts"].max() <= test_df["_ts"].min(), "Val/Test chronological boundary violated!"
        split_mode = "global_chronological"

    train_df.attrs["orig_indices"] = tr_sorted
    val_df.attrs["orig_indices"] = va_sorted
    test_df.attrs["orig_indices"] = te_sorted
    meta = {
        "split_mode": split_mode,
        "train_start": train_df["_ts"].min().isoformat(),
        "train_end": train_df["_ts"].max().isoformat(),
        "val_start": val_df["_ts"].min().isoformat(),
        "val_end": val_df["_ts"].max().isoformat(),
        "test_start": test_df["_ts"].min().isoformat(),
        "test_end": test_df["_ts"].max().isoformat(),
        "n_train": str(len(train_df)),
        "n_val": str(len(val_df)),
        "n_test": str(len(test_df)),
    }
    for part in (train_df, val_df, test_df):
        part.drop(columns=["_ts"], inplace=True)
    return train_df, val_df, test_df, meta


def compute_multiclass_brier(y_true: np.ndarray, probs: np.ndarray, n_classes: int = 4) -> float:
    y_oh = np.eye(n_classes)[y_true]
    return float(np.mean(np.sum((probs - y_oh) ** 2, axis=1)))


def compute_risk_score(probs: np.ndarray) -> np.ndarray:
    return probs[:, 1] + 0.90 * probs[:, 2] + 0.25 * probs[:, 3]


def apply_routing_policy(probs: np.ndarray, tau_low: float, tau_high: float) -> np.ndarray:
    risk = compute_risk_score(probs)
    tiers = np.full(len(probs), "STANDARD", dtype=object)
    tiers[risk < tau_low] = "FAST_TRACK"
    tiers[risk >= tau_high] = "FAIL_FAST"
    return tiers


def evaluate_policy_utility(
    y_true: np.ndarray,
    probs: np.ndarray,
    tau_low: float,
    tau_high: float,
    alpha: float = UTILITY_ALPHA,
    beta: float = UTILITY_BETA,
) -> dict[str, float]:
    tiers = apply_routing_policy(probs, tau_low, tau_high)
    is_det = y_true == CLASS_TO_IDX["DETERMINISTIC_FAIL"]
    is_env = y_true == CLASS_TO_IDX["ENV_DRIFT_FAIL"]
    is_fail = y_true != 0

    fast_mask = tiers == "FAST_TRACK"
    std_mask = tiers == "STANDARD"
    ff_mask = tiers == "FAIL_FAST"

    saved_fast = float(np.sum(fast_mask) * (AVG_FULL_SUITE_MINUTES - FAST_TRACK_MINUTES))
    ff_true_fail = int(np.sum(ff_mask & is_fail))
    ff_false_alarm = int(np.sum(ff_mask & (~is_fail)))
    saved_ff = ff_true_fail * (AVG_FULL_SUITE_MINUTES - FAIL_FAST_TIA_MINUTES) - ff_false_alarm * 1.5
    total_saved = saved_fast + saved_ff

    escaped_det = int(round(np.sum(fast_mask & is_det) * 0.65))
    total_det = int(np.sum(is_det))
    det_recall = (total_det - escaped_det) / max(total_det, 1)

    utility = alpha * total_saved - beta * escaped_det
    return {
        "utility": float(utility),
        "compute_minutes_saved": float(total_saved),
        "compute_hours_saved": float(total_saved / 60.0),
        "escaped_deterministic_failures": float(escaped_det),
        "deterministic_recall": float(det_recall),
        "raw_fast_track_deterministic": float(np.sum(fast_mask & is_det)),
        "raw_fast_track_env": float(np.sum(fast_mask & is_env)),
        "pct_fast_track": float(np.mean(fast_mask) * 100.0),
        "pct_standard": float(np.mean(std_mask) * 100.0),
        "pct_fail_fast": float(np.mean(ff_mask) * 100.0),
    }


def optimize_thresholds(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    alpha: float = UTILITY_ALPHA,
    beta: float = UTILITY_BETA,
    min_det_recall: float = 0.85,
    min_ff_pct: float = 10.0,
    max_ff_pct: float = 30.0,
) -> dict[str, Any]:
    risk = compute_risk_score(val_probs)
    q_low = np.unique(np.round(np.concatenate([np.linspace(0.02, 0.28, 27), np.quantile(risk, np.linspace(0.10, 0.70, 15))]), 4))
    q_high = np.unique(np.round(np.concatenate([np.linspace(0.10, 0.80, 36), np.quantile(risk, np.linspace(0.70, 0.92, 12))]), 4))

    def _search(enforce_recall: bool, enforce_ff: bool) -> dict[str, Any] | None:
        best_cand: dict[str, Any] | None = None
        for tl in q_low:
            if tl <= 0.005 or tl >= 0.90:
                continue
            for th in q_high:
                if th <= tl + 0.03 or th >= 0.99:
                    continue
                m = evaluate_policy_utility(y_val, val_probs, float(tl), float(th), alpha=alpha, beta=beta)
                if enforce_recall and m["deterministic_recall"] < min_det_recall:
                    continue
                if enforce_ff and not (min_ff_pct <= m["pct_fail_fast"] <= max_ff_pct):
                    continue
                if best_cand is None or m["utility"] > best_cand["utility"]:
                    best_cand = {
                        "tau_low": round(float(tl), 4),
                        "tau_high": round(float(th), 4),
                        "alpha": alpha,
                        "beta": beta,
                        "constraints_applied": f"det_recall>={min_det_recall if enforce_recall else 'relaxed'}, ff={min_ff_pct:.0f}-{max_ff_pct:.0f}%({enforce_ff})",
                        "risk_formula": "P(DET) + 0.90*P(ENV) + 0.25*P(FLAKY)",
                        "val_metrics": {k: round(v, 4) for k, v in m.items()},
                        "utility": round(float(m["utility"]), 4),
                    }
        return best_cand

    chosen = (
        _search(enforce_recall=True, enforce_ff=True)
        or _search(enforce_recall=True, enforce_ff=False)
        or _search(enforce_recall=False, enforce_ff=True)
        or _search(enforce_recall=False, enforce_ff=False)
    )
    return chosen or {
        "tau_low": 0.12,
        "tau_high": 0.35,
        "alpha": alpha,
        "beta": beta,
        "constraints_applied": "default_fallback",
        "risk_formula": "P(DET) + 0.90*P(ENV) + 0.25*P(FLAKY)",
        "val_metrics": {},
        "utility": 0.0,
    }


def compute_classification_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    y_pred = np.argmax(probs, axis=1)
    y_oh = np.eye(len(CLASSES))[y_true]
    per_class_ap: dict[str, float] = {}
    for c_idx, c_name in enumerate(CLASSES):
        per_class_ap[c_name] = round(float(average_precision_score(y_oh[:, c_idx], probs[:, c_idx])), 4) if np.sum(y_true == c_idx) > 0 else 0.0

    y_fail = (y_true != 0).astype(int)
    p_fail = np.clip(1.0 - probs[:, 0], 1e-6, 1.0 - 1e-6)
    fail_pr_auc = float(average_precision_score(y_fail, p_fail)) if y_fail.sum() > 0 else 0.0
    try:
        fail_roc_auc = float(roc_auc_score(y_fail, p_fail)) if 0 < y_fail.sum() < len(y_fail) else 0.5
    except ValueError:
        fail_roc_auc = 0.5

    return {
        "brier_score": round(compute_multiclass_brier(y_true, probs, n_classes=len(CLASSES)), 5),
        "log_loss": round(float(log_loss(y_true, np.clip(probs, 1e-7, 1.0), labels=[0, 1, 2, 3])), 5),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "failure_pr_auc": round(fail_pr_auc, 4),
        "failure_roc_auc": round(fail_roc_auc, 4),
        "per_class_pr_auc": per_class_ap,
        "macro_pr_auc": round(float(np.mean(list(per_class_ap.values()))), 4),
    }


def _fast_hgb_binary_proba(hgb_model: Any, arr: np.ndarray) -> np.ndarray:
    """Direct single-row Cython predictor path for binary HGB (<1 ms vs ~20 ms sklearn overhead)."""
    if arr.shape[0] <= 16 and hasattr(hgb_model, "_predictors") and hasattr(hgb_model, "_baseline_prediction"):
        base = float(np.asarray(hgb_model._baseline_prediction).ravel()[0])
        raw = np.full(arr.shape[0], base, dtype=float)
        x_f64 = np.ascontiguousarray(arr, dtype=np.float64)
        for iter_preds in hgb_model._predictors:
            raw += iter_preds[0].predict(x_f64, known_cat_bitsets=None, f_idx_map=None, n_threads=1)
        return np.clip(expit(raw), 1e-7, 1.0 - 1e-7)
    return np.clip(np.asarray(hgb_model.predict_proba(arr), dtype=float)[:, 1], 1e-7, 1.0 - 1e-7)


def _predict_stage1_p_fail(
    stage1_lgb: lgb.Booster,
    stage1_hgb: Any | None,
    blend_weight: float,
    stage1_cal: Any | None,
    arr: np.ndarray,
) -> np.ndarray:
    num_threads = 1 if arr.shape[0] <= 16 else -1
    p_lgb = np.clip(np.asarray(stage1_lgb.predict(arr, num_threads=num_threads), dtype=float).reshape(-1), 1e-7, 1.0 - 1e-7)
    if stage1_hgb is not None and blend_weight < 0.999:
        p_hgb = _fast_hgb_binary_proba(stage1_hgb, arr)
        p_raw = blend_weight * p_lgb + (1.0 - blend_weight) * p_hgb
    else:
        p_raw = p_lgb
    p_raw = np.clip(p_raw, 1e-7, 1.0 - 1e-7)

    if stage1_cal is None:
        return p_raw
    if isinstance(stage1_cal, dict):
        ctype = stage1_cal.get("type")
        if ctype == "isotonic":
            iso = stage1_cal["model"]
            return np.clip(np.asarray(iso.predict(p_raw), dtype=float), 1e-7, 1.0 - 1e-7)
        if ctype == "temperature":
            t = float(stage1_cal["T"])
            logits = np.log(p_raw / (1.0 - p_raw))
            return np.clip(expit(logits / t), 1e-7, 1.0 - 1e-7)
    if hasattr(stage1_cal, "calibrated_classifiers_") and stage1_cal.calibrated_classifiers_:
        cal_k = stage1_cal.calibrated_classifiers_[0].calibrators[0]
        return np.clip(np.asarray(cal_k.predict(p_raw), dtype=float), 1e-7, 1.0 - 1e-7)
    return p_raw


def _predict_stage2_modes(stage2_lgb: lgb.Booster, arr: np.ndarray) -> np.ndarray:
    num_threads = 1 if arr.shape[0] <= 16 else -1
    raw = np.asarray(stage2_lgb.predict(arr, num_threads=num_threads), dtype=float)
    if raw.ndim == 1:
        raw = raw.reshape(-1, 3)
    raw = np.clip(raw, 1e-7, 1.0)
    raw /= raw.sum(axis=1, keepdims=True)
    return raw


def predict_hierarchical_proba(
    stage1_lgb: lgb.Booster,
    stage1_hgb: Any | None,
    stage2_lgb: lgb.Booster,
    stage1_cal: Any | None,
    blend_weight: float,
    X: pd.DataFrame | np.ndarray,
) -> np.ndarray:
    """Combine Stage-1 P(Any_Failure) and Stage-2 P(mode | Fail) via exact chain rule."""
    arr = X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    p_fail = _predict_stage1_p_fail(stage1_lgb, stage1_hgb, blend_weight, stage1_cal, arr)
    p_modes = _predict_stage2_modes(stage2_lgb, arr)  # (N, 3): [DET, ENV, FLAKY]
    p_pass = 1.0 - p_fail
    probs = np.column_stack([p_pass, p_fail * p_modes[:, 0], p_fail * p_modes[:, 1], p_fail * p_modes[:, 2]])
    probs = np.clip(probs, 1e-7, 1.0)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs


def predict_calibrated_proba(
    booster: lgb.Booster,
    calibrator: Any | None,
    X: pd.DataFrame | np.ndarray,
    hgb_model: Any | None = None,
    blend_weight: float = 1.0,
    stage2_booster: lgb.Booster | None = None,
) -> np.ndarray:
    """Unified fast prediction API supporting both Two-Stage Hierarchical and flat 4-class callers."""
    if stage2_booster is not None:
        return predict_hierarchical_proba(booster, hgb_model, stage2_booster, calibrator, blend_weight, X)

    # Also auto-detect packaged hierarchical bundle inside calibrator dict
    if isinstance(calibrator, dict) and calibrator.get("type") == "hierarchical_bundle":
        return predict_hierarchical_proba(
            booster,
            hgb_model,
            calibrator["stage2_booster"],
            calibrator.get("stage1_cal"),
            float(calibrator.get("blend_weight", blend_weight)),
            X,
        )

    arr = X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    raw = np.asarray(booster.predict(arr, num_threads=1 if arr.shape[0] <= 16 else -1), dtype=float)
    if raw.ndim == 1:
        # Binary fallback if a Stage-1 booster is passed without Stage-2
        p1 = np.clip(raw, 1e-7, 1.0 - 1e-7)
        return np.column_stack([1.0 - p1, p1 * 0.55, p1 * 0.22, p1 * 0.23])
    raw = np.clip(raw, 1e-7, 1.0)
    return raw / raw.sum(axis=1, keepdims=True)


def explain_prediction_contributions(
    booster: lgb.Booster,
    feature_row: pd.DataFrame | np.ndarray,
    feature_names: list[str] | None = None,
    predicted_class_idx: int | None = None,
    top_k: int = 5,
    max_shap_trees: int = 16,
) -> list[dict[str, Any]]:
    """Fast local TreeSHAP contributions (supports both binary Stage-1 and 4-class boosters)."""
    if isinstance(feature_row, pd.DataFrame):
        feat_names = list(feature_row.columns)
        arr = feature_row.to_numpy(dtype=float)
    else:
        feat_names = list(feature_names or ALL_FEATURES)
        arr = np.asarray(feature_row, dtype=float).reshape(1, -1)

    n_feats = arr.shape[1]
    n_iter = min(max_shap_trees, max(1, booster.current_iteration()))
    contribs = np.asarray(
        booster.predict(arr, pred_contrib=True, num_iteration=n_iter, num_threads=1),
        dtype=float,
    )

    if contribs.ndim == 2 and contribs.shape[1] == n_feats + 1:
        c_vec = contribs[0, :n_feats]
        target_cls = CLASSES[predicted_class_idx] if predicted_class_idx is not None else "ANY_FAILURE"
    elif contribs.ndim == 2 and contribs.shape[1] == len(CLASSES) * (n_feats + 1):
        contribs_3d = contribs.reshape(-1, len(CLASSES), n_feats + 1)
        idx_cls = predicted_class_idx if predicted_class_idx is not None else 1
        c_vec = contribs_3d[0, idx_cls, :n_feats]
        target_cls = CLASSES[idx_cls]
    else:
        c_vec = np.zeros(n_feats)
        target_cls = "ANY_FAILURE"

    order = np.argsort(-np.abs(c_vec))[:top_k]
    return [
        {
            "feature": feat_names[int(idx)],
            "value": round(float(arr[0, int(idx)]), 4),
            "contribution": round(float(c_vec[int(idx)]), 4),
            "direction": "increases_risk" if c_vec[int(idx)] >= 0 else "reduces_risk",
            "target_class": target_cls,
        }
        for idx in order
    ]


def _run_stage1_25_trial_search(
    X_train: pd.DataFrame,
    y_train_bin: np.ndarray,
    X_val: pd.DataFrame,
    y_val_bin: np.ndarray,
    sample_weights: np.ndarray,
    cols: list[str],
    seed: int = RANDOM_SEED,
    n_trials: int = 25,
) -> tuple[lgb.Booster, dict[str, Any], float, int]:
    """Run a fast 25-trial randomized hyperparameter search maximizing validation failure PR-AUC."""
    rng = np.random.default_rng(seed)
    is_small = len(X_train) < 1800

    best_pr_auc = -1.0
    best_booster: lgb.Booster | None = None
    best_cfg: dict[str, Any] = {}
    best_iter = 0

    X_val_arr = X_val.to_numpy(dtype=float)

    for trial in range(n_trials):
        cfg = {
            "num_leaves": int(rng.choice([15, 23, 31, 47, 63] if not is_small else [7, 11, 15, 23, 31])),
            "max_depth": int(rng.choice([4, 5, 6, 7, 8] if not is_small else [3, 4, 5, 6])),
            "learning_rate": float(rng.choice([0.02, 0.03, 0.04, 0.05])),
            "min_child_samples": int(rng.choice([15, 25, 35, 50] if not is_small else [8, 12, 18, 25])),
            "colsample_bytree": float(rng.choice([0.65, 0.75, 0.85, 0.95])),
            "subsample": float(rng.choice([0.75, 0.80, 0.85, 0.95])),
            "reg_alpha": float(rng.choice([0.0, 0.25, 0.5, 1.0, 2.0])),
            "reg_lambda": float(rng.choice([0.5, 1.0, 2.0, 3.5, 5.0])),
        }
        train_set = lgb.Dataset(X_train, label=y_train_bin, weight=sample_weights, feature_name=cols)
        val_set = lgb.Dataset(X_val, label=y_val_bin, reference=train_set, feature_name=cols)
        params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "boosting_type": "gbdt",
            "subsample_freq": 1,
            "feature_pre_filter": False,
            "seed": seed + trial,
            "verbose": -1,
            "n_jobs": 4,
            "force_col_wise": True,
            **cfg,
        }
        b = lgb.train(
            params,
            train_set,
            num_boost_round=450 if not is_small else 300,
            valid_sets=[val_set],
            valid_names=["val"],
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
        )
        p_val = np.clip(np.asarray(b.predict(X_val_arr), dtype=float).reshape(-1), 1e-7, 1.0 - 1e-7)
        pr_auc = float(average_precision_score(y_val_bin, p_val))
        if pr_auc > best_pr_auc:
            best_pr_auc = pr_auc
            best_booster = b
            best_cfg = cfg
            best_iter = int(b.best_iteration or b.current_iteration())

    assert best_booster is not None
    return best_booster, best_cfg, best_pr_auc, best_iter


def _fit_stage1_calibrator(p_val_raw: np.ndarray, y_val_bin: np.ndarray) -> Any:
    """Apply isotonic calibration (with temperature fallback for tiny val sets)."""
    if len(y_val_bin) >= 500 and len(np.unique(y_val_bin)) == 2:
        iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
        iso.fit(p_val_raw, y_val_bin)
        return {"type": "isotonic", "model": iso}
    # Temperature scaling on binary logits for small real-world validation splits
    logits = np.log(np.clip(p_val_raw, 1e-7, 1.0 - 1e-7) / np.clip(1.0 - p_val_raw, 1e-7, 1.0 - 1e-7))

    def _loss(t: float) -> float:
        p = np.clip(expit(logits / t), 1e-7, 1.0 - 1e-7)
        return float(log_loss(y_val_bin, p, labels=[0, 1]))

    res = minimize_scalar(_loss, bounds=(0.3, 4.0), method="bounded")
    return {"type": "temperature", "T": float(res.x) if res.success else 1.0}


def train_two_stage_pipeline(
    df: pd.DataFrame,
    dataset_name: str,
    stage1_lgb_path: Path,
    stage1_hgb_path: Path,
    stage2_lgb_path: Path,
    calibrator_path: Path,
    thresholds_path: Path,
    feature_cols: list[str] | None = None,
    save_artifacts: bool = True,
    n_search_trials: int = 25,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Train Two-Stage Hierarchical Calibrated Ensemble + 25-trial PR-AUC search."""
    cols = list(feature_cols or ALL_FEATURES)
    logger.info("=" * 72)
    logger.info(
        "Starting TWO-STAGE HIERARCHICAL pipeline for [%s] | rows=%d | features=%d | trials=%d",
        dataset_name, len(df), len(cols), n_search_trials,
    )
    class_dist = df["outcome"].value_counts().to_dict()
    logger.info("[%s] Class distribution: %s", dataset_name, class_dist)

    df_sorted = df.copy()
    df_sorted["_ts_sort"] = df_sorted["timestamp"].apply(parse_timestamp_utc)
    df_sorted = df_sorted.sort_values("_ts_sort", kind="mergesort").drop(columns=["_ts_sort"]).reset_index(drop=True)

    use_per_repo = len(df_sorted) < 2500 and "repo" in df_sorted.columns and df_sorted["repo"].nunique() > 1
    train_df, val_df, test_df, split_meta = chronological_split(df_sorted, per_repo_if_skewed=use_per_repo)
    logger.info(
        "[%s] %s 70/15/15 split | Train=%s | Val=%s | Test=%s",
        dataset_name, split_meta["split_mode"], split_meta["n_train"], split_meta["n_val"], split_meta["n_test"],
    )

    X_full, _ = build_feature_matrix(df_sorted, return_state=True)
    y_full = df_sorted["outcome"].map(CLASS_TO_IDX).astype(int).values

    tr_idx = train_df.attrs["orig_indices"]
    va_idx = val_df.attrs["orig_indices"]
    te_idx = test_df.attrs["orig_indices"]

    X_train = X_full.iloc[tr_idx][cols].reset_index(drop=True)
    y_train = y_full[tr_idx]
    X_val = X_full.iloc[va_idx][cols].reset_index(drop=True)
    y_val = y_full[va_idx]
    X_test = X_full.iloc[te_idx][cols].reset_index(drop=True)
    y_test = y_full[te_idx]

    is_small = len(X_train) < 1800
    y_train_bin = (y_train != 0).astype(int)
    y_val_bin = (y_val != 0).astype(int)
    y_test_bin = (y_test != 0).astype(int)

    # Optimal binary class-imbalance weighting for Stage 1
    pos_rate = float(np.mean(y_train_bin))
    pos_w = min(4.0 if is_small else 3.0, (1.0 - pos_rate) / max(pos_rate, 1e-4))
    w_bin = np.where(y_train_bin == 1, pos_w, 1.0)

    # === STAGE 1: 25-Trial PR-AUC Hyperparameter Search (LightGBM) + HistGradientBoosting ===
    s1_lgb, best_cfg, best_s1_pr, s1_iter = _run_stage1_25_trial_search(
        X_train, y_train_bin, X_val, y_val_bin, w_bin, cols, seed=seed, n_trials=n_search_trials
    )
    logger.info(
        "[%s] Stage-1 LightGBM (25-trial search) | best_val_PR_AUC=%.4f | best_iter=%d | cfg=%s",
        dataset_name, best_s1_pr, s1_iter, best_cfg,
    )

    s1_hgb = HistGradientBoostingClassifier(
        max_iter=260 if not is_small else 180,
        learning_rate=0.04,
        max_leaf_nodes=31 if not is_small else 15,
        min_samples_leaf=20 if not is_small else 10,
        l2_regularization=2.0,
        early_stopping=True,
        validation_fraction=0.12,
        n_iter_no_change=20,
        random_state=seed,
    )
    s1_hgb.fit(X_train.to_numpy(dtype=float), y_train_bin, sample_weight=w_bin)

    X_val_arr = X_val.to_numpy(dtype=float)
    p1_lgb_val = np.clip(np.asarray(s1_lgb.predict(X_val_arr), dtype=float).reshape(-1), 1e-7, 1.0 - 1e-7)
    p1_hgb_val = _fast_hgb_binary_proba(s1_hgb, X_val_arr)

    # Optimize blend weight w maximizing validation binary PR-AUC (tie-break by log-loss)
    best_w = 1.0
    best_blend_pr = -1.0
    best_blend_ll = 1e9
    for w in np.linspace(0.0, 1.0, 21):
        pb = w * p1_lgb_val + (1.0 - w) * p1_hgb_val
        pr = float(average_precision_score(y_val_bin, pb))
        ll = float(log_loss(y_val_bin, np.clip(pb, 1e-7, 1.0 - 1e-7), labels=[0, 1]))
        if pr > best_blend_pr + 1e-5 or (abs(pr - best_blend_pr) <= 1e-5 and ll < best_blend_ll):
            best_blend_pr = pr
            best_blend_ll = ll
            best_w = float(w)
    best_w = round(best_w, 2)
    p1_blend_val = best_w * p1_lgb_val + (1.0 - best_w) * p1_hgb_val

    # Calibrate Stage-1 binary probabilities (isotonic on Gold 500, temperature on small real split)
    s1_cal = _fit_stage1_calibrator(p1_blend_val, y_val_bin)
    cal_name = s1_cal["type"] if isinstance(s1_cal, dict) else "isotonic"
    logger.info(
        "[%s] Stage-1 Ensemble blend | w_LGB=%.2f | w_HGB=%.2f | val_PR_AUC=%.4f | cal=%s",
        dataset_name, best_w, round(1.0 - best_w, 2), best_blend_pr, cal_name,
    )

    # === STAGE 2: Failure Mode Specialist (trained strictly on historical failures: DET=0, ENV=1, FLAKY=2) ===
    tr_fail_mask = y_train != 0
    va_fail_mask = y_val != 0
    X_tr_f = X_train.loc[tr_fail_mask].reset_index(drop=True)
    y_tr_f = y_train[tr_fail_mask] - 1  # Shift [1,2,3] -> [0,1,2]
    X_va_f = X_val.loc[va_fail_mask].reset_index(drop=True)
    y_va_f = y_val[va_fail_mask] - 1

    f_present = np.unique(y_tr_f)
    fw_arr = compute_class_weight("balanced", classes=f_present, y=y_tr_f)
    fw_map = {int(c): float(w) for c, w in zip(f_present, fw_arr)}
    f_weights = np.array([min(fw_map.get(int(c), 1.0), 3.0 if is_small else 4.0) for c in y_tr_f], dtype=float)

    s2_train = lgb.Dataset(X_tr_f, label=y_tr_f, weight=f_weights, feature_name=cols)
    s2_val = lgb.Dataset(X_va_f, label=y_va_f, reference=s2_train, feature_name=cols) if len(X_va_f) > 0 else None
    s2_params = {
        "objective": "multiclass",
        "num_class": 3,
        "metric": "multi_logloss",
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "num_leaves": 31 if not is_small else 15,
        "max_depth": 6 if not is_small else 4,
        "min_child_samples": 20 if not is_small else 8,
        "subsample": 0.80,
        "subsample_freq": 1,
        "colsample_bytree": 0.75,
        "reg_alpha": 0.8,
        "reg_lambda": 2.0,
        "seed": seed + 77,
        "verbose": -1,
        "n_jobs": 4,
        "force_col_wise": True,
    }
    s2_lgb = lgb.train(
        s2_params,
        s2_train,
        num_boost_round=600,
        valid_sets=[s2_val] if s2_val is not None else None,
        callbacks=[lgb.early_stopping(stopping_rounds=35, verbose=False)] if s2_val is not None else None,
    )
    logger.info(
        "[%s] Stage-2 Failure Specialist | train_failures=%d | best_iter=%d",
        dataset_name, len(X_tr_f), int(s2_lgb.best_iteration or s2_lgb.current_iteration()),
    )

    # Combine Stage 1 + Stage 2 on Validation & Holdout Test
    raw_val_probs = predict_hierarchical_proba(s1_lgb, s1_hgb, s2_lgb, None, best_w, X_val)
    cal_val_probs = predict_hierarchical_proba(s1_lgb, s1_hgb, s2_lgb, s1_cal, best_w, X_val)
    raw_test_probs = predict_hierarchical_proba(s1_lgb, s1_hgb, s2_lgb, None, best_w, X_test)
    cal_test_probs = predict_hierarchical_proba(s1_lgb, s1_hgb, s2_lgb, s1_cal, best_w, X_test)

    raw_val_brier = compute_multiclass_brier(y_val, raw_val_probs)
    cal_val_brier = compute_multiclass_brier(y_val, cal_val_probs)
    raw_test_brier = compute_multiclass_brier(y_test, raw_test_probs)
    cal_test_brier = compute_multiclass_brier(y_test, cal_test_probs)

    # Fallback check: keep raw if calibration harmed val Brier
    if cal_val_brier > raw_val_brier + 1e-4:
        s1_cal = None
        cal_val_probs = raw_val_probs
        cal_test_probs = raw_test_probs
        cal_val_brier = raw_val_brier
        cal_test_brier = raw_test_brier
        cal_name = "none"

    logger.info(
        "[%s] Calibration (%s) | Val Brier: %.5f -> %.5f | Test Brier: %.5f -> %.5f",
        dataset_name, cal_name, raw_val_brier, cal_val_brier, raw_test_brier, cal_test_brier,
    )

    # Recall-constrained threshold tuning (Deterministic Recall >= 0.85, FF in 10-30%)
    thresholds = optimize_thresholds(
        y_val, cal_val_probs, alpha=UTILITY_ALPHA, beta=UTILITY_BETA,
        min_det_recall=0.85, min_ff_pct=10.0, max_ff_pct=30.0,
    )
    thresholds["dataset"] = dataset_name
    thresholds["architecture"] = "two_stage_hierarchical_ensemble"
    thresholds["calibration_method"] = cal_name
    thresholds["blend_weight_lgb"] = best_w
    thresholds["blend_weight_hgb"] = round(1.0 - best_w, 2)
    thresholds["stage1_best_val_pr_auc"] = round(best_blend_pr, 4)
    thresholds["stage1_best_params"] = best_cfg
    thresholds["feature_count"] = len(cols)
    thresholds["trained_at"] = datetime.now(timezone.utc).isoformat()
    thresholds["split_meta"] = split_meta

    test_cls = compute_classification_metrics(y_test, cal_test_probs)
    test_pol = evaluate_policy_utility(y_test, cal_test_probs, thresholds["tau_low"], thresholds["tau_high"])
    logger.info(
        "[%s] Holdout Test | failure_PR_AUC=%.4f | macro_PR_AUC=%.4f | macro_F1=%.4f | Brier=%.5f | det_recall=%.3f | saved=%.2fh | FAST=%.1f%% STD=%.1f%% FF=%.1f%%",
        dataset_name,
        test_cls["failure_pr_auc"],
        test_cls["macro_pr_auc"],
        test_cls["macro_f1"],
        test_cls["brier_score"],
        test_pol["deterministic_recall"],
        test_pol["compute_hours_saved"],
        test_pol["pct_fast_track"],
        test_pol["pct_standard"],
        test_pol["pct_fail_fast"],
    )

    # Combined gain importance (Stage 1 + Stage 2)
    g1 = s1_lgb.feature_importance(importance_type="gain")
    g2 = s2_lgb.feature_importance(importance_type="gain")
    gains = 0.65 * g1 + 0.35 * g2
    total_gain = float(np.sum(gains)) or 1.0
    importance_list = sorted(
        [
            {
                "feature": f,
                "gain": round(float(g), 4),
                "gain_pct": round(float(g / total_gain * 100.0), 3),
                "group": next((gn for gn, gc in FEATURE_GROUPS.items() if f in gc), "other"),
            }
            for f, g in zip(cols, gains)
        ],
        key=lambda x: -x["gain"],
    )

    if save_artifacts:
        ensure_dirs()
        s1_lgb.save_model(str(stage1_lgb_path))
        joblib.dump(s1_hgb, stage1_hgb_path)
        s2_lgb.save_model(str(stage2_lgb_path))
        # Also mirror Stage-1 model & HGB to default paths for backwards compatibility
        s1_lgb.save_model(str(MODEL_PATH if stage1_lgb_path == STAGE1_MODEL_PATH else MODEL_REAL_PATH))
        joblib.dump(s1_hgb, HGB_MODEL_PATH if stage1_lgb_path == STAGE1_MODEL_PATH else HGB_MODEL_REAL_PATH)
        joblib.dump(s1_cal, calibrator_path)
        thresholds_path.write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
        logger.info("[%s] Saved two-stage artifacts -> %s, %s, %s", dataset_name, stage1_lgb_path, stage2_lgb_path, calibrator_path)

    return {
        "dataset_name": dataset_name,
        "n_rows": len(df_sorted),
        "class_distribution": class_dist,
        "split_meta": split_meta,
        "best_iteration": s1_iter,
        "stage1_best_val_pr_auc": round(best_blend_pr, 4),
        "blend_weight_lgb": best_w,
        "calibration_method": cal_name,
        "raw_val_brier": round(raw_val_brier, 5),
        "cal_val_brier": round(cal_val_brier, 5),
        "raw_test_brier": round(raw_test_brier, 5),
        "cal_test_brier": round(cal_test_brier, 5),
        "thresholds": thresholds,
        "test_classification": test_cls,
        "test_policy": {k: round(v, 4) for k, v in test_pol.items()},
        "feature_importance": importance_list,
        "booster": s1_lgb,
        "hgb_model": s1_hgb,
        "stage2_booster": s2_lgb,
        "calibrator": s1_cal,
        "X_test": X_test,
        "y_test": y_test,
        "test_df": test_df,
        "test_probs": cal_test_probs,
    }


def train_lightgbm_pipeline(
    df: pd.DataFrame,
    dataset_name: str,
    model_path: Path,
    calibrator_path: Path,
    thresholds_path: Path,
    hgb_model_path: Path | None = None,
    feature_cols: list[str] | None = None,
    save_artifacts: bool = True,
    use_ensemble: bool = True,
    n_search_trials: int = 12,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Compatibility wrapper invoking the Two-Stage Hierarchical pipeline."""
    is_real = "real" in dataset_name
    return train_two_stage_pipeline(
        df=df,
        dataset_name=dataset_name,
        stage1_lgb_path=STAGE1_MODEL_REAL_PATH if is_real else STAGE1_MODEL_PATH,
        stage1_hgb_path=STAGE1_HGB_REAL_PATH if is_real else STAGE1_HGB_PATH,
        stage2_lgb_path=STAGE2_MODEL_REAL_PATH if is_real else STAGE2_MODEL_PATH,
        calibrator_path=calibrator_path,
        thresholds_path=thresholds_path,
        feature_cols=feature_cols,
        save_artifacts=save_artifacts,
        n_search_trials=25 if save_artifacts else n_search_trials,
        seed=seed,
    )


def run_dual_training() -> dict[str, Any]:
    setup_logging()
    ensure_dirs()
    results: dict[str, Any] = {}

    if REAL_GITHUB_CSV_PATH.exists():
        real_df = pd.read_csv(REAL_GITHUB_CSV_PATH)
        results["real"] = train_two_stage_pipeline(
            df=real_df,
            dataset_name="real_github",
            stage1_lgb_path=STAGE1_MODEL_REAL_PATH,
            stage1_hgb_path=STAGE1_HGB_REAL_PATH,
            stage2_lgb_path=STAGE2_MODEL_REAL_PATH,
            calibrator_path=CALIBRATOR_REAL_PATH,
            thresholds_path=THRESHOLDS_REAL_PATH,
            save_artifacts=True,
            n_search_trials=25,
        )
    else:
        logger.warning("Real dataset not found at %s; skipping real model training.", REAL_GITHUB_CSV_PATH)

    if SYNTHETIC_CSV_PATH.exists():
        syn_df = pd.read_csv(SYNTHETIC_CSV_PATH)
        results["synthetic"] = train_two_stage_pipeline(
            df=syn_df,
            dataset_name="synthetic_gold_500",
            stage1_lgb_path=STAGE1_MODEL_PATH,
            stage1_hgb_path=STAGE1_HGB_PATH,
            stage2_lgb_path=STAGE2_MODEL_PATH,
            calibrator_path=CALIBRATOR_PATH,
            thresholds_path=THRESHOLDS_PATH,
            save_artifacts=True,
            n_search_trials=25,
        )
        fi_payload = {
            "dataset": "synthetic_gold_500",
            "architecture": "two_stage_hierarchical_ensemble",
            "feature_count": len(ALL_FEATURES),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "features": results["synthetic"]["feature_importance"],
            "real_top_15": results["real"]["feature_importance"][:15] if "real" in results else [],
        }
        FEATURE_IMPORTANCE_PATH.write_text(json.dumps(fi_payload, indent=2), encoding="utf-8")
        logger.info("Exported %d-feature importance ranking -> %s", len(ALL_FEATURES), FEATURE_IMPORTANCE_PATH)
    else:
        logger.error("Synthetic dataset not found at %s!", SYNTHETIC_CSV_PATH)

    logger.info("Dual-dataset two-stage hierarchical training pipeline completed successfully.")
    return results


if __name__ == "__main__":
    run_dual_training()
