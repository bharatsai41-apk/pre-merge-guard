"""Importable sklearn-compatible wrappers for Two-Stage Hierarchical Ensemble."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
from scipy.special import expit, softmax
from sklearn.base import BaseEstimator, ClassifierMixin


class BoosterSklearnWrapper(ClassifierMixin, BaseEstimator):
    """Minimal sklearn-compatible wrapper around a native LightGBM Booster."""

    def __init__(self, booster_str: str = "", n_classes: int = 4):
        self.booster_str = booster_str
        self.n_classes = n_classes
        self.classes_ = np.arange(n_classes)
        self._booster: lgb.Booster | None = None

    def _ensure_booster(self) -> lgb.Booster:
        if self._booster is None:
            self._booster = lgb.Booster(model_str=self.booster_str)
        return self._booster

    def fit(self, X: Any, y: Any) -> "BoosterSklearnWrapper":
        self.classes_ = np.arange(self.n_classes)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        booster = self._ensure_booster()
        raw = np.asarray(booster.predict(X), dtype=float)
        if raw.ndim == 1:
            raw = raw.reshape(-1, self.n_classes)
        raw = np.clip(raw, 1e-7, 1.0)
        raw /= raw.sum(axis=1, keepdims=True)
        return raw

    def predict(self, X: Any) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)


class Stage1BinaryEnsembleWrapper(ClassifierMixin, BaseEstimator):
    """Binary Stage-1 soft-voting wrapper: LightGBM + HistGradientBoosting predicting P(Any_Failure)."""

    def __init__(
        self,
        booster_str: str = "",
        hgb_model: Any = None,
        blend_weight: float = 0.7,
    ):
        self.booster_str = booster_str
        self.hgb_model = hgb_model
        self.blend_weight = float(blend_weight)
        self.classes_ = np.array([0, 1])
        self._booster: lgb.Booster | None = None

    def _ensure_booster(self) -> lgb.Booster:
        if self._booster is None:
            self._booster = lgb.Booster(model_str=self.booster_str)
        return self._booster

    def fit(self, X: Any, y: Any) -> "Stage1BinaryEnsembleWrapper":
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        lgb_p1 = np.asarray(self._ensure_booster().predict(arr, num_threads=1 if arr.shape[0] <= 16 else -1), dtype=float).reshape(-1)
        lgb_p1 = np.clip(lgb_p1, 1e-7, 1.0 - 1e-7)

        if self.hgb_model is None or self.blend_weight >= 0.999:
            p1 = lgb_p1
        else:
            if arr.shape[0] <= 16 and hasattr(self.hgb_model, "_predictors") and hasattr(self.hgb_model, "_baseline_prediction"):
                base = float(np.asarray(self.hgb_model._baseline_prediction).ravel()[0])
                raw = np.full(arr.shape[0], base, dtype=float)
                x_f64 = np.ascontiguousarray(arr, dtype=np.float64)
                for iter_preds in self.hgb_model._predictors:
                    raw += iter_preds[0].predict(x_f64, known_cat_bitsets=None, f_idx_map=None, n_threads=1)
                hgb_p1 = np.clip(expit(raw), 1e-7, 1.0 - 1e-7)
            else:
                hgb_p1 = np.clip(np.asarray(self.hgb_model.predict_proba(arr), dtype=float)[:, 1], 1e-7, 1.0 - 1e-7)
            p1 = self.blend_weight * lgb_p1 + (1.0 - self.blend_weight) * hgb_p1

        p1 = np.clip(p1, 1e-7, 1.0 - 1e-7)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: Any) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class BlendedEnsembleWrapper(ClassifierMixin, BaseEstimator):
    """Retained for backwards compatibility with older pickled calibrators."""

    def __init__(self, booster_str: str = "", hgb_model: Any = None, blend_weight: float = 0.7, n_classes: int = 4):
        self.booster_str = booster_str
        self.hgb_model = hgb_model
        self.blend_weight = float(blend_weight)
        self.n_classes = n_classes
        self.classes_ = np.arange(n_classes)
        self._booster: lgb.Booster | None = None

    def _ensure_booster(self) -> lgb.Booster:
        if self._booster is None:
            self._booster = lgb.Booster(model_str=self.booster_str)
        return self._booster

    def fit(self, X: Any, y: Any) -> "BlendedEnsembleWrapper":
        self.classes_ = np.arange(self.n_classes)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        raw = np.asarray(self._ensure_booster().predict(arr, num_threads=1 if arr.shape[0] <= 16 else -1), dtype=float)
        if raw.ndim == 1:
            raw = raw.reshape(-1, self.n_classes)
        raw = np.clip(raw, 1e-7, 1.0)
        return raw / raw.sum(axis=1, keepdims=True)

    def predict(self, X: Any) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)
