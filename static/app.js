/* ABH26-CLD-G17 — Interactive SaaS Dashboard Controller */

const VIEW_META = {
  overview: ["Overview & Live PR Feed", "45-parameter leak-free prediction · Two-Stage Ensemble · Line-level crash localization"],
  repos: ["Connected Repositories", "Onboard GitHub repos, seed historical CI stats, and generate runner-tailored workflow gates"],
  simulator: ["Interactive PR Diff Simulator", "Parse unified git diff hunks in <5 ms and pinpoint suspected crash lines"],
  policy: ["Policy, Keys & Gold 500 Benchmarks", "Tune utility-optimal thresholds, rotate API keys, and audit model evaluation"],
};

const DIFF_PRESETS = {
  docs: `diff --git a/README.md b/README.md
--- a/README.md
+++ b/README.md
@@ -12,4 +12,6 @@
 Install project dependencies with pip.
 
+## Quickstart Notes
+Updated local developer setup instructions for contributors.
+Run pytest before opening a pull request.`,

  auth: `diff --git a/src/auth/tokens.py b/src/auth/tokens.py
--- a/src/auth/tokens.py
+++ b/src/auth/tokens.py
@@ -26,9 +26,11 @@ def refresh_session_token(user_id, old_token):
-    try:
-        return _atomic_rotate(user_id, old_token)
-    except TokenExpiredError:
-        raise AuthError("Token expired")
+    async def _rotate_now():
+        await asyncio.gather(_write_token(user_id), _revoke_old(old_token))
+    lock = threading.Lock()
+    with lock:
+        return cursor.execute("UPDATE sessions SET token = %s WHERE id = %s", (old_token, user_id))`,

  docker: `diff --git a/Dockerfile b/Dockerfile
--- a/Dockerfile
+++ b/Dockerfile
@@ -1,6 +1,7 @@
-FROM python:3.11-slim
+FROM python:3.13-alpine
 WORKDIR /app
+ENV PYTHONUNBUFFERED=1
+RUN pip install --no-cache-dir cryptography==44.0.0
diff --git a/requirements.txt b/requirements.txt
--- a/requirements.txt
+++ b/requirements.txt
@@ -1,4 +1,4 @@
-fastapi==0.109.2
+fastapi==0.141.1
-pydantic==1.10.12
+pydantic==2.12.5`,
};

let charts = { tier: null, prob: null, ablation: null, fi: null };
let latestPredictions = [];
let activeView = "overview";
let activeWorkflowYaml = "";
let activeWorkflowRepo = { id: "", slug: "", mode: "pull_request" };

async function openWorkflowModal(repoId, repoSlug, mode = "pull_request") {
  activeWorkflowRepo = { id: repoId, slug: repoSlug, mode };
  const tenant = getTenant();
  const r = await fetch(`/api/workspaces/${encodeURIComponent(tenant)}/repos/${encodeURIComponent(repoId)}/workflow?mode=${encodeURIComponent(mode)}`, { cache: "no-store" });
  const d = await r.json();
  if (!r.ok) { showToast(d.detail || "Unable to fetch workflow"); return; }
  activeWorkflowYaml = d.yaml;
  el("yamlModalTitle").textContent = `Workflow Gate · ${repoSlug} (${d.test_runner})`;
  if (el("wfModePrBtn")) el("wfModePrBtn").classList.toggle("active", mode === "pull_request");
  if (el("wfModeWhBtn")) el("wfModeWhBtn").classList.toggle("active", mode === "webhook");
  if (el("wfSetupHelp")) {
    if (mode === "webhook") {
      const whUrl = `${window.location.origin}/webhooks/github`;
      el("wfSetupHelp").innerHTML = `<strong>Advanced Zero-Runner Webhook Setup:</strong><br/>1. Commit this file to <code>main</code>/<code>master</code> (on a fork, enable Actions first).<br/>2. Add a GitHub Webhook (<strong>Pull requests</strong>) pointing to: <code class="mono">${escapeHtml(whUrl)}</code><br/>3. Connect the repo with a PAT having <strong>Actions: Read &amp; write</strong> and <strong>Commit statuses: Read &amp; write</strong>.`;
    } else {
      el("wfSetupHelp").innerHTML = `<strong>1-Step Setup (NO webhook, NO PAT, NO API key needed):</strong><br/>Commit this file to <code>.github/workflows/pre_merge_gate.yml</code> on <code>main</code>/<code>master</code>. Open any PR and both checks run natively!`;
    }
  }
  el("yamlModalContent").textContent = d.yaml;
  el("yamlModal").classList.add("open");
  el("backdrop").classList.add("open");
}

function switchWorkflowMode(mode) {
  if (!activeWorkflowRepo.id) return;
  openWorkflowModal(activeWorkflowRepo.id, activeWorkflowRepo.slug, mode);
}

function el(id) { return document.getElementById(id); }

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function showToast(msg) {
  const t = el("toast");
  t.textContent = msg;
  t.classList.add("show");
  setTimeout(() => t.classList.remove("show"), 2600);
}

/* Theme Persistence */
function initTheme() {
  const saved = localStorage.getItem("abh26_theme") || "dark";
  document.documentElement.setAttribute("data-theme", saved);
  updateThemeLabels(saved);
}

function toggleTheme() {
  const cur = document.documentElement.getAttribute("data-theme") || "dark";
  const next = cur === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  localStorage.setItem("abh26_theme", next);
  updateThemeLabels(next);
  // Re-render charts with updated axis colors
  if (activeView === "overview") loadOverview();
  if (activeView === "policy") loadBenchmarks();
}

function updateThemeLabels(theme) {
  const b = el("themeBtn");
  if (b) b.textContent = theme === "dark" ? "Switch to Light Mode" : "Switch to Dark Mode";
}

function chartColors() {
  const dark = (document.documentElement.getAttribute("data-theme") || "dark") === "dark";
  return {
    text: dark ? "#a1a1aa" : "#52525b",
    grid: dark ? "rgba(63,63,70,0.45)" : "rgba(228,228,231,0.9)",
  };
}

/* Navigation & Overlays */
function switchView(view) {
  if (!VIEW_META[view]) view = "overview";
  activeView = view;
  localStorage.setItem("abh26_view", view);
  document.querySelectorAll(".view-panel").forEach(p => p.classList.remove("active"));
  el(`view-${view}`).classList.add("active");
  document.querySelectorAll(".nav-btn").forEach(b => b.classList.toggle("active", b.dataset.view === view));
  const [title, sub] = VIEW_META[view];
  el("pageTitle").textContent = title;
  el("pageSubtitle").textContent = sub;
  toggleSidebar(false);
  if (view === "overview") loadOverview();
  if (view === "repos") loadRepos();
  if (view === "policy") { loadOverview(); loadBenchmarks(); loadLogs(); }
}

function toggleSidebar(open) {
  el("sidebar").classList.toggle("open", open);
  el("backdrop").classList.toggle("open", open);
}

function closeOverlays() {
  el("sidebar").classList.remove("open");
  el("prDrawer").classList.remove("open");
  el("yamlModal").classList.remove("open");
  el("backdrop").classList.remove("open");
}

function refreshCurrentView() {
  checkHealth();
  if (activeView === "overview") loadOverview();
  else if (activeView === "repos") loadRepos();
  else if (activeView === "policy") { loadOverview(); loadBenchmarks(); loadLogs(); }
}

/* Animated KPI Counter */
function animateNumber(id, target, suffix = "", decimals = 0, prefix = "") {
  const node = el(id);
  if (!node) return;
  const end = Number(target) || 0;
  const startTime = performance.now();
  const duration = 380;
  function step(now) {
    const p = Math.min(1, (now - startTime) / duration);
    const eased = 1 - Math.pow(1 - p, 3);
    const val = end * eased;
    node.textContent = `${prefix}${val.toFixed(decimals)}${suffix}`;
    if (p < 1) requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}

function tierBadge(tier) {
  const map = { FAST_TRACK: "badge-emerald", STANDARD: "badge-amber", FAIL_FAST: "badge-red" };
  return `<span class="badge ${map[tier] || "badge-zinc"}">${escapeHtml(tier)}</span>`;
}

function syncBadge(status) {
  const map = { WEBHOOK_ACTIVE: "badge-emerald", READY: "badge-zinc", SYNCING: "badge-amber" };
  return `<span class="badge ${map[status] || "badge-zinc"}"><span class="dot"></span>${escapeHtml(status)}</span>`;
}

function riskColor(score) {
  if (score >= 70) return "#ef4444";
  if (score >= 40) return "#f59e0b";
  return "#10b981";
}

function getTenant() {
  return (el("activeTenant").value || localStorage.getItem("abh26_tenant") || "demo-workspace").trim();
}

function initTenant() {
  const input = el("activeTenant");
  if (!input) return;
  const saved = localStorage.getItem("abh26_tenant");
  if (saved) input.value = saved;
  input.addEventListener("input", () => {
    const val = input.value.trim();
    if (val) localStorage.setItem("abh26_tenant", val);
  });
  input.addEventListener("change", () => {
    const val = input.value.trim() || "demo-workspace";
    localStorage.setItem("abh26_tenant", val);
    refreshCurrentView();
  });
}

/* API Health */
async function checkHealth() {
  try {
    const r = await fetch("/health");
    const d = await r.json();
    const b = el("healthBadge");
    if (d.model_loaded) {
      b.className = "badge badge-emerald";
      b.innerHTML = `<span class="dot"></span>Healthy`;
    } else {
      b.className = "badge badge-amber";
      b.innerHTML = `<span class="dot"></span>Degraded`;
    }
  } catch {
    el("healthBadge").className = "badge badge-red";
    el("healthBadge").innerHTML = `<span class="dot"></span>Offline`;
  }
}

function repoFilterKey(tenant) {
  return `abh26_repo_filter_${tenant}`;
}

function getSavedRepoFilter(tenant) {
  try {
    return localStorage.getItem(repoFilterKey(tenant)) || "";
  } catch (_) {
    return "";
  }
}

function saveRepoFilter(tenant, slug) {
  try {
    if (slug) localStorage.setItem(repoFilterKey(tenant), slug);
    else localStorage.removeItem(repoFilterKey(tenant));
  } catch (_) {}
}

function onRepoFilterChange() {
  const tenant = getTenant();
  const sel = el("repoFilter");
  saveRepoFilter(tenant, sel ? sel.value : "");
  loadOverview();
}

function viewRepoHistory(repoSlug) {
  const tenant = getTenant();
  saveRepoFilter(tenant, repoSlug);
  const sel = el("repoFilter");
  if (sel) sel.value = repoSlug;
  switchView("overview");
}

/* View 1: Overview */
async function loadOverview() {
  const tenant = getTenant();
  const sel = el("repoFilter");
  const filterSlug = sel ? (sel.value || getSavedRepoFilter(tenant)) : getSavedRepoFilter(tenant);
  if (sel && sel.value !== filterSlug && [...sel.options].some(o => o.value === filterSlug)) {
    sel.value = filterSlug;
  }
  const params = new URLSearchParams({ limit: "500" });
  if (filterSlug) params.set("repo_slug", filterSlug);
  try {
    const r = await fetch(`/api/workspaces/${encodeURIComponent(tenant)}/overview?${params.toString()}`);
    if (!r.ok) return;
    const d = await r.json();
    latestPredictions = d.recent_predictions || [];

    animateNumber("kpiTotal", d.kpis.total_predictions, "", 0);
    animateNumber("kpiHours", d.kpis.total_hours_saved, " h", 2);
    animateNumber("kpiUsd", d.kpis.estimated_usd_saved, "", 2, "$");
    animateNumber("kpiLatency", d.kpis.avg_latency_ms, " ms", 2);
    el("backendBadge").textContent = d.backend_mode;

    // Populate repo filter dropdown from connected repos + all repos with permanent history
    if (sel) {
      const repos = d.connected_repos || [];
      const seen = new Set();
      const allSlugs = [];
      for (const rp of repos) {
        if (rp.repo_slug && !seen.has(rp.repo_slug)) {
          seen.add(rp.repo_slug);
          allSlugs.push(rp.repo_slug);
        }
      }
      for (const slug of (d.history_repos || [])) {
        if (slug && !seen.has(slug)) {
          seen.add(slug);
          allSlugs.push(slug);
        }
      }
      const opts = ['<option value="">All repositories</option>']
        .concat(allSlugs.map(slug => `<option value="${escapeHtml(slug)}">${escapeHtml(slug)}</option>`));
      sel.innerHTML = opts.join("");
      sel.value = seen.has(filterSlug) ? filterSlug : "";
      if (filterSlug && !seen.has(filterSlug)) {
        saveRepoFilter(tenant, "");
      }
    }

    // Sync policy sliders
    el("setTauLow").value = d.workspace.tau_low;
    el("lblTauLow").textContent = Number(d.workspace.tau_low).toFixed(2);
    el("setTauHigh").value = d.workspace.tau_high;
    el("lblTauHigh").textContent = Number(d.workspace.tau_high).toFixed(2);
    el("setSuiteMin").value = d.workspace.avg_suite_minutes;
    el("setCostHr").value = d.workspace.cost_per_compute_hour;

    el("keysList").innerHTML = (d.api_keys || []).map(k =>
      `<div style="display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid var(--border);"><code class="mono">${escapeHtml(k.key_prefix)}</code><span style="color:var(--text-muted)">${escapeHtml(k.label)}</span></div>`
    ).join("");

    if (typeof Chart !== "undefined") {
      const tc = d.kpis.tier_counts;
      const cc = chartColors();
      if (charts.tier) charts.tier.destroy();
      charts.tier = new Chart(el("tierChart"), {
        type: "doughnut",
        data: {
          labels: ["FAST_TRACK", "STANDARD", "FAIL_FAST"],
          datasets: [{ data: [tc.FAST_TRACK, tc.STANDARD, tc.FAIL_FAST], backgroundColor: ["#10b981", "#f59e0b", "#ef4444"], borderWidth: 0 }],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          cutout: "66%",
          plugins: { legend: { position: "bottom", labels: { color: cc.text, boxWidth: 10, font: { family: "Inter", size: 11 } } } },
        },
      });
    }

    el("feedBody").innerHTML = latestPredictions.length
      ? latestPredictions.map((p, idx) => {
          const hs = (p.suspected_hotspots || [])[0];
          const hsTxt = hs ? `<code class="mono" style="font-size:11px;">${escapeHtml(hs.file)} : L${hs.start_line}–L${hs.end_line}</code>` : `<span style="color:var(--text-muted)">—</span>`;
          return `<tr class="clickable" onclick="openPrDrawer(${idx})">
            <td><div class="mono" style="font-weight:500;">${escapeHtml(p.repo_slug || p.repo)}</div><div class="mono" style="font-size:11px;color:var(--text-muted)">${escapeHtml(p.branch)}</div></td>
            <td class="mono">${escapeHtml(p.author)}</td>
            <td>${tierBadge(p.routing_tier)}</td>
            <td>${hsTxt}</td>
            <td class="mono" style="color:var(--accent-text)">${Number(p.estimated_minutes_saved).toFixed(1)}m</td>
            <td class="mono">${Number(p.latency_ms).toFixed(1)}ms</td>
            <td>${p.actual_outcome ? `<span class="badge badge-zinc">${escapeHtml(p.actual_outcome)}</span>` : `<span style="color:var(--text-muted);font-size:11px;">pending</span>`}</td>
          </tr>`;
        }).join("")
      : `<tr><td colspan="7" style="text-align:center;padding:28px;color:var(--text-muted)">No predictions yet — run a simulation in PR Diff Simulator.</td></tr>`;
  } catch (err) {
    console.warn("Overview fetch failed:", err);
  }
}

function renderHotspotsHtml(hotspots) {
  if (!hotspots || !hotspots.length) {
    return `<div style="color:var(--text-muted);font-size:12px;">No diff hunks supplied for this PR.</div>`;
  }
  return hotspots.map(h => `
    <div class="hotspot-card">
      <div class="hotspot-head">
        <span class="hotspot-loc">${escapeHtml(h.file)} : L${h.start_line}–L${h.end_line}</span>
        <span class="badge ${h.line_risk_score >= 70 ? "badge-red" : h.line_risk_score >= 40 ? "badge-amber" : "badge-emerald"}">${h.line_risk_score}/100 · ${escapeHtml(h.crash_category)}</span>
      </div>
      <div class="risk-bar-track"><div class="risk-bar-fill" style="width:${h.line_risk_score}%;background:${riskColor(h.line_risk_score)};"></div></div>
      <div style="font-size:12px;color:var(--text-secondary);">${escapeHtml(h.reason)}</div>
      <pre class="code-block" style="padding:8px 10px;font-size:11px;">${escapeHtml(h.code_snippet_preview || "")}</pre>
    </div>
  `).join("");
}

function openPrDrawer(idx) {
  const p = latestPredictions[idx];
  if (!p) return;
  el("drawerRepo").textContent = `${p.repo_slug || p.repo} · ${p.branch}`;
  el("drawerSub").textContent = `Author: ${p.author} · Latency: ${p.latency_ms} ms · Tier: ${p.routing_tier}`;
  const op = p.outcome_probabilities || {};
  const probRows = Object.entries(op).map(([k, v]) =>
    `<div style="display:flex;justify-content:space-between;font-size:12px;"><span class="mono">${escapeHtml(k)}</span><span class="mono">${(v * 100).toFixed(1)}%</span></div>`
  ).join("");
  el("drawerBody").innerHTML = `
    <div class="card" style="padding:12px;">
      <div class="card-title" style="margin-bottom:8px;">4-Class Calibrated Probabilities</div>
      ${probRows}
    </div>
    <div>
      <div class="card-title" style="margin-bottom:8px;">File &amp; Line Crash Hotspots</div>
      <div style="display:flex;flex-direction:column;gap:8px;">${renderHotspotsHtml(p.suspected_hotspots)}</div>
    </div>
    <div>
      <div class="card-title" style="margin-bottom:8px;">TIA Recommended Tests</div>
      <div style="display:flex;flex-wrap:wrap;gap:6px;">
        ${(p.recommended_tests || []).map(t => `<span class="badge badge-zinc mono">${escapeHtml(t)}</span>`).join("") || "<span style='color:var(--text-muted)'>None</span>"}
      </div>
    </div>
  `;
  el("prDrawer").classList.add("open");
  el("backdrop").classList.add("open");
}

/* View 2: Connected Repositories */
function showRepoError(code, message) {
  const banner = el("repoErrorBanner");
  el("repoErrorCode").textContent = code || "ERROR";
  el("repoErrorMessage").textContent = message || "Failed to verify repository on GitHub.";
  banner.classList.add("show");
  el("githubTokenWrap").style.display = "block";
}

function clearRepoError() {
  const banner = el("repoErrorBanner");
  if (banner) banner.classList.remove("show");
}

function repoCacheKey(tenant) {
  return `abh26_saved_repos_${tenant}`;
}

function readSavedReposSnapshot(tenant) {
  try {
    const raw = localStorage.getItem(repoCacheKey(tenant));
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function writeSavedReposSnapshot(tenant, repos) {
  try {
    const slim = (repos || []).map(rp => ({
      repo_slug: rp.repo_slug,
      test_runner: rp.test_runner,
      has_github_token: Boolean(rp.has_github_token),
    }));
    localStorage.setItem(repoCacheKey(tenant), JSON.stringify(slim));
  } catch {}
}

async function restoreMissingRepo(slug, runner) {
  const tenant = getTenant();
  el("newRepoSlug").value = slug;
  el("newRepoRunner").value = runner || "pytest";
  showToast(`Restoring ${slug}...`);
  try {
    const r = await fetch(`/api/workspaces/${encodeURIComponent(tenant)}/repos`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ repo_slug: slug, test_runner: runner || "pytest", run_sync: true }),
    });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) {
      showRepoError(d.error_code || `HTTP_${r.status}`, d.message || "Enter your PAT above to restore this private repository.");
      el("newRepoToken")?.focus();
      return;
    }
    showToast(`Restored ${d.repo_slug}`);
    await loadRepos();
  } catch {
    showToast(`Could not restore ${slug}`);
  }
}

async function restoreAllMissingRepos(tenant) {
  const missing = readSavedReposSnapshot(tenant);
  for (const m of missing) {
    if (m && m.repo_slug && !m.has_github_token) {
      await restoreMissingRepo(m.repo_slug, m.test_runner || "pytest");
    }
  }
  await loadRepos();
}

function dismissMissingReposNotice(tenant) {
  writeSavedReposSnapshot(tenant, []);
  const box = el("repoPersistenceNotice");
  if (box) box.style.display = "none";
  loadRepos();
}

async function loadRepos() {
  const tenant = getTenant();
  try {
    const r = await fetch(`/api/workspaces/${encodeURIComponent(tenant)}/repos?_ts=${Date.now()}`, { cache: "no-store" });
    if (!r.ok) return;
    const d = await r.json();
    const serverRepos = d.repos || [];

    const storageBadge = el("repoStorageBadge");
    if (storageBadge) {
      const mode = d.backend_mode || "sqlite";
      const durable = d.storage_durable !== false;
      storageBadge.className = `badge mono ${durable ? "badge-emerald" : "badge-amber"}`;
      storageBadge.textContent = durable ? `Storage: ${mode} (persistent)` : `Storage: ${mode} (ephemeral)`;
    }

    // Detect if server lost previously saved repos (e.g., container restart without Redis / persistent /data)
    const prevSnapshot = readSavedReposSnapshot(tenant);
    const serverSlugs = new Set(serverRepos.map(rp => String(rp.repo_slug).toLowerCase()));
    const missing = prevSnapshot.filter(it => it && it.repo_slug && !serverSlugs.has(String(it.repo_slug).toLowerCase()));
    const notice = el("repoPersistenceNotice");
    if (notice) {
      if (missing.length > 0) {
        const itemsHtml = missing.map(m =>
          `<button class="btn btn-sm btn-primary" style="margin:4px 6px 0 0;" onclick="restoreMissingRepo('${escapeHtml(m.repo_slug)}', '${escapeHtml(m.test_runner || "pytest")}')">Restore ${escapeHtml(m.repo_slug)}</button>`
        ).join("");
        const restoreAllBtn = missing.length > 1
          ? `<button class="btn btn-sm" style="margin:4px 6px 0 0;" onclick="restoreAllMissingRepos('${escapeHtml(tenant)}')">Restore All Public</button>`
          : "";
        const warnText = d.storage_durable === false
          ? "Server is on ephemeral SQLite (restarts wipe saved repos). Set <code>UPSTASH_REDIS_REST_URL</code> + <code>UPSTASH_REDIS_REST_TOKEN</code> on Render for permanent storage."
          : "Previously connected repositories are no longer on the server database (possible restart/rebuild).";
        notice.innerHTML = `
          <div><strong>Saved repo(s) missing after restart:</strong> ${warnText}</div>
          <div style="margin-top:6px;display:flex;flex-wrap:wrap;align-items:center;">
            ${itemsHtml}
            ${restoreAllBtn}
            <button class="btn btn-sm" style="margin:4px 0 0 0;" onclick="dismissMissingReposNotice('${escapeHtml(tenant)}')">Dismiss</button>
          </div>`;
        notice.style.display = "block";
      } else {
        notice.style.display = "none";
        writeSavedReposSnapshot(tenant, serverRepos);
      }
    }

    el("reposBody").innerHTML = serverRepos.map(rp => `
      <tr>
        <td class="mono" style="font-weight:500;">${escapeHtml(rp.repo_slug)}</td>
        <td><span class="badge badge-zinc mono">${escapeHtml(rp.test_runner)}</span></td>
        <td>${rp.has_github_token ? '<span class="badge badge-emerald">User PAT</span>' : '<span class="badge badge-zinc">Public</span>'}</td>
        <td>${syncBadge(rp.sync_status)}</td>
        <td class="mono">${rp.builds_ingested}<div style="font-size:10.5px;color:var(--text-muted)">${rp.prediction_count || 0} saved</div></td>
        <td>${rp.webhook_verified ? '<span class="badge badge-emerald">Verified</span>' : '<span class="badge badge-zinc">Awaiting ping</span>'}</td>
        <td>
          <div class="repo-actions">
            <button class="btn btn-sm" onclick="viewRepoHistory('${escapeHtml(rp.repo_slug)}')">History</button>
            <button class="btn btn-sm" onclick="openWorkflowModal('${escapeHtml(rp.repo_id)}', '${escapeHtml(rp.repo_slug)}')">View / Copy YAML</button>
            <button class="btn btn-sm btn-danger-ghost" aria-label="Delete ${escapeHtml(rp.repo_slug)}" title="Remove repository" onclick="deleteRepo('${escapeHtml(rp.repo_id)}', '${escapeHtml(rp.repo_slug)}')">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6M14 11v6"/><path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"/></svg>
            </button>
          </div>
        </td>
      </tr>
    `).join("") || `<tr><td colspan="7" style="text-align:center;padding:24px;color:var(--text-muted)">No repositories connected yet.</td></tr>`;
  } catch (err) {
    console.warn("Repos fetch failed:", err);
  }
}

async function connectRepo() {
  const tenant = getTenant();
  localStorage.setItem("abh26_tenant", tenant);
  const slug = el("newRepoSlug").value.trim();
  const runner = el("newRepoRunner").value;
  const rawToken = (el("newRepoToken")?.value || "").trim().replace(/^["']|["']$/g, "");
  const token = rawToken.replace(/^(Bearer|token)\s+/i, "").trim();
  clearRepoError();
  if (!slug.includes("/")) {
    showRepoError("INVALID_REPO_SLUG", "Enter a valid GitHub repository slug in 'owner/repo' format (or a github.com/owner/repo URL).");
    return;
  }
  el("connectRepoBtn").disabled = true;
  el("connectRepoBtn").textContent = token ? "Verifying with your PAT..." : "Verifying on GitHub...";
  try {
    const body = { repo_slug: slug, test_runner: runner, run_sync: true };
    if (token) body.github_token = token;
    const r = await fetch(`/api/workspaces/${encodeURIComponent(tenant)}/repos`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) {
      const code = d.error_code || d.detail?.error_code || `HTTP_${r.status}`;
      const msg = d.message || d.detail?.message || (typeof d.detail === "string" ? d.detail : "Failed to verify repository.");
      showRepoError(code, msg);
      showToast(`${code}: Repository not added`);
      return;
    }
    clearRepoError();
    if (el("newRepoToken")) el("newRepoToken").value = "";
    // Record newly added repo in snapshot immediately so restarts are detectable
    const snap = readSavedReposSnapshot(tenant).filter(it => String(it.repo_slug).toLowerCase() !== String(d.repo_slug).toLowerCase());
    snap.unshift({ repo_slug: d.repo_slug, test_runner: d.test_runner, has_github_token: Boolean(d.has_github_token) });
    writeSavedReposSnapshot(tenant, snap);
    const authNote = d.has_github_token ? " · User PAT saved" : "";
    showToast(`Verified & connected ${d.repo_slug} (${d.test_runner})${authNote}`);
    await loadRepos();
    setTimeout(() => { if (activeView === "repos") loadRepos(); }, 2500);
  } catch (err) {
    showRepoError("GITHUB_UNREACHABLE", "Could not reach GitHub API to verify repository existence.");
  } finally {
    el("connectRepoBtn").disabled = false;
    el("connectRepoBtn").textContent = "Connect & Sync History";
  }
}

async function deleteRepo(repoId, repoSlug) {
  const tenant = getTenant();
  try {
    const r = await fetch(`/api/workspaces/${encodeURIComponent(tenant)}/repos/${encodeURIComponent(repoId)}`, {
      method: "DELETE",
    });
    if (!r.ok) {
      const d = await r.json().catch(() => ({}));
      showToast(d.detail || "Failed to remove repository");
      return;
    }
    // Remove intentionally deleted repo from snapshot so it does NOT trigger a restore notice
    const snap = readSavedReposSnapshot(tenant).filter(it => String(it.repo_slug).toLowerCase() !== String(repoSlug).toLowerCase());
    writeSavedReposSnapshot(tenant, snap);
    showToast(`Removed ${repoSlug}`);
    await loadRepos();
    if (el("repoFilter") && el("repoFilter").value === repoSlug) {
      el("repoFilter").value = "";
    }
  } catch (err) {
    showToast("Error removing repository");
  }
}

function copyWorkflowYaml() {
  if (!activeWorkflowYaml) return;
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(activeWorkflowYaml).catch(() => {});
  }
  showToast("Workflow YAML copied to clipboard");
}

/* View 3: PR Diff Simulator */
function applyDiffPreset(key) {
  el("simDiff").value = DIFF_PRESETS[key] || DIFF_PRESETS.auth;
  if (key === "docs") { el("simApprovals").value = 2; el("simSemver").value = 0; el("simBranch").value = "docs/quickstart"; }
  else if (key === "auth") { el("simApprovals").value = 0; el("simSemver").value = 0; el("simBranch").value = "feat/token-refresh"; }
  else if (key === "docker") { el("simApprovals").value = 0; el("simSemver").value = 2; el("simBranch").value = "deps/base-image-bump"; }
}

function extractFilesFromDiff(diffText) {
  const files = [];
  for (const line of diffText.split("\n")) {
    const m = line.match(/^\+\+\+\s+(?:b\/)?(.+)$/);
    if (m && m[1] !== "/dev/null") files.push(m[1].trim());
  }
  return [...new Set(files)];
}

async function runSimulation() {
  const diff = el("simDiff").value;
  const files = extractFilesFromDiff(diff);
  const added = diff.split("\n").filter(l => l.startsWith("+") && !l.startsWith("+++")).length;
  const deleted = diff.split("\n").filter(l => l.startsWith("-") && !l.startsWith("---")).length;
  const payload = {
    repo_slug: el("simRepo").value.trim() || "demo-org/payments-api",
    branch: el("simBranch").value.trim() || "feat/pr",
    author: el("simAuthor").value.trim() || "alice",
    files_changed: files.length ? files : ["src/auth/tokens.py"],
    lines_added: added,
    lines_deleted: deleted,
    reviewer_approval_count: Number(el("simApprovals").value || 0),
    semver_major_jump_count: Number(el("simSemver").value || 0),
    diff,
  };
  const r = await fetch("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-API-Key": el("simApiKey").value.trim() },
    body: JSON.stringify(payload),
  });
  const d = await r.json();
  if (!r.ok) { showToast(d.detail || "Prediction error"); return; }

  el("simResult").style.display = "grid";
  el("resTier").textContent = d.routing_tier;
  el("resTier").style.color = d.routing_tier === "FAST_TRACK" ? "var(--accent-text)" : d.routing_tier === "FAIL_FAST" ? "var(--danger)" : "var(--warn)";
  el("resLatency").textContent = `${Number(d.latency_ms).toFixed(2)} ms`;
  el("resSaved").textContent = `${Number(d.estimated_minutes_saved).toFixed(1)} min`;
  el("resRisk").textContent = Number(d.risk_score).toFixed(3);

  el("resHotspots").innerHTML = renderHotspotsHtml(d.suspected_hotspots);
  el("resTests").innerHTML = (d.recommended_tests || []).map(t => `<span class="badge badge-emerald mono">${escapeHtml(t)}</span>`).join("");
  el("resFactors").innerHTML = (d.top_risk_factors || []).map(f =>
    `<div style="display:flex;justify-content:space-between;padding:6px 9px;background:var(--bg-subtle);border-radius:6px;font-size:12px;">
      <span class="mono">${escapeHtml(f.feature)} (${f.value})</span>
      <span class="mono" style="color:${f.direction === "increases_risk" ? "var(--danger)" : "var(--accent-text)"}">${f.contribution >= 0 ? "+" : ""}${Number(f.contribution).toFixed(3)}</span>
    </div>`
  ).join("");

  if (typeof Chart !== "undefined") {
    const op = d.outcome_probabilities || {};
    const cc = chartColors();
    if (charts.prob) charts.prob.destroy();
    charts.prob = new Chart(el("probChart"), {
      type: "bar",
      data: {
        labels: Object.keys(op),
        datasets: [{ data: Object.values(op), backgroundColor: ["#10b981", "#ef4444", "#f59e0b", "#8b5cf6"], borderRadius: 6 }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: { y: { max: 1, ticks: { color: cc.text }, grid: { color: cc.grid } }, x: { ticks: { color: cc.text, font: { size: 10 } }, grid: { display: false } } },
        plugins: { legend: { display: false } },
      },
    });
  }
  showToast(`Scored in ${Number(d.latency_ms).toFixed(1)} ms · ${d.suspected_hotspots.length} hotspot(s)`);
}

/* View 4: Policy, API Keys & Benchmarks */
async function saveSettings() {
  const tenant = getTenant();
  const r = await fetch(`/api/workspaces/${encodeURIComponent(tenant)}/settings`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      tau_low: Number(el("setTauLow").value),
      tau_high: Number(el("setTauHigh").value),
      avg_suite_minutes: Number(el("setSuiteMin").value),
      cost_per_compute_hour: Number(el("setCostHr").value),
    }),
  });
  const d = await r.json();
  showToast(r.ok ? "Workspace policy updated" : (d.detail || "Failed to update"));
  loadOverview();
}

async function mintApiKey() {
  const tenant = getTenant();
  const r = await fetch(`/api/workspaces/${encodeURIComponent(tenant)}/keys`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ label: el("newKeyLabel").value.trim() || "ci-key" }),
  });
  const d = await r.json();
  if (!r.ok) { showToast(d.detail || "Key generation failed"); return; }
  const b = el("newKeyBanner");
  b.style.display = "block";
  b.textContent = `Save now (stored only as SHA-256 hash): ${d.api_key}`;
  loadOverview();
}

async function loadBenchmarks() {
  try {
    const r = await fetch("/api/benchmarks");
    if (!r.ok) return;
    const d = await r.json();
    const s = d.synthetic_gold_eval.tiered_policy;
    const rl = d.real_github_eval ? d.real_github_eval.tiered_policy : null;
    const rows = [
      ["Failure PR-AUC", rl ? rl.failure_pr_auc.toFixed(4) : "N/A", s.failure_pr_auc.toFixed(4)],
      ["Deterministic Recall", rl ? (rl.deterministic_recall * 100).toFixed(2) + "%" : "N/A", (s.deterministic_recall * 100).toFixed(2) + "%"],
      ["Macro F1", rl ? rl.macro_f1.toFixed(4) : "N/A", s.macro_f1.toFixed(4)],
      ["Brier Score", rl ? rl.brier_score.toFixed(5) : "N/A", s.brier_score.toFixed(5)],
      ["Compute Saved", rl ? rl.compute_hours_saved.toFixed(2) + " h" : "N/A", s.compute_hours_saved.toFixed(2) + " h"],
      ["MTTFF Reduction", rl ? rl.mttff_reduction_pct.toFixed(2) + "%" : "N/A", s.mttff_reduction_pct.toFixed(2) + "%"],
    ];
    el("benchCompareBody").innerHTML = rows.map(rw =>
      `<tr><td>${rw[0]}</td><td class="mono">${rw[1]}</td><td class="mono" style="color:var(--accent-text);font-weight:600">${rw[2]}</td></tr>`
    ).join("");

    const st = d.stress_slices;
    el("stressCards").innerHTML = [
      ["S1 · Cold-Start Onboarding", st.S1_cold_start_onboarding.status, `NaNs: ${st.S1_cold_start_onboarding.nan_count} · PR-AUC ${st.S1_cold_start_onboarding.failure_pr_auc}`],
      ["S2 · Flaky-Test Storm (30%)", st.S2_flaky_test_storm_30pct.status, `Flaky PR-AUC ${st.S2_flaky_test_storm_30pct.flaky_pr_auc} · False FF ${st.S2_flaky_test_storm_30pct.flaky_false_fail_fast_rate_pct}%`],
      ["S3 · Silent Dep Bumps", st.S3_silent_dependency_bumps.status, `Env PR-AUC ${st.S3_silent_dependency_bumps.env_drift_pr_auc} · Protected ${st.S3_silent_dependency_bumps.env_drift_protected_rate_pct}%`],
    ].map(c => `<div class="card"><div class="card-header" style="margin-bottom:6px;"><span class="card-title">${c[0]}</span><span class="badge badge-emerald">${c[1]}</span></div><div class="mono" style="font-size:12px;color:var(--text-secondary)">${c[2]}</div></div>`).join("");

    if (typeof Chart !== "undefined") {
      const cc = chartColors();
      const ab = d.ablation_4_group;
      if (charts.ablation) charts.ablation.destroy();
      const fullKey = ab.D_full_45_parameters ? "D_full_45_parameters" : (ab.D_full_42_parameters ? "D_full_42_parameters" : "D_full_36_parameters");
      const fullLabel = ab.D_full_45_parameters ? "(D) Full 45" : (ab.D_full_42_parameters ? "(D) Full 42" : "(D) Full 36");
      charts.ablation = new Chart(el("ablationChart"), {
        type: "bar",
        data: {
          labels: ["(A) Code", "(B) History", "(C) Code+Hist", fullLabel],
          datasets: [{ data: [ab.A_code_diff_only.failure_pr_auc, ab.B_history_familiarity_only.failure_pr_auc, ab.C_code_plus_history.failure_pr_auc, ab[fullKey].failure_pr_auc], backgroundColor: ["#71717a", "#a1a1aa", "#34d399", "#059669"], borderRadius: 6 }],
        },
        options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 1, ticks: { color: cc.text }, grid: { color: cc.grid } }, x: { ticks: { color: cc.text }, grid: { display: false } } }, plugins: { legend: { display: false } } },
      });

      const allFi = d.all_features || d.all_36_features || [];
      if (charts.fi) charts.fi.destroy();
      charts.fi = new Chart(el("fiChart"), {
        type: "bar",
        data: { labels: allFi.map(f => f.feature), datasets: [{ data: allFi.map(f => f.gain_pct), backgroundColor: "#10b981", borderRadius: 4 }] },
        options: { indexAxis: "y", responsive: true, maintainAspectRatio: false, scales: { x: { ticks: { color: cc.text }, grid: { color: cc.grid } }, y: { ticks: { color: cc.text, font: { family: "JetBrains Mono", size: 9.5 } }, grid: { display: false } } }, plugins: { legend: { display: false } } },
      });
    }
  } catch (err) {
    console.warn("Benchmarks fetch failed:", err);
  }
}

async function loadLogs() {
  try {
    const r = await fetch("/api/logs?lines=120");
    const d = await r.json();
    el("logsBox").textContent = (d.lines || []).join("\n") || "No logs yet.";
  } catch (err) {
    console.warn("Logs fetch failed:", err);
  }
}

/* Boot */
initTheme();
initTenant();
applyDiffPreset("auth");
checkHealth();
const initialView = localStorage.getItem("abh26_view");
if (initialView && VIEW_META[initialView] && initialView !== "overview") {
  switchView(initialView);
} else {
  loadOverview();
  loadRepos();
}
