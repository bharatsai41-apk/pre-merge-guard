"""End-to-end Playwright browser verification across Mobile, Tablet, and Desktop viewports."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from typing import Iterator

import pytest
from playwright.sync_api import sync_playwright


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module")
def live_server_url() -> Iterator[str]:
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = dict(os.environ)
    env["TESTING"] = "1"
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.api:app", "--host", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    try:
        ready = False
        for _ in range(50):
            try:
                with urllib.request.urlopen(f"{base_url}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.2)
        assert ready, "Uvicorn test server failed to start in time"
        yield base_url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


@pytest.mark.parametrize(
    "width,height,label",
    [
        (375, 812, "mobile"),
        (768, 1024, "tablet"),
        (1440, 900, "desktop"),
    ],
)
def test_responsive_viewports_zero_overflow_and_no_js_errors(
    live_server_url: str, width: int, height: int, label: str
) -> None:
    page_errors: list[str] = []
    console_errors: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": width, "height": height})
        page = context.new_page()
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        def _on_console(msg) -> None:
            if msg.type != "error":
                return
            url = str(msg.location.get("url", "") if isinstance(msg.location, dict) else "")
            # Ignore offline DNS failures for optional external font/chart CDNs in sandboxed CI
            if url.startswith(live_server_url) or not any(
                cdn in url for cdn in ("cdn.jsdelivr.net", "fonts.googleapis.com", "fonts.gstatic.com")
            ):
                if "ERR_NAME_NOT_RESOLVED" not in msg.text or url.startswith(live_server_url):
                    console_errors.append(f"{msg.text} ({url})")

        page.on("console", _on_console)

        page.goto(live_server_url, wait_until="domcontentloaded", timeout=15000)
        page.wait_for_timeout(500)

        # Verify all 4 views have zero horizontal overflow on this viewport
        for view in ("overview", "repos", "simulator", "policy"):
            if width < 1024:
                page.click(".mobile-bar button[aria-label='Open menu']")
                page.wait_for_timeout(150)
            page.click(f".nav-btn[data-view='{view}']")
            page.wait_for_timeout(250)
            scroll_w = page.evaluate("document.documentElement.scrollWidth")
            inner_w = page.evaluate("window.innerWidth")
            assert scroll_w <= inner_w + 1, f"[{label} {width}x{height}] Overflow in view '{view}': scrollWidth={scroll_w} > innerWidth={inner_w}"

        browser.close()

    assert not page_errors, f"Uncaught JS page errors on {label}: {page_errors}"
    assert not console_errors, f"Console errors on {label}: {console_errors}"


def test_e2e_add_repo_copy_workflow_and_localize_hotspots(live_server_url: str) -> None:
    page_errors: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        page = context.new_page()
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        page.goto(live_server_url, wait_until="domcontentloaded", timeout=15000)
        page.wait_for_timeout(400)

        # 1. Verify Light / Dark mode toggle persists in localStorage
        page.click("#themeBtn")
        page.wait_for_timeout(150)
        assert page.evaluate("localStorage.getItem('abh26_theme')") == "light"
        assert page.evaluate("document.documentElement.getAttribute('data-theme')") == "light"

        # 2. Connected Repos: add repo & inspect tailored workflow YAML
        page.click(".nav-btn[data-view='repos']")
        page.fill("#newRepoSlug", "e2e-org/payments-go")
        page.select_option("#newRepoRunner", "go")
        page.click("#connectRepoBtn")
        row = page.locator("#reposBody tr", has_text="e2e-org/payments-go").first
        row.wait_for(state="visible", timeout=8000)

        # Open workflow modal for newly added repo
        row.locator("button", has_text="View / Copy YAML").click()
        page.wait_for_selector("#yamlModal.open", timeout=5000)
        yaml_text = page.locator("#yamlModalContent").inner_text()
        assert "go test -failfast" in yaml_text
        assert "e2e-org/payments-go" in yaml_text
        page.click("#yamlModal button:has-text('Copy YAML')")
        page.click("#yamlModal button:has-text('Close')")

        # 2b. Verify Delete button removes the newly added repo cleanly
        row.locator("button[aria-label='Delete e2e-org/payments-go']").click()
        page.locator("#reposBody tr", has_text="e2e-org/payments-go").wait_for(state="detached", timeout=8000)

        # 2c. Verify 404 REPO_NOT_FOUND displays inline red alert & reveals GitHub Token input
        def _mock_404(route):
            if route.request.method == "POST":
                route.fulfill(
                    status=404,
                    content_type="application/json",
                    body=json.dumps({
                        "error_code": "REPO_NOT_FOUND",
                        "message": "Repository 'ghost-org/fake-repo' does not exist on GitHub (or is private — add a GitHub Token to connect private repos).",
                    }),
                )
            else:
                route.continue_()

        page.route("**/api/workspaces/*/repos", _mock_404)
        page.fill("#newRepoSlug", "ghost-org/fake-repo")
        page.click("#connectRepoBtn")
        page.wait_for_selector("#repoErrorBanner.show", timeout=5000)
        assert "REPO_NOT_FOUND" in page.locator("#repoErrorCode").inner_text()
        assert "ghost-org/fake-repo" in page.locator("#repoErrorMessage").inner_text()
        assert page.locator("#githubTokenWrap").is_visible()
        page.unroute("**/api/workspaces/*/repos", _mock_404)

        # 3. PR Diff Simulator: run Auth Concurrency Bug & verify file/line crash hotspots render
        page.click(".nav-btn[data-view='simulator']")
        page.click("button.pill:has-text('Auth Concurrency Bug')")
        page.click("#runSimBtn")
        page.wait_for_selector("#simResult", state="visible", timeout=8000)
        hotspots_text = page.locator("#resHotspots").inner_text()
        assert "src/auth/tokens.py : L26–L30" in hotspots_text
        assert "Concurrency" in hotspots_text
        assert "L26:" in hotspots_text

        # 4. Overview slide-over PR details shows hotspots
        page.click(".nav-btn[data-view='overview']")
        page.wait_for_selector("#feedBody tr.clickable", timeout=8000)
        page.locator("#feedBody tr.clickable").first.click()
        page.wait_for_selector("#prDrawer.open", timeout=5000)
        assert "src/auth/tokens.py" in page.locator("#drawerBody").inner_text()

        browser.close()

    assert not page_errors, f"Uncaught JS page errors during E2E flow: {page_errors}"
