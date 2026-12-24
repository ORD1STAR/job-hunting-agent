"""Headless browser check of the daily email.

Renders the demo run's email to a file, opens it in headless Chromium, and
checks that it loads without console errors, shows one card per job and that
a cover letter expands. Exit code 0 on success.
"""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.demo import DEMO_TODAY, demo_llm, demo_profile, demo_sources  # noqa: E402
from agent.emailer import render_email  # noqa: E402
from agent.pipeline import run_pipeline  # noqa: E402


def main() -> int:
    result = run_pipeline(demo_profile(), demo_sources(), demo_llm(), today=DEMO_TODAY)
    subject, html = render_email(result.top, result.letters, DEMO_TODAY)
    out_dir = ROOT / ".screenshots"
    out_dir.mkdir(exist_ok=True)
    page_path = out_dir / "email.html"
    page_path.write_text(html, encoding="utf-8")

    problems = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        errors = []
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(page_path.as_uri(), wait_until="load")
        if page.title() != subject:
            problems.append(f"title is {page.title()!r}, expected {subject!r}")
        cards = page.locator(".job-card").count()
        if cards != len(result.top):
            problems.append(f"{cards} cards for {len(result.top)} jobs")
        if result.letters:
            page.locator("details summary").first.click()
            if not page.locator("details[open] div").first.is_visible():
                problems.append("cover letter does not expand")
        page.screenshot(path=str(out_dir / "email.png"), full_page=True)
        browser.close()
    problems += [f"console error: {e}" for e in errors]
    for problem in problems:
        print(f"FAIL {problem}")
    print("browser check passed" if not problems else "browser check failed")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
