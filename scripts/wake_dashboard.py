"""Open the live dashboard like a visitor would, waking it if it's asleep.

Streamlit Community Cloud puts free apps to sleep after 12 hours without
traffic, and a visitor then sees a "get this app back up" button instead of
the dashboard. A plain HTTP request may not count as a visit, so this uses a
real headless browser, clicks the wake-up button if it's there, and waits
until the dashboard has actually rendered.

It also works as a basic uptime check: it exits with an error if the page
never finishes loading or shows an exception, so the workflow run turns red.

Usage: python scripts/wake_dashboard.py [URL]
"""

import os
import re
import sys
import time

URL = "https://finnish-train-punctuality.streamlit.app/"
READY_TEXT = "Pipeline health"  # last section of the page: rendered means loaded
PREDICTION_TAB = "Delay prediction"
PREDICTION_READY_TEXT = "Intervals come from"  # caption under its last table
WAKE_BUTTON = re.compile(r"get this app back up", re.I)
TIMEOUT_S = 240  # waking a sleeping app can take a few minutes


def all_text(page) -> str:
    # The app itself runs inside an iframe on *.streamlit.app, so read every frame.
    texts = []
    for frame in page.frames:
        try:
            texts.append(frame.inner_text("body", timeout=2000))
        except Exception as e:
            # Frames come and go while Streamlit loads (detached, still navigating, timed
            # out), and Playwright reports these with several error types. Skip the frame,
            # but say so, so a real problem still shows up in the workflow log.
            print(f"Skipped a frame ({type(e).__name__}): {str(e).splitlines()[0][:120] if str(e) else ''}",
                  file=sys.stderr)
    return "\n".join(texts)


def check_prediction_tab(page) -> int:
    """Open the second tab too. Its text is hidden until clicked, so an error there
    (like a KeyError in its results table on 25 Dec 2026) was invisible to this check."""
    for frame in page.frames:
        tab = frame.get_by_role("tab", name=PREDICTION_TAB)
        if tab.count():
            tab.first.click()
            break
    else:
        print("Could not find the prediction tab")
        return 1
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        text = all_text(page)
        if "Traceback" in text or "This app has encountered an error" in text:
            print("Prediction tab shows an error:\n" + text[-2000:])
            return 1
        if PREDICTION_READY_TEXT in text:
            print("Prediction tab is up")
            return 0
        time.sleep(3)
    print("Prediction tab did not finish loading within 60 s")
    return 1


def wait_for_dashboard(page) -> int:
    """Wake the app if needed, wait for the first tab, then check the second. 0 means healthy."""
    woke = False
    deadline = time.monotonic() + TIMEOUT_S
    while time.monotonic() < deadline:
        if not woke:
            for frame in page.frames:
                button = frame.get_by_role("button", name=WAKE_BUTTON)
                if button.count():
                    print("App was asleep, clicking the wake-up button")
                    button.first.click()
                    woke = True
                    break
        text = all_text(page)
        if "Traceback" in text or "This app has encountered an error" in text:
            print("Dashboard loaded but shows an error:\n" + text[:2000])
            return 1
        if READY_TEXT in text:
            print("Punctuality tab is up" + (" (after waking it)" if woke else ""))
            return check_prediction_tab(page)
        time.sleep(5)

    print(f"Dashboard did not finish loading within {TIMEOUT_S} s")
    return 1


def main(url: str) -> int:
    # Imported here, not at the top, so the checks above can be tested without Playwright.
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH") or None)
        page = browser.new_page()
        page.goto(url, wait_until="domcontentloaded", timeout=60_000)
        return wait_for_dashboard(page)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else URL))
