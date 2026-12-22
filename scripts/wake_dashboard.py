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

from playwright.sync_api import sync_playwright

URL = "https://finnish-train-punctuality.streamlit.app/"
READY_TEXT = "Pipeline health"  # last section of the page: rendered means loaded
WAKE_BUTTON = re.compile(r"get this app back up", re.I)
TIMEOUT_S = 240  # waking a sleeping app can take a few minutes


def all_text(page) -> str:
    # The app itself runs inside an iframe on *.streamlit.app, so read every frame.
    texts = []
    for frame in page.frames:
        try:
            texts.append(frame.inner_text("body", timeout=2000))
        except Exception:
            pass
    return "\n".join(texts)


def main(url: str) -> int:
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH") or None)
        page = browser.new_page()
        page.goto(url, wait_until="domcontentloaded", timeout=60_000)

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
                print("Dashboard is up" + (" (after waking it)" if woke else ""))
                return 0
            time.sleep(5)

        print(f"Dashboard did not finish loading within {TIMEOUT_S} s")
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else URL))
