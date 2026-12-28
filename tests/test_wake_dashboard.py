"""Tests for the keep-awake script, the only check that the live dashboard works.

The script drives a real browser, so these tests give it fake pages instead: each fake
frame holds some text, and clicking its wake-up button or prediction tab changes that
text the way the real app would. A fake clock makes the waiting loops finish instantly.
"""

import pytest

from scripts import wake_dashboard as wd


class FakeButton:
    def __init__(self, on_click):
        self.on_click = on_click
        self.clicks = 0

    def count(self):
        return 1 if self.on_click else 0

    @property
    def first(self):
        return self

    def click(self):
        self.clicks += 1
        self.on_click()


class FakeFrame:
    def __init__(self, text="", on_wake=None, on_tab=None, broken=False):
        self.text = text
        self.broken = broken
        self.wake_button = FakeButton(on_wake)
        self.tab = FakeButton(on_tab)

    def inner_text(self, selector, timeout):
        if self.broken:
            raise RuntimeError("frame was detached")
        return self.text

    def get_by_role(self, role, name):
        return self.wake_button if role == "button" else self.tab


class FakePage:
    def __init__(self, *frames):
        self.frames = list(frames)


class FakeClock:
    """time.sleep moves this clock forward instead of waiting."""

    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture(autouse=True)
def fake_clock(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(wd, "time", clock)
    return clock


def app_frame(first_tab_text, prediction_text=wd.PREDICTION_READY_TEXT, **kwargs):
    """A frame showing the first tab; clicking the prediction tab adds prediction_text."""
    frame = FakeFrame(first_tab_text, **kwargs)
    frame.tab.on_click = lambda: setattr(frame, "text", frame.text + "\n" + prediction_text)
    return frame


def test_all_text_reads_every_frame_and_skips_broken_ones():
    page = FakePage(FakeFrame("outer page"), FakeFrame(broken=True), FakeFrame("the app"))
    assert wd.all_text(page) == "outer page\nthe app"


def test_healthy_awake_dashboard_passes_without_waking():
    frame = app_frame(f"Punctuality ... {wd.READY_TEXT}")
    assert wd.wait_for_dashboard(FakePage(frame)) == 0
    assert frame.tab.clicks == 1
    assert frame.wake_button.clicks == 0


def test_sleeping_app_is_woken_then_checked():
    frame = app_frame("Zzzz. This app has gone to sleep.")
    frame.wake_button.on_click = lambda: setattr(frame, "text", f"... {wd.READY_TEXT}")
    assert wd.wait_for_dashboard(FakePage(frame)) == 0
    assert frame.wake_button.clicks == 1
    assert frame.tab.clicks == 1


def test_error_on_the_first_tab_fails():
    frame = app_frame("This app has encountered an error. Traceback ...")
    assert wd.wait_for_dashboard(FakePage(frame)) == 1
    assert frame.tab.clicks == 0


def test_error_only_on_the_prediction_tab_fails():
    # What happened on 25 Dec 2026: the first tab was fine, the second showed a KeyError.
    frame = app_frame(f"... {wd.READY_TEXT}", prediction_text="Traceback ... KeyError: 'model'")
    assert wd.wait_for_dashboard(FakePage(frame)) == 1


def test_missing_prediction_tab_fails():
    frame = FakeFrame(f"... {wd.READY_TEXT}")  # no tab to click
    assert wd.wait_for_dashboard(FakePage(frame)) == 1


def test_prediction_tab_that_never_finishes_loading_fails(fake_clock):
    frame = app_frame(f"... {wd.READY_TEXT}", prediction_text="Loading model...")
    assert wd.wait_for_dashboard(FakePage(frame)) == 1
    assert fake_clock.now >= 60


def test_dashboard_that_never_loads_times_out(fake_clock):
    frame = FakeFrame("Please wait...")
    assert wd.wait_for_dashboard(FakePage(frame)) == 1
    assert fake_clock.now >= wd.TIMEOUT_S
