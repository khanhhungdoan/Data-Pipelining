"""Tests for `python -m ml.train`, the command the monthly retrain-check workflow runs.

Training itself is tested in test_ml.py. These tests replace the database and the
training step with small fakes, so they check only what the command does with the
result: which days it trains on, what it saves, what it writes to the GitHub job
summary, and whether it exits with an error when the model does not beat the baseline.
They need no database.
"""

import json
import sys
from contextlib import contextmanager
from datetime import date

import pytest

from ml import train as train_module

OLDEST_DAY = date(2026, 11, 16)
TODAY = date(2027, 1, 2)


def _category(ap_ci, auc_ci):
    """Metrics for one train category, in the same shape that train() returns."""
    return {
        "test_arrivals": 1000,
        "late_rate": 0.07,
        "model": {"average_precision": 0.40, "roc_auc": 0.76},
        "baseline_historical_rate": {"average_precision": 0.29, "roc_auc": 0.75},
        "model_vs_baseline": {
            "average_precision": {"difference": sum(ap_ci) / 2, "ci95": ap_ci},
            "roc_auc": {"difference": sum(auc_ci) / 2, "ci95": auc_ci},
        },
    }


def _bundle(ap_ci):
    info = {
        "train_period": ["2026-11-16", "2026-12-24"],
        "test_period": ["2026-12-25", "2027-01-01"],
        "train_arrivals": 4000,
        "test_arrivals": 1000,
        "test_late_rate": 0.07,
        "metrics": {"by_category": {"Commuter": _category(ap_ci, [0.005, 0.02])}},
    }
    return {"model": "fake model", "baseline": "fake baseline", "info": info}


@pytest.fixture
def fake_training(monkeypatch):
    """Replace the database and train(). Returns a dict that records how train() was called."""
    calls = {}

    class FakeResult:
        def fetchone(self):
            return (OLDEST_DAY,)

    class FakeConn:
        def execute(self, sql):
            assert "min(departure_date)" in sql  # only --all-available asks the database
            return FakeResult()

    @contextmanager
    def fake_connect():
        yield FakeConn()

    def fake_train(conn, start, end):
        calls["start"], calls["end"] = start, end
        return calls["bundle"]

    monkeypatch.setattr(train_module, "connect", fake_connect)
    monkeypatch.setattr(train_module, "train", fake_train)
    monkeypatch.setattr(train_module, "finnish_today", lambda: TODAY)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    return calls


def _run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["python -m ml.train", *args])
    train_module.main()


def test_check_fails_with_reasons_when_the_model_does_not_beat_the_baseline(
        fake_training, monkeypatch, tmp_path, capsys):
    fake_training["bundle"] = _bundle(ap_ci=[-0.01, 0.03])  # gap within the noise
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))

    with pytest.raises(SystemExit) as exit_info:
        _run(monkeypatch, "--all-available", "--check", "--out", str(tmp_path / "retrained"))

    assert exit_info.value.code == 1  # this is what makes the monthly workflow fail
    out = capsys.readouterr().out
    assert "Model does not beat the baseline" in out
    assert "Commuter: average precision not clearly better" in out
    # The job summary and the model files are still written, so the failed run can be reviewed.
    assert "| Commuter | 0.400 | 0.290 |" in summary.read_text()
    assert (tmp_path / "retrained" / "delay_model.joblib").exists()


def test_check_passes_and_saves_the_model_when_it_beats_the_baseline(
        fake_training, monkeypatch, tmp_path):
    fake_training["bundle"] = _bundle(ap_ci=[0.10, 0.13])
    out_dir = tmp_path / "retrained"

    _run(monkeypatch, "--all-available", "--check", "--out", str(out_dir))  # no SystemExit

    saved = json.loads((out_dir / "metrics.json").read_text())
    assert saved["test_period"] == ["2026-12-25", "2027-01-01"]
    assert (out_dir / "delay_model.joblib").exists()


def test_all_available_trains_from_the_oldest_day_up_to_yesterday(fake_training, monkeypatch, tmp_path):
    fake_training["bundle"] = _bundle(ap_ci=[0.10, 0.13])
    _run(monkeypatch, "--all-available", "--out", str(tmp_path))
    assert fake_training["start"] == OLDEST_DAY
    assert fake_training["end"] == date(2027, 1, 1)  # today's data is still incomplete


def test_start_and_end_are_passed_through(fake_training, monkeypatch, tmp_path):
    fake_training["bundle"] = _bundle(ap_ci=[0.10, 0.13])
    _run(monkeypatch, "--start", "2026-11-20", "--end", "2026-12-10", "--out", str(tmp_path))
    assert (fake_training["start"], fake_training["end"]) == (date(2026, 11, 20), date(2026, 12, 10))


def test_without_dates_it_stops_with_a_clear_message(fake_training, monkeypatch, capsys):
    with pytest.raises(SystemExit) as exit_info:
        _run(monkeypatch)
    assert exit_info.value.code == 2  # argparse's code for a usage error
    assert "give --start and --end, or --all-available" in capsys.readouterr().err
    assert "start" not in fake_training  # nothing was trained


def test_without_check_a_weak_model_does_not_fail_the_command(fake_training, monkeypatch, tmp_path):
    fake_training["bundle"] = _bundle(ap_ci=[-0.01, 0.03])
    _run(monkeypatch, "--all-available", "--out", str(tmp_path))  # no SystemExit
