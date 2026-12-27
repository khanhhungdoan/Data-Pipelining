"""Train and evaluate the delay model against the baseline.

Usage:
    python -m ml.train --start 2026-11-16 --end 2026-12-21
    python -m ml.train --all-available --check    # used by the monthly workflow

Writes models/delay_model.joblib (model + baseline + metadata) and
models/metrics.json (the numbers quoted in the README).
"""

import argparse
import json
import os
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.inspection import permutation_importance

from ml.baseline import HistoricalRateBaseline
from ml.evaluation import bootstrap_differences, scores
from ml.features import CATEGORICAL, FEATURES, LATE_THRESHOLD_MIN, NUMERIC, WEATHER, load_dataset, time_split
from ml.model import build_model
from pipeline.db import connect
from pipeline.sources.digitraffic_trains import finnish_today

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def _fit_variant(train_df, test_df, numeric, seed):
    m = build_model(seed, CATEGORICAL, numeric).fit(train_df[CATEGORICAL + numeric], train_df["late"])
    return scores(test_df["late"].to_numpy(), m.predict_proba(test_df[CATEGORICAL + numeric])[:, 1])


def evaluate(train_df, test_df, model, baseline, n_boot: int = 2000, seed: int = 0) -> dict:
    y = test_df["late"].to_numpy()
    p_model = model.predict_proba(test_df[FEATURES])[:, 1]
    p_base = baseline.predict_proba(test_df)
    clusters = (test_df["departure_date"].astype(str) + "/" + test_df["train_number"].astype(str)).to_numpy()
    result = {
        # Per train category first: the overall AUC is flattered by the easy
        # commuter-vs-long-distance difference, which the timetable gives for free.
        "by_category": {},
        "overall": {
            "test_arrivals": int(len(y)),
            "late_rate": round(float(y.mean()), 4),
            "model": scores(y, p_model),
            "baseline_historical_rate": scores(y, p_base),
            "constant_train_rate": scores(y, np.full(len(y), train_df["late"].mean())),
            "model_vs_baseline": bootstrap_differences(y, p_model, p_base, clusters, n_boot, seed),
        },
    }
    # Categories that cannot be scored (absent from the test days, or every test
    # arrival late / every one on time) are listed, so the gate can refuse them.
    result["skipped_categories"] = sorted(set(train_df["train_category"]) - set(test_df["train_category"]))
    for cat in sorted(test_df["train_category"].unique()):
        mask = (test_df["train_category"] == cat).to_numpy()
        if y[mask].min() == y[mask].max():
            result["skipped_categories"].append(cat)
            continue
        result["by_category"][cat] = {
            "test_arrivals": int(mask.sum()),
            "late_rate": round(float(y[mask].mean()), 4),
            "model": scores(y[mask], p_model[mask]),
            "baseline_historical_rate": scores(y[mask], p_base[mask]),
            "model_vs_baseline": bootstrap_differences(
                y[mask], p_model[mask], p_base[mask], clusters[mask], n_boot, seed),
        }
    return result


def train(conn, start: date, end: date, test_fraction: float = 0.25, seed: int = 0,
          n_boot: int = 2000) -> dict:
    df = load_dataset(conn, start, end).reset_index(drop=True)
    if df.empty:
        raise RuntimeError("No arrivals in that period.")
    train_df, test_df = time_split(df, test_fraction)
    train_df, test_df = train_df.reset_index(drop=True), test_df.reset_index(drop=True)

    model = build_model(seed).fit(train_df[FEATURES], train_df["late"])
    baseline = HistoricalRateBaseline().fit(train_df, train_df["late"])
    metrics = evaluate(train_df, test_df, model, baseline, n_boot, seed)

    # Ablations on the same split: what do the weather features add?
    no_weather = [c for c in NUMERIC if c not in WEATHER]
    metrics["ablations"] = {
        "without_weather": _fit_variant(train_df, test_df, no_weather, seed),
        "without_precipitation": _fit_variant(
            train_df, test_df, [c for c in NUMERIC if c != "precip_mm"], seed),
    }

    sample = test_df.sample(min(20_000, len(test_df)), random_state=seed)
    imp = permutation_importance(model, sample[FEATURES], sample["late"], scoring="roc_auc",
                                 n_repeats=5, random_state=seed)
    importance = {f: {"mean": round(float(m), 4), "std": round(float(s), 4)}
                  for f, m, s in sorted(zip(FEATURES, imp.importances_mean, imp.importances_std),
                                        key=lambda t: -t[1])}

    info = {
        "target": f"arrival {LATE_THRESHOLD_MIN}+ minutes late",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_period": [str(train_df["departure_date"].min()), str(train_df["departure_date"].max())],
        "test_period": [str(test_df["departure_date"].min()), str(test_df["departure_date"].max())],
        "train_arrivals": int(len(train_df)),
        "test_arrivals": int(len(test_df)),
        "train_late_rate": round(float(train_df["late"].mean()), 4),
        "test_late_rate": round(float(test_df["late"].mean()), 4),
        "metrics": metrics,
        "permutation_importance_roc_auc": importance,
        "sklearn_version": sklearn.__version__,
        "features": FEATURES,
    }
    return {"model": model, "baseline": baseline, "info": info}


def beats_baseline(info: dict) -> list[str]:
    """Reasons the retrained model should NOT be trusted (empty list = fine).

    Decided on the bootstrap intervals, not on point estimates: a gap smaller than
    the noise between training runs would make the monthly check pass or fail at
    random. Per train category:
    - average precision (finding the arrivals that do end up late, what the model
      is for) must be clearly better: the interval's lower end above zero;
    - ROC AUC must not be clearly worse: the interval's upper end not below zero.
    """
    problems = [f"{cat}: could not be evaluated (no test arrivals, or all of them late or all on time)"
                for cat in info["metrics"].get("skipped_categories", [])]
    if not info["metrics"]["by_category"]:
        problems.append("No train category could be evaluated")
    for cat, m in info["metrics"]["by_category"].items():
        ap, auc = m["model_vs_baseline"]["average_precision"], m["model_vs_baseline"]["roc_auc"]
        if ap["ci95"][0] <= 0:
            problems.append(f"{cat}: average precision not clearly better than the baseline "
                            f"(difference {ap['difference']:+.3f}, 95% interval {ap['ci95'][0]:+.3f} to {ap['ci95'][1]:+.3f})")
        if auc["ci95"][1] < 0:
            problems.append(f"{cat}: ROC AUC clearly worse than the baseline "
                            f"(difference {auc['difference']:+.3f}, 95% interval {auc['ci95'][0]:+.3f} to {auc['ci95'][1]:+.3f})")
    return problems


def _diff(d: dict) -> str:
    return f"{d['difference']:+.3f} ({d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f})"


def markdown_summary(info: dict) -> str:
    lines = [f"Trained on {info['train_period'][0]} to {info['train_period'][1]}, "
             f"tested on {info['test_period'][0]} to {info['test_period'][1]} "
             f"({info['test_arrivals']:,} arrivals, {info['test_late_rate']:.1%} late).", "",
             "| Trains | Avg. precision model | baseline | difference (95% interval) "
             "| ROC AUC model | baseline | difference (95% interval) |",
             "|---|---|---|---|---|---|---|"]
    for cat, m in info["metrics"]["by_category"].items():
        d = m["model_vs_baseline"]
        lines.append(f"| {cat} | {m['model']['average_precision']:.3f} | "
                     f"{m['baseline_historical_rate']['average_precision']:.3f} | {_diff(d['average_precision'])} | "
                     f"{m['model']['roc_auc']:.3f} | {m['baseline_historical_rate']['roc_auc']:.3f} | "
                     f"{_diff(d['roc_auc'])} |")
    return "\n".join(lines) + "\n"


def save(bundle: dict, out_dir: Path = MODELS_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_dir / "delay_model.joblib", compress=3)
    (out_dir / "metrics.json").write_text(json.dumps(bundle["info"], indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the train-delay model")
    parser.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--end", type=date.fromisoformat)
    parser.add_argument("--all-available", action="store_true",
                        help="Use every day in ml_arrivals up to yesterday.")
    parser.add_argument("--check", action="store_true",
                        help="Exit with an error if the model isn't clearly better than the baseline "
                             "in every category (see beats_baseline).")
    parser.add_argument("--out", type=Path, default=MODELS_DIR)
    args = parser.parse_args()
    with connect() as conn:
        if args.all_available:
            start = conn.execute("SELECT min(departure_date) FROM ml_arrivals").fetchone()[0]
            end = finnish_today() - timedelta(days=1)
        elif args.start and args.end:
            start, end = args.start, args.end
        else:
            parser.error("give --start and --end, or --all-available")
        bundle = train(conn, start, end)
    save(bundle, args.out)
    info = bundle["info"]
    print(json.dumps({k: info[k] for k in ["train_period", "test_period", "train_arrivals",
                                           "test_arrivals", "test_late_rate"]}, indent=2))
    print(json.dumps(info["metrics"]["by_category"], indent=2))
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as f:
            f.write(markdown_summary(info))
    if args.check and (problems := beats_baseline(info)):
        print("Model does not beat the baseline:\n" + "\n".join(problems))
        sys.exit(1)


if __name__ == "__main__":
    main()
