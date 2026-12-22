"""Train and evaluate the delay model against the baseline.

Usage:
    python -m ml.train --start 2026-11-16 --end 2026-12-21

Writes models/delay_model.joblib (model + baseline + metadata) and
models/metrics.json (the numbers quoted in the README).
"""

import argparse
import json
from datetime import date, datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from ml.baseline import HistoricalRateBaseline
from ml.features import CATEGORICAL, FEATURES, LATE_THRESHOLD_MIN, NUMERIC, WEATHER, load_dataset, time_split
from ml.model import build_model
from pipeline.db import connect

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def scores(y, p) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "average_precision": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 5),
        "log_loss": round(float(log_loss(y, p)), 5),
    }


def evaluate(train, test, model, baseline) -> dict:
    y_test = test["late"].to_numpy()
    p_model = model.predict_proba(test[FEATURES])[:, 1]
    p_base = baseline.predict_proba(test)
    p_const = np.full(len(test), train["late"].mean())
    result = {
        "model": scores(y_test, p_model),
        "baseline_historical_rate": scores(y_test, p_base),
        "constant_train_rate": scores(y_test, p_const),
        "by_category": {},
    }
    for cat, idx in test.groupby("train_category").groups.items():
        rows = test.index.get_indexer(idx)
        yc = y_test[rows]
        if yc.min() == yc.max():
            continue
        result["by_category"][cat] = {
            "test_arrivals": int(len(rows)),
            "late_rate": round(float(yc.mean()), 4),
            "model": scores(yc, p_model[rows]),
            "baseline_historical_rate": scores(yc, p_base[rows]),
        }
    return result


def train(conn, start: date, end: date, test_fraction: float = 0.25, seed: int = 0) -> dict:
    df = load_dataset(conn, start, end).reset_index(drop=True)
    if df.empty:
        raise RuntimeError("No arrivals in that period. Load data first.")
    train_df, test_df = time_split(df, test_fraction)
    train_df, test_df = train_df.reset_index(drop=True), test_df.reset_index(drop=True)

    model = build_model(seed).fit(train_df[FEATURES], train_df["late"])
    baseline = HistoricalRateBaseline().fit(train_df, train_df["late"])
    metrics = evaluate(train_df, test_df, model, baseline)

    # Ablation: does weather add anything? Same model, weather columns removed.
    no_weather_num = [c for c in NUMERIC if c not in WEATHER]
    no_weather = build_model(seed, CATEGORICAL, no_weather_num).fit(
        train_df[CATEGORICAL + no_weather_num], train_df["late"])
    metrics["model_without_weather"] = scores(
        test_df["late"].to_numpy(),
        no_weather.predict_proba(test_df[CATEGORICAL + no_weather_num])[:, 1])

    # Which features matter? Permutation importance on a test sample (drop in ROC AUC).
    sample = test_df.sample(min(20_000, len(test_df)), random_state=seed)
    imp = permutation_importance(model, sample[FEATURES], sample["late"], scoring="roc_auc",
                                 n_repeats=3, random_state=seed)
    importance = dict(sorted(
        ((f, round(float(m), 4)) for f, m in zip(FEATURES, imp.importances_mean)),
        key=lambda kv: -kv[1]))

    info = {
        "target": f"arrival {LATE_THRESHOLD_MIN}+ minutes late",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_period": [str(train_df["departure_date"].min()), str(train_df["departure_date"].max())],
        "test_period": [str(test_df["departure_date"].min()), str(test_df["departure_date"].max())],
        "train_arrivals": int(len(train_df)),
        "test_arrivals": int(len(test_df)),
        "train_late_rate": round(float(train_df["late"].mean()), 4),
        "test_late_rate": round(float(test_df["late"].mean()), 4),
        "weather_coverage": round(float(df["temperature_c"].notna().mean()), 4),
        "metrics": metrics,
        "permutation_importance_roc_auc": importance,
        "sklearn_version": sklearn.__version__,
        "features": FEATURES,
    }
    return {"model": model, "baseline": baseline, "info": info}


def save(bundle: dict, out_dir: Path = MODELS_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_dir / "delay_model.joblib", compress=3)
    (out_dir / "metrics.json").write_text(json.dumps(bundle["info"], indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the train-delay model")
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    args = parser.parse_args()
    with connect() as conn:
        bundle = train(conn, args.start, args.end)
    save(bundle)
    print(json.dumps({k: bundle["info"][k] for k in
                      ["train_period", "test_period", "train_arrivals", "test_arrivals",
                       "test_late_rate", "weather_coverage", "metrics"]}, indent=2))


if __name__ == "__main__":
    main()
