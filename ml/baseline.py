"""The baseline every model must beat: a station's historical late rate.

Rate of late arrivals per (station, hour of day, train category) in the training
period, smoothed toward the station's overall rate (and that toward the global
rate) so rarely seen combinations don't get extreme 0% or 100% estimates.
"""

import pandas as pd

KEYS = ["station", "hour", "train_category"]


class HistoricalRateBaseline:
    def __init__(self, smoothing: float = 20.0):
        self.smoothing = smoothing

    def fit(self, df: pd.DataFrame, y: pd.Series) -> "HistoricalRateBaseline":
        d = df[KEYS].assign(late=y.values)
        m = self.smoothing
        self.global_rate_ = float(d["late"].mean())
        station = d.groupby(["station", "train_category"])["late"].agg(["sum", "count"])
        station["rate"] = (station["sum"] + m * self.global_rate_) / (station["count"] + m)
        self.station_rate_ = station["rate"]
        fine = d.groupby(KEYS)["late"].agg(["sum", "count"]).reset_index()
        prior = fine.set_index(["station", "train_category"]).index.map(self.station_rate_)
        fine["rate"] = (fine["sum"] + m * prior.to_numpy()) / (fine["count"] + m)
        self.rate_ = fine.set_index(KEYS)["rate"]
        return self

    def predict_proba(self, df: pd.DataFrame):
        idx = pd.MultiIndex.from_frame(df[KEYS])
        p = pd.Series(self.rate_.reindex(idx).to_numpy(), index=df.index)
        fallback = pd.MultiIndex.from_frame(df[["station", "train_category"]])
        p = p.fillna(pd.Series(self.station_rate_.reindex(fallback).to_numpy(), index=df.index))
        p = p.fillna(self.global_rate_)
        return p.to_numpy()
