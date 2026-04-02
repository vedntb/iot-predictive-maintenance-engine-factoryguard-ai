from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FeatureConfig:
    lags: tuple[int, ...] = (1, 2)
    rolling_windows: tuple[int, ...] = (1, 4, 8)  # in hours
    ema_spans: tuple[int, ...] = (4, 8)


SENSOR_COLS = ["vibration", "temperature", "pressure"]


def create_temporal_features(
    df: pd.DataFrame,
    config: FeatureConfig = FeatureConfig(),
    machine_col: str = "machine_id",
    time_col: str = "timestamp",
) -> pd.DataFrame:
    """
    Create lag/rolling/EMA features using only past values.
    """

    df = df.sort_values([machine_col, time_col]).copy()
    out = df.copy()

    for col in SENSOR_COLS:
        # Lag features: t-1, t-2, ...
        for lag in config.lags:
            out[f"{col}_lag{lag}"] = out.groupby(machine_col)[col].shift(lag)

        # Rolling window stats over the past window (exclude current timestamp).
        # We shift by 1 before rolling so we never use future information.
        past = out.groupby(machine_col)[col].shift(1)
        for w in config.rolling_windows:
            out[f"{col}_roll_mean_{w}h"] = past.groupby(out[machine_col]).transform(
                lambda x: x.rolling(window=w, min_periods=w).mean()
            )
            out[f"{col}_roll_std_{w}h"] = past.groupby(out[machine_col]).transform(
                # ddof=0 ensures window=1 doesn't produce NaN std values.
                lambda x: x.rolling(window=w, min_periods=w).std(ddof=0)
            )

        # EMA features over the past (exclude current).
        for span in config.ema_spans:
            out[f"{col}_ema_{span}"] = past.groupby(out[machine_col]).transform(
                lambda x: x.ewm(span=span, adjust=False).mean()
            )

    return out


def make_time_based_split(
    df: pd.DataFrame,
    train_ratio: float = 0.7,
    machine_col: str = "machine_id",
    time_col: str = "timestamp",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split within each machine timeline to reduce temporal leakage.
    """

    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for _, g in df.groupby(machine_col):
        g = g.sort_values(time_col)
        cutoff = int(len(g) * train_ratio)
        cutoff = max(1, min(cutoff, len(g) - 1))
        train_parts.append(g.iloc[:cutoff])
        test_parts.append(g.iloc[cutoff:])

    train_df = pd.concat(train_parts, axis=0).sort_values([machine_col, time_col])
    test_df = pd.concat(test_parts, axis=0).sort_values([machine_col, time_col])
    return train_df, test_df


def get_feature_columns(df: pd.DataFrame, label_col: str = "failure_within_24h") -> list[str]:
    """
    Choose all engineered feature columns while excluding identifiers and labels.
    """

    drop_cols = {label_col, "machine_id", "timestamp"}
    feature_cols = [c for c in df.columns if c not in drop_cols and c not in SENSOR_COLS]
    # include current sensor readings too
    feature_cols = SENSOR_COLS + feature_cols
    return feature_cols

