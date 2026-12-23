"""
Shared feature engineering for the Smart Water ML models.

Works on a dataframe with columns: timestamp, level, temp, motor
(manual_mode / manual_pump are optional and ignored by these models,
since they're rare manual overrides rather than predictive signals).

IMPORTANT: This module only uses information that would actually be
available from your real Blynk logger (level, temp, motor, timestamp).
It does NOT use is_anomaly, since your real data won't have that label.
"""

import pandas as pd
import numpy as np


def load_and_prepare(csv_path):
    df = pd.read_csv(csv_path, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def add_time_features(df):
    df = df.copy()
    hour = df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60.0
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return df


def add_rolling_features(df, level_col="level", temp_col="temp"):
    """Rolling stats + rate of change. Assumes a roughly constant sampling
    interval (works fine even if your real data has some jitter)."""
    df = df.copy()

    for window in [3, 6, 12]:  # ~15min, 30min, 1hr at 5-min sampling
        df[f"level_roll_mean_{window}"] = df[level_col].rolling(window, min_periods=1).mean()
        df[f"level_roll_std_{window}"] = df[level_col].rolling(window, min_periods=1).std().fillna(0)

    df["level_diff_1"] = df[level_col].diff().fillna(0)
    df["level_diff_3"] = df[level_col].diff(3).fillna(0)
    df["temp_roll_mean_6"] = df[temp_col].rolling(6, min_periods=1).mean()

    return df


def build_feature_frame(csv_path):
    """One entry point used by all three training scripts."""
    df = load_and_prepare(csv_path)
    df = add_time_features(df)
    df = add_rolling_features(df)
    return df


FEATURE_COLUMNS = [
    "level", "temp", "motor",
    "hour_sin", "hour_cos",
    "level_roll_mean_3", "level_roll_mean_6", "level_roll_mean_12",
    "level_roll_std_3", "level_roll_std_6", "level_roll_std_12",
    "level_diff_1", "level_diff_3",
    "temp_roll_mean_6",
]
