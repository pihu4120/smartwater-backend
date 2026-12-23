"""
MODEL 3: Anomaly Detection (Unsupervised)
--------------------------------------------
Detects unusual patterns (e.g. sudden fast draining = possible leak, or
a sensor reading stuck/frozen) WITHOUT using any labels -- because your
real Blynk data won't come with an "is this an anomaly" column.

Uses Isolation Forest on level/temp behaviour (rate of change, rolling
volatility) to flag readings that look statistically unusual.

The is_anomaly column in the synthetic CSV is used ONLY at the bottom of
this script, to check how well the unsupervised model did -- purely for
your own validation. Remove that check when you switch to real data.
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report

from features import build_feature_frame

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "synthetic_smart_water_data.csv")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

ANOMALY_FEATURES = [
    "level_diff_1", "level_diff_3",
    "level_roll_std_3", "level_roll_std_6", "level_roll_std_12",
    "temp", "motor",  # motor state lets the model tell "expected fast
                      # refill because pump is on" apart from a real leak
]


def main():
    df = build_feature_frame(CSV_PATH)
    X = df[ANOMALY_FEATURES]

    # contamination = expected proportion of anomalies; tune this based on
    # how rare you expect leaks/faults to be in your real deployment
    model = IsolationForest(
        n_estimators=200, contamination=0.03, random_state=42, n_jobs=-1
    )
    model.fit(X)

    # -1 = anomaly, 1 = normal -> convert to 1 = anomaly, 0 = normal
    raw_preds = model.predict(X)
    df["predicted_anomaly"] = (raw_preds == -1).astype(int)
    df["anomaly_score"] = -model.score_samples(X)  # higher = more anomalous

    print("=== Anomaly Detection Model ===")
    print("Predicted anomaly rate:", df["predicted_anomaly"].mean().round(4))

    # Plot: level over time with detected anomalies highlighted
    plt.figure(figsize=(14, 5))
    plt.plot(df["timestamp"], df["level"], label="Water level (%)", linewidth=0.8)
    anomalies = df[df["predicted_anomaly"] == 1]
    plt.scatter(anomalies["timestamp"], anomalies["level"], color="red", s=12, label="Detected anomaly", zorder=5)
    plt.xlabel("Time")
    plt.ylabel("Water level (%)")
    plt.title("Detected Anomalies on Water Level Series")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "anomaly_detection.png"), dpi=150)
    plt.close()

    joblib.dump(model, os.path.join(MODELS_DIR, "anomaly_detection_model.pkl"))
    print("Saved plot to plots/anomaly_detection.png")
    print("Saved model to models/anomaly_detection_model.pkl")

    # --- Validation against ground truth (SYNTHETIC DATA ONLY) ---
    if "is_anomaly" in df.columns:
        print("\n--- Validation against synthetic ground truth (for your own testing only) ---")
        print(classification_report(
            df["is_anomaly"], df["predicted_anomaly"],
            target_names=["Normal", "Anomaly"]
        ))


if __name__ == "__main__":
    main()
