"""
MODEL 2: Pump Activation Early-Warning (Classification)
---------------------------------------------------------
Your firmware already turns the pump on/off automatically using a fixed
10%/90% rule -- so just predicting the CURRENT motor state is trivial and
not very useful as an ML task.

Instead, this model answers a more useful question:
"Given current conditions, will the pump turn ON within the next 30
minutes?" -- an early warning, useful for notifications or for deciding
whether manual intervention might be needed soon.

Label definition:
  1 = motor is currently OFF, and will turn ON at some point in the next
      FORECAST_HORIZON steps
  0 = otherwise
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from features import build_feature_frame, FEATURE_COLUMNS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "synthetic_smart_water_data.csv")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

FORECAST_HORIZON = 6  # look 30 minutes ahead


def main():
    df = build_feature_frame(CSV_PATH)

    # Will the motor turn ON at any point in the next N steps?
    future_motor_max = df["motor"].shift(-1).rolling(FORECAST_HORIZON, min_periods=1).max().shift(-(FORECAST_HORIZON - 1))
    df["will_turn_on_soon"] = ((df["motor"] == 0) & (future_motor_max.fillna(0) == 1)).astype(int)

    df = df.iloc[:-FORECAST_HORIZON].reset_index(drop=True)  # drop rows without full future window

    X = df[FEATURE_COLUMNS]
    y = df["will_turn_on_soon"]

    print("Class balance (will_turn_on_soon):")
    print(y.value_counts(normalize=True).round(3).to_string())

    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    model = RandomForestClassifier(
        n_estimators=200, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    print("\n=== Pump Activation Early-Warning Model ===")
    print(classification_report(y_test, preds, target_names=["No trigger soon", "Will trigger soon"]))

    cm = confusion_matrix(y_test, preds)
    disp = ConfusionMatrixDisplay(cm, display_labels=["No trigger soon", "Will trigger soon"])
    fig, ax = plt.subplots(figsize=(5, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.title("Pump Early-Warning: Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "pump_classifier_confusion_matrix.png"), dpi=150)
    plt.close()

    importances = pd.Series(model.feature_importances_, index=FEATURE_COLUMNS).sort_values(ascending=False)
    print("Top features:")
    print(importances.head(6).to_string())

    joblib.dump(model, os.path.join(MODELS_DIR, "pump_early_warning_model.pkl"))
    print("\nSaved plot to plots/pump_classifier_confusion_matrix.png")
    print("Saved model to models/pump_early_warning_model.pkl")


if __name__ == "__main__":
    main()
