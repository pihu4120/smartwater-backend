"""
MODEL 1: Water Level Forecasting (Regression)
------------------------------------------------
Predicts the water level N steps into the future (default: 6 steps =
30 minutes ahead at 5-min sampling), using recent level/temp/motor history.

Why this matters for the project: forecasting the level ahead of time
means the system can warn about an upcoming low-tank or overflow
situation before it happens, not just react to the current reading.
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from features import build_feature_frame, FEATURE_COLUMNS

# All paths are RELATIVE to this script's own folder, so it works no
# matter where you put the whole project folder on your computer.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "synthetic_smart_water_data.csv")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

FORECAST_HORIZON = 6  # 6 steps * 5 min = 30 minutes ahead

def main():
    df = build_feature_frame(CSV_PATH)

    # Target: level FORECAST_HORIZON steps in the future
    df["target_level"] = df["level"].shift(-FORECAST_HORIZON)
    df = df.dropna(subset=["target_level"]).reset_index(drop=True)

    X = df[FEATURE_COLUMNS]
    y = df["target_level"]

    # Chronological split -- NEVER shuffle time series data
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    ts_test = df["timestamp"].iloc[split_idx:]

    model = RandomForestRegressor(
        n_estimators=200, max_depth=10, random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    print("=== Water Level Forecast Model ===")
    print(f"Forecast horizon: {FORECAST_HORIZON} steps ({FORECAST_HORIZON*5} minutes)")
    print(f"MAE:  {mae:.3f} (percentage points)")
    print(f"RMSE: {rmse:.3f}")
    print(f"R^2:  {r2:.4f}")

    # Feature importance
    importances = pd.Series(model.feature_importances_, index=FEATURE_COLUMNS).sort_values(ascending=False)
    print("\nTop features:")
    print(importances.head(6).to_string())

    # Plot actual vs predicted (last 500 test points for readability)
    n_show = min(500, len(preds))
    plt.figure(figsize=(12, 5))
    plt.plot(ts_test.iloc[-n_show:], y_test.iloc[-n_show:].values, label="Actual level", linewidth=1.5)
    plt.plot(ts_test.iloc[-n_show:], preds[-n_show:], label="Predicted level (30 min ahead)", linewidth=1.2, alpha=0.8)
    plt.xlabel("Time")
    plt.ylabel("Water level (%)")
    plt.title("Water Level Forecast: Actual vs Predicted (30 min ahead)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "level_forecast.png"), dpi=150)
    plt.close()

    joblib.dump(model, os.path.join(MODELS_DIR, "level_forecast_model.pkl"))
    print("\nSaved plot to plots/level_forecast.png")
    print("Saved model to models/level_forecast_model.pkl")

    return {"mae": mae, "rmse": rmse, "r2": r2}


if __name__ == "__main__":
    main()
