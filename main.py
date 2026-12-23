import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from features import add_rolling_features, add_time_features

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
BUFFER_CSV = Path(os.getenv("LIVE_BUFFER_CSV", BASE_DIR / "live_buffer.csv"))

BLYNK_TOKEN = os.getenv("BLYNK_AUTH_TOKEN", "").strip()
BLYNK_BASE_URL = os.getenv("BLYNK_BASE_URL", "https://blynk.cloud/external/api").rstrip("/")
POLL_SECONDS = int(os.getenv("BLYNK_POLL_SECONDS", "60"))
MAX_BUFFER_ROWS = int(os.getenv("MAX_BUFFER_ROWS", "500"))
RESAMPLE_RULE = os.getenv("RESAMPLE_RULE", "5min").strip()  # set to "" to disable resampling

FEATURE_COLUMNS = [
    "level",
    "temp",
    "motor",
    "hour_sin",
    "hour_cos",
    "level_roll_mean_3",
    "level_roll_mean_6",
    "level_roll_mean_12",
    "level_roll_std_3",
    "level_roll_std_6",
    "level_roll_std_12",
    "level_diff_1",
    "level_diff_3",
    "temp_roll_mean_6",
]

ANOMALY_FEATURES = [
    "level_diff_1",
    "level_diff_3",
    "level_roll_std_3",
    "level_roll_std_6",
    "level_roll_std_12",
    "temp",
    "motor",
]

app = FastAPI(title="Smart Water Live Inference API")

allowed_origins_env = os.getenv("CORS_ORIGINS", "*")
origins = ["*"] if allowed_origins_env.strip() == "*" else [
    o.strip() for o in allowed_origins_env.split(",") if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_lock = threading.Lock()
_models: Dict[str, Any] = {}
_stop_event = threading.Event()


def _load_models() -> None:
    paths = {
        "forecast": MODELS_DIR / "level_forecast_model.pkl",
        "pump": MODELS_DIR / "pump_early_warning_model.pkl",
        "anomaly": MODELS_DIR / "anomaly_detection_model.pkl",
    }
    for key, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing model file: {path}")
        _models[key] = joblib.load(path)


def _init_buffer() -> None:
    if not BUFFER_CSV.exists():
        df = pd.DataFrame(columns=["timestamp", "level", "temp", "motor"])
        df.to_csv(BUFFER_CSV, index=False)


def _read_buffer() -> pd.DataFrame:
    _init_buffer()
    df = pd.read_csv(BUFFER_CSV)
    if df.empty:
        return pd.DataFrame(columns=["timestamp", "level", "temp", "motor"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    for col in ["level", "temp", "motor"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["level", "temp", "motor"]).tail(MAX_BUFFER_ROWS).reset_index(drop=True)
    return df


def _write_buffer(df: pd.DataFrame) -> None:
    out = df.tail(MAX_BUFFER_ROWS).copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    out.to_csv(BUFFER_CSV, index=False)


def _fetch_blynk_pin(pin: str) -> float:
    url = f"{BLYNK_BASE_URL}/get"
    resp = requests.get(url, params={"token": BLYNK_TOKEN, pin: ""}, timeout=10)
    resp.raise_for_status()
    payload = resp.json()
    if isinstance(payload, list):
        if not payload:
            raise ValueError(f"Empty response for {pin}")
        return float(payload[0])
    return float(payload)


def poll_blynk_once() -> Dict[str, Any]:
    if not BLYNK_TOKEN:
        raise RuntimeError("BLYNK_AUTH_TOKEN is not set")

    level = _fetch_blynk_pin("v0")
    temp = _fetch_blynk_pin("v1")
    motor_raw = _fetch_blynk_pin("v2")
    motor = 1 if round(motor_raw) >= 1 else 0
    now = datetime.now(timezone.utc)

    row = pd.DataFrame([{
        "timestamp": now,
        "level": float(level),
        "temp": float(temp),
        "motor": int(motor),
    }])

    with _lock:
        df = _read_buffer()
        df = pd.concat([df, row], ignore_index=True)
        df = df.sort_values("timestamp").drop_duplicates("timestamp", keep="last").tail(MAX_BUFFER_ROWS)
        _write_buffer(df)

    return {
        "timestamp": now.isoformat(),
        "level": float(level),
        "temp": float(temp),
        "motor": int(motor),
        "buffer_rows": int(len(df)),
    }


def _prepare_inference_frame(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
    work = work.sort_values("timestamp").drop_duplicates("timestamp", keep="last")

    if RESAMPLE_RULE:
        indexed = work.set_index("timestamp")[["level", "temp", "motor"]].resample(RESAMPLE_RULE).agg({
            "level": "last",
            "temp": "last",
            "motor": "max",
        })
        indexed["level"] = indexed["level"].ffill()
        indexed["temp"] = indexed["temp"].ffill()
        indexed["motor"] = indexed["motor"].ffill().fillna(0).round().astype(int)
        work = indexed.dropna(subset=["level", "temp"]).reset_index()

    # features.py expects naive/consistent datetime for dt.hour/dt.minute
    work["timestamp"] = pd.to_datetime(work["timestamp"]).dt.tz_convert(None)
    work = add_time_features(work)
    work = add_rolling_features(work, level_col="level", temp_col="temp")
    return work


def _background_poller() -> None:
    while not _stop_event.is_set():
        if BLYNK_TOKEN:
            try:
                poll_blynk_once()
            except Exception as exc:
                print(f"[WARN] Blynk poll failed: {exc}")
        _stop_event.wait(POLL_SECONDS)


@app.on_event("startup")
def on_startup() -> None:
    _load_models()
    _init_buffer()
    t = threading.Thread(target=_background_poller, daemon=True)
    t.start()


@app.on_event("shutdown")
def on_shutdown() -> None:
    _stop_event.set()


@app.get("/health")
def health() -> Dict[str, Any]:
    with _lock:
        df = _read_buffer()
    return {
        "status": "ok",
        "blynk_token_configured": bool(BLYNK_TOKEN),
        "models_loaded": list(_models.keys()),
        "buffer_rows": len(df),
        "resample_rule": RESAMPLE_RULE or "raw",
    }


@app.post("/live/poll")
def live_poll() -> Dict[str, Any]:
    try:
        return poll_blynk_once()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))


@app.post("/live/ingest")
def live_ingest(sample: Dict[str, Any]) -> Dict[str, Any]:
    """Optional manual/test endpoint if you want to push a reading without Blynk."""
    try:
        ts = pd.to_datetime(sample.get("timestamp", datetime.now(timezone.utc)), utc=True)
        row = pd.DataFrame([{
            "timestamp": ts,
            "level": float(sample["level"]),
            "temp": float(sample["temp"]),
            "motor": int(sample.get("motor", 0)),
        }])
        with _lock:
            df = _read_buffer()
            df = pd.concat([df, row], ignore_index=True)
            df = df.sort_values("timestamp").drop_duplicates("timestamp", keep="last").tail(MAX_BUFFER_ROWS)
            _write_buffer(df)
        return {"status": "ingested", "buffer_rows": len(df)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/buffer")
def get_buffer(limit: int = Query(default=50, ge=1, le=500)) -> List[Dict[str, Any]]:
    with _lock:
        df = _read_buffer().tail(limit)
    records = df.copy()
    records["timestamp"] = records["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return records.to_dict(orient="records")


@app.get("/live/predict")
def live_predict(refresh: bool = False) -> Dict[str, Any]:
    if refresh and BLYNK_TOKEN:
        try:
            poll_blynk_once()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Blynk refresh failed: {exc}")

    with _lock:
        raw_df = _read_buffer()

    if raw_df.empty:
        raise HTTPException(
            status_code=400,
            detail="Rolling buffer is empty. Set BLYNK_AUTH_TOKEN and call /live/poll or /live/ingest first.",
        )

    feat_df = _prepare_inference_frame(raw_df)
    latest_row = feat_df.iloc[[-1]]

    X_main = latest_row[FEATURE_COLUMNS]
    X_anom = latest_row[ANOMALY_FEATURES]

    forecast_30m = float(_models["forecast"].predict(X_main)[0])

    pump_clf = _models["pump"]
    pump_pred = int(pump_clf.predict(X_main)[0])
    if hasattr(pump_clf, "predict_proba"):
        probs = pump_clf.predict_proba(X_main)[0]
        classes = list(pump_clf.classes_)
        pump_prob = float(probs[classes.index(1)]) if 1 in classes else float(probs[-1])
    else:
        pump_prob = float(pump_pred)

    anom_model = _models["anomaly"]
    anom_raw = int(anom_model.predict(X_anom)[0])  # -1 = anomaly, 1 = normal
    anomaly_flag = 1 if anom_raw == -1 else 0
    anomaly_score = float(-anom_model.score_samples(X_anom)[0])

    latest_raw = raw_df.iloc[-1]
    return {
        "timestamp": pd.to_datetime(latest_raw["timestamp"], utc=True).isoformat(),
        "current_level": float(latest_raw["level"]),
        "current_temp": float(latest_raw["temp"]),
        "motor_on": bool(int(latest_raw["motor"]) == 1),
        "forecast_30m": round(forecast_30m, 2),
        "expected_change": round(forecast_30m - float(latest_raw["level"]), 2),
        "pump_expected": bool(pump_pred == 1),
        "pump_probability": round(pump_prob * 100.0, 1),
        "anomaly_flag": anomaly_flag,
        "anomaly_score": round(anomaly_score, 4),
        "buffer_rows_used": int(len(feat_df)),
    }