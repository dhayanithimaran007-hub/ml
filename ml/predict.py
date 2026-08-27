"""Predict irrigation requirement using the selected KisanGuard model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "models" / "irrigation_model.pkl"
FEATURE_NAMES = [
    "air_temperature_c",
    "humidity_pct",
    "soil_moisture_pct",
    "soil_temperature_c",
]


def _validate_value(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a numeric value.")
    numeric_value = float(value)
    if not np.isfinite(numeric_value):
        raise ValueError(f"{name} must be finite.")
    return numeric_value


def predict_irrigation(
    air_temperature_c: float,
    humidity_pct: float,
    soil_moisture_pct: float,
    soil_temperature_c: float,
) -> dict[str, int | float]:
    """Return the binary irrigation decision and class-1 probability."""
    values = {
        "air_temperature_c": _validate_value("air_temperature_c", air_temperature_c),
        "humidity_pct": _validate_value("humidity_pct", humidity_pct),
        "soil_moisture_pct": _validate_value("soil_moisture_pct", soil_moisture_pct),
        "soil_temperature_c": _validate_value("soil_temperature_c", soil_temperature_c),
    }
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}. Run train.py first.")

    model = joblib.load(MODEL_PATH)
    input_frame = pd.DataFrame([values], columns=FEATURE_NAMES)
    prediction = int(model.predict(input_frame)[0])
    probability = float(model.predict_proba(input_frame)[0, 1])
    return {
        "irrigation_required": prediction,
        "probability_irrigation_required": probability,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict KisanGuard irrigation requirement")
    parser.add_argument("--air_temperature_c", type=float, required=True)
    parser.add_argument("--humidity_pct", type=float, required=True)
    parser.add_argument("--soil_moisture_pct", type=float, required=True)
    parser.add_argument("--soil_temperature_c", type=float, required=True)
    parser.add_argument("--json", action="store_true", help="Output JSON only")
    args = parser.parse_args()
    result = predict_irrigation(
        air_temperature_c=args.air_temperature_c,
        humidity_pct=args.humidity_pct,
        soil_moisture_pct=args.soil_moisture_pct,
        soil_temperature_c=args.soil_temperature_c,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Irrigation required: {result['irrigation_required']}")
        print(f"Probability: {result['probability_irrigation_required']:.4f}")


if __name__ == "__main__":
    main()
