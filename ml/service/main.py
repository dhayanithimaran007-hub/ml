"""FastAPI inference service for the existing KisanGuard irrigation model."""

from __future__ import annotations

import json
import math
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, field_validator


SERVICE_DIR = Path(__file__).resolve().parent
DEFAULT_MODELS_DIR = SERVICE_DIR.parent / "models"
MODEL_PATH = Path(os.getenv("KISANGUARD_MODEL_PATH", DEFAULT_MODELS_DIR / "irrigation_model.pkl"))
METADATA_PATH = Path(os.getenv("KISANGUARD_METADATA_PATH", DEFAULT_MODELS_DIR / "irrigation_model_metadata.json"))
EXPECTED_FEATURES = [
    "air_temperature_c",
    "humidity_pct",
    "soil_moisture_pct",
    "soil_temperature_c",
]

model = None


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    air_temperature_c: float
    humidity_pct: float
    soil_moisture_pct: float
    soil_temperature_c: float

    @field_validator(*EXPECTED_FEATURES, mode="before")
    @classmethod
    def validate_sensor_value(cls, value: object) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("must be a numeric value")
        numeric_value = float(value)
        if not math.isfinite(numeric_value):
            raise ValueError("must be finite")
        return numeric_value


class PredictionResponse(BaseModel):
    irrigation_required: int = Field(ge=0, le=1)
    probability_irrigation_required: float = Field(ge=0.0, le=1.0)


def load_model() -> object:
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Model file not found: {MODEL_PATH}")
    if not METADATA_PATH.is_file():
        raise RuntimeError(f"Model metadata file not found: {METADATA_PATH}")

    with METADATA_PATH.open(encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)
    metadata_features = metadata.get("feature_names")
    if metadata_features != EXPECTED_FEATURES:
        raise RuntimeError(
            f"Metadata feature order mismatch: expected {EXPECTED_FEATURES}, found {metadata_features}"
        )

    loaded_model = joblib.load(MODEL_PATH)
    model_features = list(getattr(loaded_model, "feature_names_in_", []))
    if model_features != EXPECTED_FEATURES:
        raise RuntimeError(
            f"Model feature order mismatch: expected {EXPECTED_FEATURES}, found {model_features}"
        )
    return loaded_model


@asynccontextmanager
async def lifespan(_: FastAPI):
    global model
    model = load_model()
    yield
    model = None


app = FastAPI(title="KisanGuard Irrigation Model Service", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, bool | str]:
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    if model is None:
        raise RuntimeError("Model is not loaded.")

    values = pd.DataFrame(
        [[getattr(request, feature) for feature in EXPECTED_FEATURES]],
        columns=EXPECTED_FEATURES,
    )
    try:
        prediction = int(model.predict(values)[0])
        probability = float(model.predict_proba(values)[0][1])
    except Exception as error:
        raise RuntimeError("Model prediction failed.") from error

    return PredictionResponse(
        irrigation_required=prediction,
        probability_irrigation_required=probability,
    )
