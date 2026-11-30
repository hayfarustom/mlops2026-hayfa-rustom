import csv
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

import mlflow
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict


# ============================================================
# 1. CONFIGURATION
# ============================================================

MODEL_NAME = "rental-nightly-price"
MODEL_ALIAS = "champion"

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "sqlite:///mlflow.db",
)

MODEL_URI = os.getenv(
    "MODEL_URI",
    f"models:/{MODEL_NAME}@{MODEL_ALIAS}",
)

# Version of the portable model copied for deployment.
# The current portable model is champion version 5.
DEPLOYED_MODEL_VERSION = os.getenv(
    "DEPLOYED_MODEL_VERSION",
    "5",
)

mlflow.set_tracking_uri(TRACKING_URI)

app = FastAPI(
    title="Rental Nightly Price Prediction API",
    description=(
        "Predict rental nightly prices using the "
        "MLflow champion model."
    ),
    version="1.0.0",
)

model = None
model_version = None

from uuid import uuid4

prediction_log = Path(
    os.getenv(
        "PREDICTION_LOG_PATH",
        "logs/online/predictions.csv",
    )
)

run_id = uuid4().hex
prediction_log = prediction_log.parent / run_id / "predictions.csv"

log_lock = Lock()


# ============================================================
# 2. REQUEST SCHEMA
# ============================================================

class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    guests: float | None = None
    bedrooms: float | None = None
    beds: float | None = None

    room: str | None = None
    property: str | None = None

    rating: float | None = None
    reviews_total: float | None = None
    reviews_last_year: float | None = None

    min_nights: float | None = None
    max_nights: float | None = None

    avail_30: float | None = None
    avail_365: float | None = None

    host_listings: float | None = None

    rating_location: float | None = None
    rating_value: float | None = None
    rating_clean: float | None = None


# ============================================================
# 3. RESPONSE SCHEMA
# ============================================================

class PredictionResponse(BaseModel):
    prediction: float
    model_name: str
    model_version: str | None
    model_alias: str | None
    latency_ms: float


# ============================================================
# 4. LOAD MODEL AT STARTUP
# ============================================================

@app.on_event("startup")
def load_champion():
    global model, model_version

    print("\nLoading rental pricing model...")
    print("Model URI:", MODEL_URI)

    if MODEL_URI.startswith("models:/"):

        # Local development:
        # Load the current champion from MLflow Registry.
        client = mlflow.MlflowClient()

        registered_version = (
            client.get_model_version_by_alias(
                MODEL_NAME,
                MODEL_ALIAS,
            )
        )

        model_version = str(
            registered_version.version
        )

    else:

        # Docker deployment:
        # Load the portable model snapshot.
        model_version = None

        if not Path(MODEL_URI).exists():
            raise FileNotFoundError(
                f"Portable model not found: {MODEL_URI}"
            )

    model = mlflow.pyfunc.load_model(MODEL_URI)

    print("\nMODEL LOADED SUCCESSFULLY!")
    print("Model name:", MODEL_NAME)
    print("Model version:", model_version)
    print("Model URI:", MODEL_URI)


# ============================================================
# 5. HEALTH ENDPOINT
# ============================================================

@app.get("/health")
def health():
    return {
        "status": (
            "ok"
            if model is not None
            else "not_ready"
        ),
        "model_name": MODEL_NAME,
        "model_version": model_version,
    }


# ============================================================
# 6. PREDICTION ENDPOINT
# ============================================================

@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict(request: PredictionRequest):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded.",
        )

    # Convert incoming JSON into a pandas DataFrame.
    input_data = request.model_dump()

    input_df = pd.DataFrame(
        [input_data]
    )

    # --------------------------------------------------------
    # Generate prediction
    # --------------------------------------------------------

    start = time.perf_counter()

    try:
        predictions = np.asarray(
            model.predict(input_df)
        ).reshape(-1)

        if len(predictions) != 1:
            raise ValueError(
                "Expected exactly one prediction."
            )

        prediction = float(
            predictions[0]
        )

        if not np.isfinite(prediction):
            raise ValueError(
                "Prediction is not finite."
            )

    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Prediction failed: {exc}",
        ) from exc

    latency_ms = (
        time.perf_counter() - start
    ) * 1000

    # ========================================================
    # 7. LOG EVERY SUCCESSFUL PREDICTION
    # ========================================================

    log_entry: dict[str, Any] = {
        "logged_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "inputs": input_data,
        "prediction": prediction,
        "model_name": MODEL_NAME,
        "model_version": model_version,
        "model_alias": MODEL_ALIAS if MODEL_URI.startswith("models:/") else None,
        "latency_ms": latency_ms,
    }

    prediction_log.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    try:
        with log_lock:
            file_exists = (
                prediction_log.exists()
                and prediction_log.stat().st_size > 0
            )

            with prediction_log.open(
                "a",
                newline="",
                encoding="utf-8",
            ) as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=[
                        "logged_at",
                        "inputs",
                        "prediction",
                        "model_name",
                        "model_version",
                        "model_alias",
                        "latency_ms",
                    ],
                )

                if not file_exists:
                    writer.writeheader()

                writer.writerow({
                    **log_entry,
                    "inputs": json.dumps(input_data, default=str),
                })

    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail="Failed to save prediction log.",
        ) from exc

    # ========================================================
    # 8. RETURN PREDICTION
    # ========================================================

    return PredictionResponse(
        prediction=prediction,
        model_name=MODEL_NAME,
        model_version=model_version,
        model_alias=MODEL_ALIAS if MODEL_URI.startswith("models:/") else None,
        latency_ms=latency_ms,
    )

