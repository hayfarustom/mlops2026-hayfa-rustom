import os
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from rental_pricing.pipeline import PipelineStage


class BatchScoring(PipelineStage):
    """
    Load a registered MLflow model, predict prices,
    save results, and log every prediction.
    """

    def __init__(
        self,
        model_name="rental-nightly-price",
        tracking_uri=None,
    ):
        self.model_name = model_name
        mlflow.set_tracking_uri(
            tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
)

    def run(
        self,
        input_path,
        output_path,
        model_uri=None,
    ):
        # ----------------------------------------
        # 1. Load input CSV
        # ----------------------------------------

        df = pd.read_csv(input_path)

        if "row_id" not in df.columns:
            raise ValueError(
                "Input CSV must contain a row_id column."
            )

        print("Input rows:", len(df))

        # ----------------------------------------
        # 2. Resolve model version
        # ----------------------------------------

        if model_uri is None:
            model_uri = (
                f"models:/{self.model_name}@champion"
            )

        client = mlflow.MlflowClient()

        if model_uri.startswith("models:/") and "@" in model_uri:
            registered_name, alias = (
                model_uri.removeprefix("models:/").rsplit("@", 1)
            )

            model_version = client.get_model_version_by_alias(
                registered_name,
                alias,
            )

            resolved_version = model_version.version
            resolved_alias = alias
            resolved_name = registered_name

        else:
            resolved_version = None 
            resolved_alias = None 
            resolved_name = self.model_name

        # ----------------------------------------
        # 3. Load registered model
        # ----------------------------------------

        model = mlflow.pyfunc.load_model(model_uri)

        X = df.drop(
            columns=["nightly_price"],
            errors="ignore",
        )

        # ----------------------------------------
        # 4. Predict
        # ----------------------------------------

        start = time.perf_counter()

        predictions = np.asarray(model.predict(X)).reshape(-1)

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        if len(predictions) != len(df):
            raise ValueError(
                "Prediction count does not match input count."
            )

        if not np.isfinite(predictions).all():
            raise ValueError(
                "Predictions contain NaN or infinity."
            )

        # ----------------------------------------
        # 5. Save output CSV
        # ----------------------------------------

        output = pd.DataFrame(
            {
                "row_id": df["row_id"].to_numpy(),
                "prediction": predictions,
            }
        )

        output_file = Path(output_path)
        output_file.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        output.to_csv(output_file, index=False)

        # ----------------------------------------
        # 6. Log every prediction
        # ----------------------------------------

        run_id = uuid.uuid4().hex

        log_dir = Path("logs") / run_id
        log_dir.mkdir(parents=True, exist_ok=True)

        latency_per_row = (
            elapsed_ms / len(df)
            if len(df) > 0
            else 0.0
        )

        logged_at = datetime.now(UTC).isoformat()

        logs = pd.DataFrame(
            {
                "logged_at": [logged_at] * len(df),
                "inputs": [
                    row.to_json()
                    for _, row in X.iterrows()
                ],
                "prediction": predictions,
                "model_name": [resolved_name] * len(df),
                "model_version": [resolved_version] * len(df),
                "model_alias": [resolved_alias] * len(df),
                "latency_ms": [latency_per_row] * len(df),
            }
        )

        log_path = log_dir / "predictions.csv"
        logs.to_csv(log_path, index=False)

        # ----------------------------------------
        # 7. Final results
        # ----------------------------------------

        print("\nBATCH SCORING COMPLETED!")
        print("Model URI:", model_uri)
        print("Model version:", resolved_version)
        print("Predictions:", len(predictions))
        print("Output:", output_file)
        print("Prediction log:", log_path)

        return output