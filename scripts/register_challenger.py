import joblib
import mlflow
import mlflow.pyfunc
import pandas as pd
import numpy as np

from pathlib import Path


# ============================================================
# 1. CONFIGURATION
# ============================================================

MODEL_NAME = "rental-nightly-price"

PIPELINE_PATH = Path("release/challenger_pipeline.joblib")

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("rental-pricing-drop2")

client = mlflow.MlflowClient()


# ============================================================
# 2. MLFLOW MODEL WRAPPER
# ============================================================

class RentalPriceMLflowModel(mlflow.pyfunc.PythonModel):

    def load_context(self, context):
        self.pipeline = joblib.load(
            context.artifacts["pipeline"]
        )

    def predict(self, context, model_input, params=None):

        if not isinstance(model_input, pd.DataFrame):
            raise TypeError(
                "Model input must be a pandas DataFrame."
            )

        predictions = self.pipeline.predict(model_input)

        return np.asarray(predictions)


# ============================================================
# 3. LOAD CHALLENGER PIPELINE
# ============================================================

if not PIPELINE_PATH.exists():
    raise FileNotFoundError(
        f"Pipeline not found: {PIPELINE_PATH}"
    )

# Only load model files created by you or from trusted sources.
pipeline = joblib.load(PIPELINE_PATH)

print("CHALLENGER PIPELINE LOADED!")


# ============================================================
# 4. TEST PIPELINE BEFORE REGISTRATION
# ============================================================

df = pd.read_csv("data/listings - drop 2.csv")

X = df.drop(
    columns=["nightly_price"],
    errors="ignore"
)

predictions = pipeline.predict(X)

assert len(predictions) == len(X)
assert np.isfinite(predictions).all()

print("\nLOCAL PIPELINE TEST")
print("Input rows:", len(X))
print("Predictions:", len(predictions))
print("Missing predictions:", np.isnan(predictions).sum())

print("LOCAL TEST PASSED!")


# ============================================================
# 5. CHECK EXISTING CHAMPION
# ============================================================

champion_before = client.get_model_version_by_alias(
    MODEL_NAME,
    "champion"
)

print("\nCURRENT CHAMPION VERSION:")
print(champion_before.version)


# ============================================================
# 6. REGISTER CHALLENGER WITHOUT STRICT INPUT SCHEMA
# ============================================================

with mlflow.start_run(
    run_name="drop2_challenger_flexible_input"
) as run:

    mlflow.log_param("dataset", "drop2")

    mlflow.log_param(
        "model_type",
        "gradient_boosting"
    )

    mlflow.log_metric(
        "champion_holdout_mae",
        43.84
    )

    mlflow.log_metric(
        "challenger_holdout_mae",
        36.73
    )

    model_info = mlflow.pyfunc.log_model(

        name="rental_price_pipeline",

        python_model=RentalPriceMLflowModel(),

        artifacts={
            "pipeline": str(PIPELINE_PATH)
        },

        # IMPORTANT:
        # No signature and no input_example.
        # MLflow will not impose an inferred column schema.

        signature=None,

        registered_model_name=MODEL_NAME
    )

    registration_run_id = run.info.run_id

    print("\nCHALLENGER MODEL LOGGED!")
    print(model_info.model_uri)


# ============================================================
# 7. IDENTIFY THE NEW MODEL VERSION
# ============================================================

versions = client.search_model_versions(
    f"name='{MODEL_NAME}'"
)

new_versions = [
    version
    for version in versions
    if version.run_id == registration_run_id
]

if len(new_versions) != 1:
    raise RuntimeError(
        "Could not uniquely identify the newly registered version."
    )

new_version = new_versions[0]


# ============================================================
# 8. ASSIGN CHALLENGER ALIAS
# ============================================================

client.set_registered_model_alias(
    name=MODEL_NAME,
    alias="challenger",
    version=new_version.version
)


# ============================================================
# 9. VERIFY CHAMPION WAS NOT CHANGED
# ============================================================

champion_after = client.get_model_version_by_alias(
    MODEL_NAME,
    "champion"
)

assert (
    champion_before.version
    == champion_after.version
)


# ============================================================
# 10. FINAL RESULTS
# ============================================================

print("\nCHALLENGER REGISTERED SUCCESSFULLY!")

print("Model:", MODEL_NAME)

print(
    "Challenger version:",
    new_version.version
)

print("Alias: challenger")

print(
    "Champion remains version:",
    champion_after.version
)

print("\nREGISTRATION COMPLETED!")