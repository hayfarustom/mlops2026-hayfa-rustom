import joblib
import mlflow
import mlflow.pyfunc
import pandas as pd

from mlflow.models.signature import ModelSignature
from mlflow.types import Schema, ColSpec
from mlflow.types.schema import DataType


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "rental-nightly-price"
PIPELINE_PATH = "release/test_pipeline.joblib"

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("rental-pricing-drop1")

client = mlflow.MlflowClient()


# ============================================================
# MLFLOW MODEL WRAPPER
# ============================================================

class RentalPriceMLflowModel(mlflow.pyfunc.PythonModel):

    def load_context(self, context):
        self.pipeline = joblib.load(
            context.artifacts["pipeline"]
        )

    def predict(self, context, model_input, params=None):
        return self.pipeline.predict(model_input)


# ============================================================
# LOAD CHAMPION PIPELINE
# ============================================================

# Only load joblib files you created or trust.
pipeline = joblib.load(PIPELINE_PATH)

df = pd.read_csv("data/listings 1.csv")

X = df.drop(columns=["nightly_price"])

print("Input rows:", len(X))


# ============================================================
# DEFINE FLEXIBLE INPUT SCHEMA
# ============================================================

numeric_columns = [
    "guests",
    "bedrooms",
    "beds",
    "rating",
    "reviews_total",
    "reviews_last_year",
    "min_nights",
    "max_nights",
    "avail_30",
    "avail_365",
    "host_listings",
    "rating_location",
    "rating_value",
    "rating_clean",
]

categorical_columns = [
    "room",
    "property",
]

input_schema = Schema(
    [
        ColSpec(
            DataType.double,
            name=column,
            required=False,
        )
        for column in numeric_columns
    ]
    +
    [
        ColSpec(
            DataType.string,
            name=column,
            required=False,
        )
        for column in categorical_columns
    ]
)

X_example = X[numeric_columns + categorical_columns].copy()

for column in numeric_columns:
    X_example[column] = pd.to_numeric(
        X_example[column],
        errors="coerce",
    ).astype("float64")

predictions = pipeline.predict(X_example)

assert len(predictions) == len(X_example)

signature = ModelSignature(
    inputs=input_schema,
    outputs=Schema([
        ColSpec(DataType.double)
    ]),
)


# ============================================================
# REGISTER CORRECTED CHAMPION
# ============================================================

with mlflow.start_run(
    run_name="drop1_champion_corrected"
):

    mlflow.log_param("dataset", "drop1")
    mlflow.log_param("model_type", "gradient_boosting")

    model_info = mlflow.pyfunc.log_model(
        name="rental_price_pipeline",
        python_model=RentalPriceMLflowModel(),
        artifacts={
            "pipeline": PIPELINE_PATH
        },
        signature=signature,
        input_example=X_example.head(5),
        registered_model_name=MODEL_NAME,
    )

    print("\nCHAMPION MODEL LOGGED:")
    print(model_info.model_uri)


# ============================================================
# FIND THE NEW MODEL VERSION
# ============================================================

versions = client.search_model_versions(
    f"name='{MODEL_NAME}'"
)

latest_version = max(
    versions,
    key=lambda version: int(version.version),
)


# ============================================================
# UPDATE CHAMPION ALIAS
# ============================================================

client.set_registered_model_alias(
    name=MODEL_NAME,
    alias="champion",
    version=latest_version.version,
)


# ============================================================
# VERIFY BOTH ALIASES
# ============================================================

champion = client.get_model_version_by_alias(
    MODEL_NAME,
    "champion",
)

challenger = client.get_model_version_by_alias(
    MODEL_NAME,
    "challenger",
)

print("\nCORRECTED CHAMPION REGISTERED!")

print("Model:", MODEL_NAME)
print("Champion version:", champion.version)
print("Challenger version:", challenger.version)

print("\nCHAMPION SCHEMA CORRECTION COMPLETED!")