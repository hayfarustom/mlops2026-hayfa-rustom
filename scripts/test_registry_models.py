import mlflow
import pandas as pd
import numpy as np


# ============================================================
# 1. MLFLOW CONFIGURATION
# ============================================================

mlflow.set_tracking_uri("sqlite:///mlflow.db")

MODEL_NAME = "rental-nightly-price"


# ============================================================
# 2. LOAD RAW DROP 2 DATA
# ============================================================

df = pd.read_csv("data/listings - drop 2.csv")

# Remove the target column because the model must predict it.
X = df.drop(columns=["nightly_price"], errors="ignore")

print("RAW INPUT ROWS:", len(X))


# ============================================================
# 3. PREPARE INPUT FOR MLFLOW
# ============================================================

# MLflow expects numeric columns to have consistent types.
# Convert them to float64 before calling the registered model.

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

X_ready = X.copy()

for column in numeric_columns:

    if column not in X_ready.columns:
        X_ready[column] = np.nan

    X_ready[column] = pd.to_numeric(
        X_ready[column],
        errors="coerce",
    ).astype("float64")


# Ensure categorical columns exist.
for column in categorical_columns:

    if column not in X_ready.columns:
        X_ready[column] = None

    X_ready[column] = X_ready[column].astype("string")


# ============================================================
# 4. TEST CHAMPION AND CHALLENGER
# ============================================================

client = mlflow.MlflowClient()

for alias in ["champion", "challenger"]:

    print("\n===================================")
    print("TESTING:", alias.upper())
    print("===================================")

    # Find the registered model version.
    version_info = client.get_model_version_by_alias(
        MODEL_NAME,
        alias,
    )

    print("Model version:", version_info.version)

    # Load the registered model.
    model_uri = f"models:/{MODEL_NAME}@{alias}"

    model = mlflow.pyfunc.load_model(model_uri)

    # Make predictions using MLflow-compatible input.
    predictions = np.asarray(model.predict(X_ready))

    print("Predictions:", len(predictions))

    print(
        "Missing predictions:",
        np.isnan(predictions).sum(),
    )

    print(
        "First 5 predictions:",
        predictions[:5],
    )

    # ========================================================
    # 5. VALIDATE PREDICTIONS
    # ========================================================

    assert len(predictions) == len(X), (
        "Prediction count does not match input rows!"
    )

    assert np.isfinite(predictions).all(), (
        "Predictions contain NaN or infinite values!"
    )

    print(f"\n{alias.upper()} TEST PASSED!")


# ============================================================
# 6. FINAL RESULT
# ============================================================

print("\n===================================")
print("BOTH REGISTERED MODELS WORK!")
print("===================================")

print("Total input rows:", len(X))
print("All predictions are valid.")
print("Champion and challenger successfully tested.")