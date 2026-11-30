import mlflow
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit

from rental_pricing.promotion import Promotion


# ============================================================
# 1. CONFIGURATION
# ============================================================

MODEL_NAME = "rental-nightly-price"

mlflow.set_tracking_uri("sqlite:///mlflow.db")


# ============================================================
# 2. LOAD DROP 1 AND DROP 2
# ============================================================

drop1 = pd.read_csv("data/listings 1.csv")
drop2 = pd.read_csv("data/listings - drop 2.csv")

print("Drop 1 rows:", len(drop1))
print("Drop 2 rows:", len(drop2))


# ============================================================
# 3. RECREATE DROP 2 HOLDOUT
# ============================================================

# Identify listings that did not exist in Drop 1.
new_listings = drop2[
    ~drop2["listing_key"].isin(drop1["listing_key"])
].copy()

# Recreate the same holdout split used during training.
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42,
)

_, holdout_indices = next(
    splitter.split(
        new_listings,
        groups=new_listings["listing_key"],
    )
)

holdout = new_listings.iloc[holdout_indices].copy()

print("Holdout rows:", len(holdout))

assert len(holdout) == 301, (
    "Holdout does not match the original evaluation!"
)


# ============================================================
# 4. PREPARE EVALUATION DATA
# ============================================================

X_holdout = holdout.drop(columns=["nightly_price"])
y_holdout = holdout["nightly_price"]

# The current champion has a double-based MLflow signature.
# Convert numeric columns before prediction.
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

for column in numeric_columns:
    X_holdout[column] = pd.to_numeric(
        X_holdout[column],
        errors="coerce",
    ).astype("float64")


# ============================================================
# 5. LOAD REGISTERED MODELS
# ============================================================

champion = mlflow.pyfunc.load_model(
    f"models:/{MODEL_NAME}@champion"
)

challenger = mlflow.pyfunc.load_model(
    f"models:/{MODEL_NAME}@challenger"
)


# ============================================================
# 6. CALCULATE HOLDOUT MAE
# ============================================================

champion_predictions = np.asarray(
    champion.predict(X_holdout)
)

challenger_predictions = np.asarray(
    challenger.predict(X_holdout)
)

champion_mae = mean_absolute_error(
    y_holdout,
    champion_predictions,
)

challenger_mae = mean_absolute_error(
    y_holdout,
    challenger_predictions,
)

print("\nHOLDOUT EVALUATION")
print("--------------------------")
print(f"Champion MAE: {champion_mae:.2f}")
print(f"Challenger MAE: {challenger_mae:.2f}")


# ============================================================
# 7. PROMOTION DECISION
# ============================================================

promotion = Promotion(model_name=MODEL_NAME)

promotion.run(
    champion_mae=champion_mae,
    challenger_mae=challenger_mae,
)


# ============================================================
# 8. VERIFY FINAL ALIAS
# ============================================================

client = mlflow.MlflowClient()

final_champion = client.get_model_version_by_alias(
    MODEL_NAME,
    "champion",
)

print("\nFINAL CHAMPION VERSION:", final_champion.version)