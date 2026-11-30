import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit

from rental_pricing.prediction_pipeline import RentalPricePipeline


# 1. Load Drop 1
df = pd.read_csv("data/listings 1.csv")

# 2. Separate inputs and target
X = df.drop(columns=["nightly_price"])
y = df["nightly_price"]

# 3. Split by listing_key
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42,
)

train_idx, val_idx = next(
    splitter.split(X, y, groups=df["listing_key"])
)

X_train = X.iloc[train_idx]
X_val = X.iloc[val_idx]

y_train = y.iloc[train_idx]
y_val = y.iloc[val_idx]

# 4. Create the complete pipeline
pipeline = RentalPricePipeline(
    model=HistGradientBoostingRegressor(
        max_iter=100,
        random_state=42,
    )
)

# 5. Train using raw listings
pipeline.fit(X_train, y_train)

# 6. Predict using raw validation listings
predictions = pipeline.predict(X_val)

# 7. Evaluate
mae = mean_absolute_error(y_val, predictions)

print("\nCOMPLETE PREDICTION PIPELINE TEST")
print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Predictions generated:", len(predictions))
print(f"Validation MAE: {mae:.2f} credits")

# 8. Verify every validation row received a prediction
assert len(predictions) == len(X_val)

# 9. Test a small batch of raw listings
sample = X_val.head(5)
sample_predictions = pipeline.predict(sample)

print("\nSAMPLE PREDICTIONS")

for i, prediction in enumerate(sample_predictions, start=1):
    print(f"Listing {i}: {prediction:.2f} credits")

assert len(sample_predictions) == 5

print("\nALL PREDICTION PIPELINE TESTS PASSED!")