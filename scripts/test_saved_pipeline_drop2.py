import joblib
import numpy as np
import pandas as pd


# 1. Load the saved pipeline
pipeline = joblib.load("release/test_pipeline.joblib")

# 2. Load Drop 2
df = pd.read_csv("data/listings - drop 2.csv")

print("\nDROP 2 DATASET")
print("Original rows:", len(df))

# 3. Remove target from model inputs
X = df.drop(columns=["nightly_price"], errors="ignore")

# 4. Predict directly from raw Drop 2 data
predictions = pipeline.predict(X)

print("\nPREDICTION RESULTS")
print("Predictions generated:", len(predictions))
print("Missing predictions:", np.isnan(predictions).sum())
print("Infinite predictions:", np.isinf(predictions).sum())

# 5. Check duplicate listing keys
duplicate_keys = df["listing_key"].duplicated().sum()

print("\nDUPLICATE CHECK")
print("Duplicate listing keys:", duplicate_keys)

# 6. Verify every input row received a prediction
assert len(predictions) == len(df)
assert np.isfinite(predictions).all()

print("\nSAMPLE PREDICTIONS")

for i, prediction in enumerate(predictions[:5], start=1):
    print(f"Listing {i}: {prediction:.2f} credits")

print("\nALL DROP 2 PREDICTION TESTS PASSED!")