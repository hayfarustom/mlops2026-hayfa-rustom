from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit

from rental_pricing.prediction_pipeline import RentalPricePipeline


# 1. Load Drop 1
df = pd.read_csv("data/listings 1.csv")

X = df.drop(columns=["nightly_price"])
y = df["nightly_price"]

# 2. Split by listing_key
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

# 3. Create and train the complete pipeline
pipeline = RentalPricePipeline(
    model=HistGradientBoostingRegressor(
        max_iter=100,
        random_state=42,
    )
)

pipeline.fit(X_train, y_train)

# 4. Predict BEFORE saving
predictions_before = pipeline.predict(X_val)

# 5. Save the complete pipeline
output_path = Path("release/test_pipeline.joblib")
output_path.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(pipeline, output_path)

print("\nPIPELINE SAVED")
print("File:", output_path)

# 6. Reload the pipeline
# Only load joblib files you created yourself or fully trust.
loaded_pipeline = joblib.load(output_path)

# 7. Predict AFTER loading
predictions_after = loaded_pipeline.predict(X_val)

# 8. Verify identical predictions
assert np.allclose(
    predictions_before,
    predictions_after,
    rtol=0,
    atol=1e-10,
)

assert len(predictions_after) == len(X_val)

print("\nPIPELINE RELOADED SUCCESSFULLY")
print("Predictions before saving:", len(predictions_before))
print("Predictions after loading:", len(predictions_after))
print("Predictions match:", True)

print("\nALL SAVE/LOAD TESTS PASSED!")