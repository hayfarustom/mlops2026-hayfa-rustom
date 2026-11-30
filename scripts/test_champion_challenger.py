from pathlib import Path
import joblib
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit

from rental_pricing.prediction_pipeline import RentalPricePipeline


# 1. Load both drops
drop1 = pd.read_csv("data/listings 1.csv")
drop2 = pd.read_csv("data/listings - drop 2.csv")

# 2. Identify new Drop 2 listings
drop1_keys = set(drop1["listing_key"].dropna())

new_mask = ~drop2["listing_key"].isin(drop1_keys)

new_listings = drop2.loc[new_mask].copy()
existing_listings = drop2.loc[~new_mask].copy()

# 3. Create the SAME holdout as Step 17.32
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42,
)

train_idx, holdout_idx = next(
    splitter.split(
        new_listings,
        groups=new_listings["listing_key"],
    )
)

new_train = new_listings.iloc[train_idx]
holdout = new_listings.iloc[holdout_idx]

# 4. Prepare challenger training data
challenger_train = pd.concat(
    [existing_listings, new_train],
    ignore_index=True,
)

# Verify no listing-key overlap
assert set(challenger_train["listing_key"]).isdisjoint(
    set(holdout["listing_key"])
)

# 5. Prepare inputs and targets
X_challenger = challenger_train.drop(columns=["nightly_price"])
y_challenger = challenger_train["nightly_price"]

X_holdout = holdout.drop(columns=["nightly_price"])
y_holdout = holdout["nightly_price"]

# 6. Load existing champion
# Only load joblib files you created yourself or fully trust.
champion = joblib.load("release/test_pipeline.joblib")

# 7. Train challenger
challenger = RentalPricePipeline(
    model=HistGradientBoostingRegressor(
        max_iter=100,
        random_state=42,
    )
)

challenger.fit(X_challenger, y_challenger)

# 8. Evaluate both on the SAME holdout
champion_predictions = champion.predict(X_holdout)
challenger_predictions = challenger.predict(X_holdout)

champion_mae = mean_absolute_error(
    y_holdout,
    champion_predictions,
)

challenger_mae = mean_absolute_error(
    y_holdout,
    challenger_predictions,
)

print("\nCHAMPION VS CHALLENGER")
print("Holdout rows:", len(holdout))
print(f"Champion MAE: {champion_mae:.2f} credits")
print(f"Challenger MAE: {challenger_mae:.2f} credits")

# 9. Apply promotion rule
if challenger_mae < champion_mae:
    print("\nRESULT: Challenger qualifies for promotion!")
else:
    print("\nRESULT: Champion remains the best model.")

print("\nCOMPARISON TEST COMPLETED!")


# Save the complete challenger pipeline
output_path = Path("release/challenger_pipeline.joblib")
output_path.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(challenger, output_path)

print("\nCHALLENGER PIPELINE SAVED!")
print("File:", output_path)
