import pandas as pd

from sklearn.model_selection import GroupShuffleSplit


# 1. Load both dataset drops
drop1 = pd.read_csv("data/listings 1.csv")
drop2 = pd.read_csv("data/listings - drop 2.csv")

# 2. Identify listings new to Drop 2
drop1_keys = set(drop1["listing_key"].dropna())

new_mask = ~drop2["listing_key"].isin(drop1_keys)

new_listings = drop2.loc[new_mask].copy()
existing_listings = drop2.loc[~new_mask].copy()

# 3. Split NEW listings by listing_key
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
new_holdout = new_listings.iloc[holdout_idx]

# 4. Challenger training data:
# Existing listings + 80% of new listings
challenger_train = pd.concat(
    [existing_listings, new_train],
    ignore_index=True,
)

# 5. Check for leakage
train_keys = set(challenger_train["listing_key"])
holdout_keys = set(new_holdout["listing_key"])

overlap = train_keys.intersection(holdout_keys)

print("\nCHALLENGER TRAINING DATA")
print("Training rows:", len(challenger_train))

print("\nNEW LISTINGS HOLDOUT")
print("Holdout rows:", len(new_holdout))
print("Unique holdout listing keys:", new_holdout["listing_key"].nunique())

print("\nLEAKAGE CHECK")
print("Overlapping listing keys:", len(overlap))

assert len(overlap) == 0
assert len(challenger_train) + len(new_holdout) == len(drop2)

print("\nALL CHALLENGER SPLIT TESTS PASSED!")