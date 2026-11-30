import pandas as pd

from sklearn.model_selection import GroupShuffleSplit


# Load Drop 1
df = pd.read_csv("data/listings 1.csv")

# Separate the target
y = df["nightly_price"]
X = df.drop(columns=["nightly_price"])

# Split listings into training and validation groups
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

print("\nTRAINING AND VALIDATION SPLIT")
print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))

print("\nTARGET COLUMN CHECK")
print("nightly_price in X_train:", "nightly_price" in X_train.columns)
print("nightly_price in X_val:", "nightly_price" in X_val.columns)

print("\nDATA LEAKAGE CHECK")

train_keys = set(X_train["listing_key"])
val_keys = set(X_val["listing_key"])

overlap = train_keys.intersection(val_keys)

print("Overlapping listing keys:", len(overlap))

assert len(overlap) == 0
assert len(X_train) + len(X_val) == len(df)
assert "nightly_price" not in X_train.columns
assert "nightly_price" not in X_val.columns

print("\nALL SPLIT TESTS PASSED!")