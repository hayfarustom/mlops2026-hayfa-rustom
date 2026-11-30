import pandas as pd

from rental_pricing.preprocessing import Preprocessing
from rental_pricing.features import FeatureEngineering


# Load both datasets
drop1 = pd.read_csv("data/listings 1.csv")
drop2 = pd.read_csv("data/listings - drop 2.csv")

# Clean both datasets
preprocessor = Preprocessing()

drop1_clean = preprocessor.run(drop1)
drop2_clean = preprocessor.run(drop2)

# Learn feature transformations from Drop 1
features = FeatureEngineering()
features.fit(drop1_clean)

# Apply the SAME transformations to both drops
drop1_features = features.transform(drop1_clean)
drop2_features = features.transform(drop2_clean)

print("\nDROP 1:")
print("Rows:", len(drop1_features))
print("Features:", len(drop1_features.columns))
print("Missing values:", drop1_features.isna().sum().sum())

print("\nDROP 2:")
print("Rows:", len(drop2_features))
print("Features:", len(drop2_features.columns))
print("Missing values:", drop2_features.isna().sum().sum())

print("\nFEATURE COLUMNS MATCH:")
print(drop1_features.columns.equals(drop2_features.columns))

assert len(drop1_features) == len(drop1)
assert len(drop2_features) == len(drop2)
assert drop1_features.columns.equals(drop2_features.columns)
assert drop2_features.isna().sum().sum() == 0

print("\nALL TESTS PASSED!")