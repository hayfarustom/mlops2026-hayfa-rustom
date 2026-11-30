import pandas as pd

from rental_pricing.preprocessing import Preprocessing
from rental_pricing.features import FeatureEngineering

# 1. Load the dataset
df = pd.read_csv("data/listings 1.csv")

# 2. Clean the dataset
preprocessor = Preprocessing()
clean_df = preprocessor.run(df)

# 3. Initialize feature engineering
features = FeatureEngineering()

# 4. Fit on training data
features.fit(clean_df)

# 5. Transform the dataset
transformed_df = features.transform(clean_df)

# 6. Display results
print("\nORIGINAL ROWS:", len(df))
print("TRANSFORMED ROWS:", len(transformed_df))

print("\nNUMBER OF FEATURES:", len(transformed_df.columns))

print("\nFIRST 10 FEATURE NAMES:")
print(transformed_df.columns[:10].tolist())

print("\nCATEGORICAL FEATURE NAMES:")
print(
    [
        col for col in transformed_df.columns
        if col.startswith(("room_", "property_"))
    ]
)

print("\nTOTAL MISSING VALUES:")
print(transformed_df.isna().sum().sum())

print("\nFIRST 5 ROWS:")
print(transformed_df.head())


# Test unseen categories
new_listing = clean_df.head(1).copy()

new_listing["room"] = "unknown room type"
new_listing["property"] = "unknown property type"

new_features = features.transform(new_listing)

print("\nUNSEEN CATEGORY TEST:")
print("Rows:", len(new_features))
print("Features:", len(new_features.columns))
print("Missing values:", new_features.isna().sum().sum())

print("\nTEST PASSED!")