import pandas as pd

from rental_pricing.preprocessing import Preprocessing

# Load Drop 2
df = pd.read_csv("data/listings - drop 2.csv")

print("\nDROP 2 - ORIGINAL DATA")
print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\nCOLUMN NAMES:")
print(df.columns.tolist())

print("\nMISSING VALUES:")
print(df.isna().sum())

# Apply preprocessing
preprocessor = Preprocessing()
clean_df = preprocessor.run(df)

print("\nDROP 2 - AFTER PREPROCESSING")
print("Original rows:", len(df))
print("Cleaned rows:", len(clean_df))

print("\nINVALID VALUES AFTER CLEANING:")
print("Guests <= 0:", (clean_df["guests"] <= 0).sum())
print("Bedrooms < 0:", (clean_df["bedrooms"] < 0).sum())
print("Beds < 0:", (clean_df["beds"] < 0).sum())

print("\nDUPLICATED LISTING KEYS:")
print(clean_df["listing_key"].duplicated().sum())