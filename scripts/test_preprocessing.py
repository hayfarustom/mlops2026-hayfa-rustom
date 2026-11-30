import pandas as pd

from rental_pricing.preprocessing import Preprocessing

# Load the original dataset
df = pd.read_csv("data/listings 1.csv")

# Create the preprocessing object
preprocessor = Preprocessing()

# Clean the dataset
clean_df = preprocessor.run(df)

# Compare results
print("BEFORE PREPROCESSING:")
print(df["room"].value_counts().to_string())

print("\nAFTER PREPROCESSING:")
print(clean_df["room"].value_counts().to_string())

print("\nORIGINAL ROWS:", len(df))
print("CLEANED ROWS:", len(clean_df))
print("\nINVALID VALUES BEFORE CLEANING:")

print("Guests <= 0:", (df["guests"] <= 0).sum())
print("Bedrooms < 0:", (df["bedrooms"] < 0).sum())
print("Beds < 0:", (df["beds"] < 0).sum())

print("\nINVALID VALUES AFTER CLEANING:")

print("Guests <= 0:", (clean_df["guests"] <= 0).sum())
print("Bedrooms < 0:", (clean_df["bedrooms"] < 0).sum())
print("Beds < 0:", (clean_df["beds"] < 0).sum())

print("\nMISSING VALUES AFTER CLEANING:")

print(clean_df[["guests", "bedrooms", "beds"]].isna().sum())