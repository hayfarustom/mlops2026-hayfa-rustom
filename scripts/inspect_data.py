import pandas as pd

df = pd.read_csv("data/listings 1.csv")

print("DATASET SHAPE:")
print(df.shape)

print("\nCOLUMN NAMES:")
print(df.columns.tolist())

print("\nFIRST 5 ROWS:")
print(df.head())

print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nDUPLICATE ROWS:")
print(df.duplicated().sum())

print("\nDUPLICATE LISTING KEYS:")
print(df["listing_key"].duplicated().sum())

print("\nNUMERICAL COLUMN STATISTICS:")
print(df.describe().to_string())

print("\nROOM CATEGORIES:")
print(df["room"].value_counts(dropna=False).to_string())

print("\nPROPERTY CATEGORIES:")
print(df["property"].value_counts(dropna=False).to_string())