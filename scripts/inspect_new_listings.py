import pandas as pd


# Load both dataset drops
drop1 = pd.read_csv("data/listings 1.csv")
drop2 = pd.read_csv("data/listings - drop 2.csv")

# Identify listing keys already present in Drop 1
drop1_keys = set(drop1["listing_key"].dropna())

# Identify new listings in Drop 2
new_listings = drop2[
    ~drop2["listing_key"].isin(drop1_keys)
].copy()

# Identify previously seen listings
existing_listings = drop2[
    drop2["listing_key"].isin(drop1_keys)
].copy()

print("\nDROP 1")
print("Total rows:", len(drop1))
print("Unique listing keys:", drop1["listing_key"].nunique())

print("\nDROP 2")
print("Total rows:", len(drop2))
print("Unique listing keys:", drop2["listing_key"].nunique())

print("\nNEW LISTINGS IN DROP 2")
print("New listing rows:", len(new_listings))
print("Unique new listing keys:", new_listings["listing_key"].nunique())

print("\nEXISTING LISTINGS IN DROP 2")
print("Existing listing rows:", len(existing_listings))

print("\nVALIDATION")
assert len(new_listings) + len(existing_listings) == len(drop2)

print("ALL CHECKS PASSED!")