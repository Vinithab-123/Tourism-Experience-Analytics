import pandas as pd
import os

# ==================== LOAD DATA ====================

transaction = pd.read_excel("data/raw/Transaction.xlsx")
user = pd.read_excel("data/raw/User.xlsx")
item = pd.read_excel("data/raw/Item.xlsx")
city = pd.read_excel("data/raw/City.xlsx")
country = pd.read_excel("data/raw/Country.xlsx")
region = pd.read_excel("data/raw/Region.xlsx")
continent = pd.read_excel("data/raw/Continent.xlsx")
atype = pd.read_excel("data/raw/Type.xlsx")

print("Transaction:", transaction.shape)
print("User:", user.shape)
print("Item:", item.shape)

# ==================== TRANSACTION CLEANING ====================

transaction = transaction.drop_duplicates()

transaction = transaction.replace([0, "-"], pd.NA)

transaction = transaction.dropna(
    subset=["UserId", "AttractionId", "Rating"]
)

# ---- Rating validation ----
transaction = transaction[
    (transaction["Rating"] >= 1) & (transaction["Rating"] <= 5)
]

# ---- VisitMode consistency ----
transaction["VisitMode"] = pd.to_numeric(
    transaction["VisitMode"], errors="coerce"
)

transaction["VisitMode"] = transaction["VisitMode"].fillna(
    transaction["VisitMode"].mode()[0]
)

print("Cleaned Transaction:", transaction.shape)

# ==================== MERGING ====================

# 1. Transaction + User
df = transaction.merge(user, on="UserId", how="left")

# 2. + Item
df = df.merge(item, on="AttractionId", how="left")

# 3. + Attraction Type
df = df.merge(atype, on="AttractionTypeId", how="left")

# 4. + City
df = df.merge(
    city,
    left_on="AttractionCityId",
    right_on="CityId",
    how="left"
)

# ==================== CITY NAME NORMALIZATION ====================

if "CityName" in df.columns:
    df["CityName"] = (
        df["CityName"]
        .astype(str)
        .str.strip()
        .str.lower()
        .str.title()
    )

# ==================== GEO MERGES ====================

# ---- Country ----
country_key = next(
    (c for c in ["CountryId_y", "CountryId"] if c in df.columns),
    None
)

df = df.merge(
    country,
    left_on=country_key,
    right_on="CountryId",
    how="left"
)

# ---- Region ----
region_key = next(
    (c for c in ["RegionId_y", "RegionId"] if c in df.columns),
    None
)

df = df.merge(
    region,
    left_on=region_key,
    right_on="RegionId",
    how="left"
)

# ---- Continent ----
continent_key = next(
    (c for c in ["ContinentId_y", "ContinentId"] if c in df.columns),
    None
)

df = df.merge(
    continent,
    left_on=continent_key,
    right_on="ContinentId",
    how="left"
)

# ==================== DROP DUPLICATE KEYS ====================

df = df.drop(
    columns=[
        "CountryId_x", "CountryId_y",
        "RegionId_x", "RegionId_y",
        "ContinentId_x", "ContinentId_y",
        "CityId_x", "CityId_y"
    ],
    errors="ignore"
)

# ==================== FINAL DATA CLEANING ====================

# ---- Remove missing ratings (safety) ----
df = df.dropna(subset=["Rating"])

# ---- Enforce rating bounds again ----
df = df[(df["Rating"] >= 1) & (df["Rating"] <= 5)]

# ---- Standardize categorical text ----
df["Country"] = df["Country"].astype(str).str.strip().str.title()
df["Region"] = df["Region"].astype(str).str.strip().str.title()

# ---- AttractionType consistency ----
df["AttractionTypeId"] = pd.to_numeric(
    df["AttractionTypeId"], errors="coerce"
)

df["AttractionTypeId"] = df["AttractionTypeId"].fillna(
    df["AttractionTypeId"].mode()[0]
)

# ==================== DATE STANDARDIZATION ====================

df["VisitDate"] = pd.to_datetime(
    df["VisitYear"].astype(int).astype(str) + "-" +
    df["VisitMonth"].astype(int).astype(str) + "-01",
    format="%Y-%m-%d",
    errors="coerce"
)

df = df.dropna(subset=["VisitDate"])

# ---- VisitYear & Month sanity ----
df = df[(df["VisitYear"] >= 2000) & (df["VisitYear"] <= 2025)]
df = df[(df["VisitMonth"] >= 1) & (df["VisitMonth"] <= 12)]

print("Final Dataset Shape:", df.shape)
print(df.head())

# ==================== SAVE ====================

output_path = "data/processed/tourism_master.csv"

os.makedirs("data/processed", exist_ok=True)

if os.path.exists(output_path):
    os.remove(output_path)

df.to_csv(output_path, index=False)

print("✅ Cleaned master dataset saved successfully")

