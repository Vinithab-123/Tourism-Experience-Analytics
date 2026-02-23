import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ==================== LOAD DATA ====================

df = pd.read_csv("data/processed/tourism_master.csv")
print("Dataset loaded:", df.shape)

# ==================== BASIC CLEANING ====================

# Drop text-heavy columns not needed for modeling
df = df.drop(
    columns=["Attraction", "AttractionAddress"],
    errors="ignore"
)

# Ensure valid rating range
df = df[(df["Rating"] >= 1) & (df["Rating"] <= 5)]

# ==================== CATEGORICAL ENCODING ====================

label_cols = [
    "VisitMode",
    "Continent",
    "Country",
    "Region",
    "CityName",
    "AttractionType"
]

label_encoders = {}

for col in label_cols:
    if col in df.columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

print("✅ Categorical encoding completed")

# ==================== USER-LEVEL FEATURE ENGINEERING ====================

# Average rating per user
user_avg_rating = (
    df.groupby("UserId")["Rating"]
    .mean()
    .reset_index(name="User_Avg_Rating")
)

# Total visits per user
user_total_visits = (
    df.groupby("UserId")["TransactionId"]
    .count()
    .reset_index(name="User_Total_Visits")
)

# Merge user-level features
df = df.merge(user_avg_rating, on="UserId", how="left")
df = df.merge(user_total_visits, on="UserId", how="left")

# Fill missing values safely
df["User_Avg_Rating"] = df["User_Avg_Rating"].fillna(
    df["User_Avg_Rating"].mean()
)
df["User_Total_Visits"] = df["User_Total_Visits"].fillna(1)

print("✅ User-level features added")

# ==================== NORMALIZATION ====================

scaler = StandardScaler()

num_cols = [
    "User_Avg_Rating",
    "User_Total_Visits"
]

df[num_cols] = scaler.fit_transform(df[num_cols])

print("✅ Numerical features normalized:", num_cols)

# ==================== FINAL CHECK ====================

print("Final dataset shape:", df.shape)
print(df.head())

# ==================== SAVE MODEL-READY DATA ====================

output_path = "data/processed/tourism_model_ready.csv"
df.to_csv(output_path, index=False)

print("✅ Model-ready dataset saved at:", output_path)
