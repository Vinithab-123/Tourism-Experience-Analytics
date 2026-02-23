import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/processed/tourism_master.csv")
print(df.shape)

# -----------------------------
# Distribution of Visit Modes
# -----------------------------
plt.figure()
sns.countplot(x="VisitMode", data=df)
plt.title("Distribution of Visit Modes")
plt.show()

# -----------------------------
# Ratings Distribution
# -----------------------------
plt.figure()
sns.histplot(df["Rating"], bins=10, kde=True)
plt.title("Rating Distribution")
plt.show()

# -----------------------------
# Ratings by Continent
# -----------------------------
plt.figure()
sns.boxplot(x="Continent", y="Rating", data=df)
plt.title("Ratings by Continent")
plt.xticks(rotation=45)
plt.show()

# -----------------------------
# Correlation Heatmap
# -----------------------------
plt.figure(figsize=(10,6))
sns.heatmap(df.select_dtypes("number").corr(), cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.show()

# 1. User distribution across Continents, Countries, Regions

# -----------------------------
# Continent-wise user distribution
# -----------------------------
plt.figure()
df["Continent"].value_counts().plot(kind="bar")
plt.title("User Distribution by Continent")
plt.xlabel("Continent")
plt.ylabel("Number of Visits")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# -----------------------------
# Country-wise Top 10
# -----------------------------
plt.figure()
df["Country"].value_counts().head(10).plot(kind="bar")
plt.title("Top 10 Countries by Number of Visits")
plt.xlabel("Country")
plt.ylabel("Visits")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# -----------------------------
# Region-wise distribution
# -----------------------------
plt.figure()
df["Region"].value_counts().plot(kind="bar")
plt.title("User Distribution by Region")
plt.xlabel("Region")
plt.ylabel("Visits")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 2. Attraction types & popularity (based on ratings)

# -----------------------------
# Average rating per attraction type
# -----------------------------
plt.figure()
df.groupby("AttractionType")["Rating"].mean().sort_values().plot(kind="barh")
plt.title("Average Rating by Attraction Type")
plt.xlabel("Average Rating")
plt.ylabel("Attraction Type")
plt.tight_layout()
plt.show()

# -----------------------------
# Most visited attraction types
# -----------------------------
plt.figure()
df["AttractionType"].value_counts().plot(kind="bar")
plt.title("Popularity of Attraction Types")
plt.xlabel("Attraction Type")
plt.ylabel("Number of Visits")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 3. VisitMode vs User Demographics (Pattern Discovery)

# -----------------------------
# VisitMode vs Continent (Heatmap)
# -----------------------------
pivot_vm_continent = pd.pivot_table(
    df,
    values="Rating",
    index="VisitMode",
    columns="Continent",
    aggfunc="count"
)

plt.figure()
sns.heatmap(pivot_vm_continent, annot=True, fmt=".0f", cmap="Blues")
plt.title("Visit Mode vs Continent")
plt.xlabel("Continent")
plt.ylabel("Visit Mode")
plt.tight_layout()
plt.show()

# -----------------------------
# VisitMode vs Average Rating
# -----------------------------
plt.figure()
df.groupby("VisitMode")["Rating"].mean().plot(kind="bar")
plt.title("Average Rating by Visit Mode")
plt.xlabel("Visit Mode")
plt.ylabel("Average Rating")
plt.tight_layout()
plt.show()

# 4. Rating distribution across attractions & regions

# -----------------------------
# Overall rating distribution
# -----------------------------
plt.figure()
df["Rating"].plot(kind="hist", bins=5)
plt.title("Distribution of Ratings")
plt.xlabel("Rating")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# -----------------------------
# Region-wise rating comparison
# -----------------------------
plt.figure()
sns.boxplot(x="Region", y="Rating", data=df)
plt.title("Rating Distribution by Region")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
