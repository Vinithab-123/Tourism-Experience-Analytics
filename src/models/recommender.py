import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Load data
# -----------------------------
df = pd.read_csv("data/processed/tourism_master.csv")
print("Data loaded:", df.shape)

# -----------------------------
# User-Item Matrix
# -----------------------------
user_item = df.pivot_table(
    index="UserId",
    columns="Attraction",
    values="Rating",
    fill_value=0
)

print("User-Item matrix shape:", user_item.shape)

# -----------------------------
# Similarity Matrix
# -----------------------------
user_similarity = cosine_similarity(user_item)
user_similarity_df = pd.DataFrame(
    user_similarity,
    index=user_item.index,
    columns=user_item.index
)

# -----------------------------
# Recommendation Function
# -----------------------------
def recommend_attractions(user_id, top_n=5):
    if user_id not in user_item.index:
        return "User not found"

    # Similar users (exclude self & zero similarity)
    similar_users = (
        user_similarity_df[user_id]
        .drop(user_id)
        .sort_values(ascending=False)
    )
    similar_users = similar_users[similar_users > 0]

    # If no similar users → fallback
    if similar_users.empty:
        return (
            df.groupby("Attraction")["Rating"]
            .mean()
            .sort_values(ascending=False)
            .head(top_n)
        )

    # Use top-k similar users
    top_similar = similar_users.head(5)

    # Weighted sum of ratings
    weighted_ratings = user_item.loc[top_similar.index].T.dot(top_similar)

    # Remove already visited attractions
    visited = user_item.loc[user_id]
    weighted_ratings = weighted_ratings[visited == 0]

    # If still zero → fallback
    if weighted_ratings.max() == 0:
        return (
            df.groupby("Attraction")["Rating"]
            .mean()
            .sort_values(ascending=False)
            .head(top_n)
        )

    return weighted_ratings.sort_values(ascending=False).head(top_n)

# -----------------------------
# Example Output
# -----------------------------
sample_user = user_item.index[0]
print("\nRecommendations for User:", sample_user)
print(recommend_attractions(sample_user))
