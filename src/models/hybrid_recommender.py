import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import LabelEncoder

# ==================== LOAD DATA ====================

df = pd.read_csv("data/processed/tourism_master.csv")
print("Data loaded:", df.shape)

# ==================== COLLABORATIVE FILTERING ====================

# User-Item Matrix
user_item = df.pivot_table(
    index="UserId",
    columns="Attraction",
    values="Rating"
)

# Fill missing with 0
user_item_filled = user_item.fillna(0)

# User similarity
user_similarity = cosine_similarity(user_item_filled)
user_similarity_df = pd.DataFrame(
    user_similarity,
    index=user_item.index,
    columns=user_item.index
)

def collaborative_recommend(user_id):
    if user_id not in user_item.index:
        return pd.Series(dtype=float)

    similar_users = user_similarity_df[user_id].sort_values(ascending=False)[1:6]
    similar_users_ratings = user_item.loc[similar_users.index]

    weighted_ratings = similar_users_ratings.T.dot(similar_users)
    normalization = similar_users.sum()

    scores = weighted_ratings / normalization
    return scores.sort_values(ascending=False)

# ==================== CONTENT-BASED FILTERING ====================

content_cols = ["Attraction", "AttractionType", "Continent", "Country", "Region"]
df_content = df[content_cols].drop_duplicates().reset_index(drop=True)

for col in content_cols[1:]:
    le = LabelEncoder()
    df_content[col] = le.fit_transform(df_content[col].astype(str))

content_features = df_content.drop("Attraction", axis=1)
content_similarity = cosine_similarity(content_features)

content_sim_df = pd.DataFrame(
    content_similarity,
    index=df_content["Attraction"],
    columns=df_content["Attraction"]
)

def content_recommend(attraction_name):
    if attraction_name not in content_sim_df.index:
        return pd.Series(dtype=float)

    return content_sim_df[attraction_name].sort_values(ascending=False)

# ==================== HYBRID RECOMMENDER ====================

def hybrid_recommend(user_id, top_n=5, alpha=0.6):
    collab_scores = collaborative_recommend(user_id)

    user_history = df[df["UserId"] == user_id]["Attraction"]
    if user_history.empty:
        return collab_scores.head(top_n)

    content_scores = pd.Series(dtype=float)
    for attraction in user_history.unique():
        content_scores = content_scores.add(
            content_recommend(attraction), fill_value=0
        )

    # Normalize scores
    collab_scores = collab_scores / collab_scores.max()
    content_scores = content_scores / content_scores.max()

    hybrid_scores = (
        alpha * collab_scores.add(0, fill_value=0)
        + (1 - alpha) * content_scores.add(0, fill_value=0)
    )

    return hybrid_scores.sort_values(ascending=False).head(top_n)

# ==================== EXAMPLE ====================

user_id = df["UserId"].iloc[0]
print(f"\nHybrid Recommendations for User {user_id}:")
print(hybrid_recommend(user_id))
