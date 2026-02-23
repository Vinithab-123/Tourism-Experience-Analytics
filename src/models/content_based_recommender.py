import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

# ===============================
# LOAD DATA
# ===============================
df = pd.read_csv("data/processed/tourism_model_ready.csv")
print("Dataset loaded:", df.shape)

# ===============================
# AGGREGATE ATTRACTION FEATURES
# ===============================
attraction_features = (
    df.groupby("AttractionId")
    .agg({
        "AttractionTypeId": "first",
        "CountryId": "first",
        "RegionId": "first",
        "Rating": "mean"
    })
    .reset_index()
)

# ===============================
# FEATURE SCALING
# ===============================
scaler = StandardScaler()
scaled_features = scaler.fit_transform(
    attraction_features.drop("AttractionId", axis=1)
)

# ===============================
# COSINE SIMILARITY
# ===============================
similarity_matrix = cosine_similarity(scaled_features)

# ===============================
# RECOMMENDATION FUNCTION
# ===============================
def recommend_similar_attractions(attraction_id, top_n=5):
    if attraction_id not in attraction_features["AttractionId"].values:
        return "Attraction not found"

    idx = attraction_features.index[
        attraction_features["AttractionId"] == attraction_id
    ][0]

    similarity_scores = list(enumerate(similarity_matrix[idx]))
    similarity_scores = sorted(
        similarity_scores, key=lambda x: x[1], reverse=True
    )

    top_indices = [i[0] for i in similarity_scores[1:top_n+1]]

    return attraction_features.loc[top_indices, ["AttractionId", "Rating"]]

# ===============================
# SAMPLE OUTPUT
# ===============================
print("\nContent-Based Recommendations:")
print(recommend_similar_attractions(attraction_id=640))
