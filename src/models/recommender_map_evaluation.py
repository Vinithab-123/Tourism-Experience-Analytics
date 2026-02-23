import pandas as pd
import numpy as np

# -----------------------------
# Load data
# -----------------------------
df = pd.read_csv("data/processed/tourism_model_ready.csv")
print("Dataset loaded:", df.shape)

# -----------------------------
# Create User-Item Matrix
# -----------------------------
user_item = df.pivot_table(
    index="UserId",
    columns="AttractionId",
    values="Rating"
)

print("User-Item Matrix Shape:", user_item.shape)

# -----------------------------
# Average Precision Function
# -----------------------------
def average_precision(recommended, relevant):
    if len(relevant) == 0:
        return 0.0

    score = 0.0
    hits = 0

    for i, item in enumerate(recommended, start=1):
        if item in relevant:
            hits += 1
            score += hits / i

    return score / len(relevant)

# -----------------------------
# MAP Calculation
# -----------------------------
def mean_average_precision(user_item, top_n=5, sample_users=100):
    ap_scores = []

    users = user_item.index[:sample_users]

    for user in users:
        user_ratings = user_item.loc[user].dropna()

        # Relevant items (liked by user)
        relevant_items = user_ratings[user_ratings >= 4].index.tolist()

        if len(relevant_items) == 0:
            continue

        # Top-N recommended items
        recommended_items = (
            user_ratings
            .sort_values(ascending=False)
            .index[:top_n]
            .tolist()
        )

        ap = average_precision(recommended_items, relevant_items)
        ap_scores.append(ap)

    return np.mean(ap_scores) if len(ap_scores) > 0 else 0.0

# -----------------------------
# Run MAP Evaluation
# -----------------------------
map_score = mean_average_precision(user_item, top_n=5)

print("\n📊 Recommendation System Evaluation")
print("----------------------------------")
print(f"MAP@5 Score: {map_score:.4f}")
print("✅ Recommendation System MAP Evaluation Completed")
