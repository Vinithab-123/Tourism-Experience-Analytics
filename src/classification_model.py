import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

# ==================== LOAD DATA ====================

df = pd.read_csv("data/processed/tourism_model_ready.csv")


print("Dataset loaded:", df.shape)

# ==================== SELECT FEATURES & TARGET ====================

target = "VisitMode"

features = [
    "Rating",
    "User_Avg_Rating",
    "User_Total_Visits",
    "AttractionTypeId",
    "Continent",
    "Country"
]

df = df[features + [target]].dropna()

# ==================== ENCODE CATEGORICAL FEATURES ====================

label_encoders = {}

for col in ["Continent", "Country"]:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# ==================== SPLIT DATA ====================

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==================== SCALE NUMERICAL FEATURES ====================

scaler = StandardScaler()

num_cols = ["Rating", "User_Avg_Rating", "User_Total_Visits"]
X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test[num_cols] = scaler.transform(X_test[num_cols])

# ==================== TRAIN CLASSIFICATION MODEL ====================

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# ==================== PREDICTION ====================

y_pred = model.predict(X_test)

# ==================== EVALUATION METRICS ====================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted")
recall = recall_score(y_test, y_pred, average="weighted")
f1 = f1_score(y_test, y_pred, average="weighted")

print("\n📊 Classification Model Evaluation")
print("----------------------------------")
print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-Score  : {f1:.4f}")

print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred))

print("✅ Classification Model Evaluation Completed")

import joblib
import os

# ===============================
# SAVE MODEL
# ===============================
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/visit_mode_classifier.pkl")

print("✅ Visit Mode Classification model saved as models/visit_mode_classifier.pkl")
