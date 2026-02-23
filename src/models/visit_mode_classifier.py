import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# Load preprocessed data
df = pd.read_csv("data/processed/tourism_model_ready.csv")

print("Dataset shape:", df.shape)

# -----------------------------
# Drop text / non-numeric columns
# -----------------------------
drop_cols = [
    "Attraction",
    "AttractionAddress",
    "CityName"
]

df = df.drop(columns=[col for col in drop_cols if col in df.columns])
df = df.drop(columns=["VisitDate"], errors="ignore")


# -----------------------------
# Features & Target
# -----------------------------
X = df.drop("VisitMode", axis=1)
y = df["VisitMode"]

print("Features shape:", X.shape)
print("Target shape:", y.shape)

# -----------------------------
# Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -----------------------------
# Train Model
# -----------------------------
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# -----------------------------
# Evaluation
# -----------------------------
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
