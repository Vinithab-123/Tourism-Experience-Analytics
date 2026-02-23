import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ==================== LOAD DATA ====================

df = pd.read_csv("data/processed/tourism_model_ready.csv")

print("Dataset loaded:", df.shape)

# ==================== FEATURE SELECTION ====================

target = "Rating"

features = [
    "VisitYear",
    "VisitMonth",
    "VisitMode",
    "AttractionTypeId",
    "Continent",
    "Country",
    "User_Avg_Rating",
    "User_Total_Visits"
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
    random_state=42
)

# ==================== SCALE NUMERICAL FEATURES ====================

scaler = StandardScaler()

num_cols = [
    "VisitYear",
    "VisitMonth",
    "User_Avg_Rating",
    "User_Total_Visits"
]

X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test[num_cols] = scaler.transform(X_test[num_cols])

# ==================== TRAIN REGRESSION MODEL ====================

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# ==================== PREDICTION ====================

y_pred = model.predict(X_test)

# ==================== REGRESSION EVALUATION ====================

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n📈 Regression Model Evaluation")
print("--------------------------------")
print(f"MAE  : {mae:.4f}")
print(f"MSE  : {mse:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R²   : {r2:.4f}")

print("✅ Regression Model Evaluation Completed")
