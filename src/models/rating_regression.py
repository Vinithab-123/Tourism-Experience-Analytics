import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# ==============================
# Load dataset
# ==============================
df = pd.read_csv("data/processed/tourism_model_ready.csv")
print("Dataset loaded:", df.shape)

# ==============================
# Features & Target
# ==============================
features = [
    "VisitYear",
    "VisitMonth",
    "Continent",
    "Country",
    "Region",
    "CityName",
    "AttractionType",
    "User_Avg_Rating",
    "User_Total_Visits"
]


X = df[features]
y = df['Rating']

print("Features used:", features)

# ==============================
# Train-test split
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =====================================================
# 1️⃣ BASELINE MODEL — Linear Regression
# =====================================================
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

lr_preds = lr_model.predict(X_test)

lr_rmse = np.sqrt(mean_squared_error(y_test, lr_preds))
lr_r2 = r2_score(y_test, lr_preds)

# =====================================================
# 2️⃣ ADVANCED MODEL — Random Forest Regressor
# =====================================================
rf_model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

rf_preds = rf_model.predict(X_test)

rf_rmse = np.sqrt(mean_squared_error(y_test, rf_preds))
rf_r2 = r2_score(y_test, rf_preds)

# ==============================
# MODEL COMPARISON OUTPUT
# ==============================
print("\n📊 Regression Model Comparison")
print("----------------------------------")
print("Linear Regression:")
print(f"RMSE: {lr_rmse:.4f}")
print(f"R²  : {lr_r2:.4f}")

print("\nRandom Forest Regressor:")
print(f"RMSE: {rf_rmse:.4f}")
print(f"R²  : {rf_r2:.4f}")
