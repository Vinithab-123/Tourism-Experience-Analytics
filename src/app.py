import streamlit as st
import pandas as pd
import joblib

# ===============================
# APP CONFIG
# ===============================
st.set_page_config(page_title="Tourism Experience Analytics", layout="wide")
st.title("🌍 Tourism Experience Analytics App")

# ===============================
# LOAD DATA & MODEL
# ===============================
@st.cache_data
def load_data():
    return pd.read_csv("data/processed/tourism_model_ready.csv")

@st.cache_resource
def load_model():
    return joblib.load("models/visit_mode_classifier.pkl")

df = load_data()
visit_mode_model = load_model()

st.success(f"Dataset loaded: {df.shape}")

# ===============================
# USER INPUT SECTION
# ===============================
st.header("🧍 User Input")

# Encoded dropdown mappings (must match training)
continent_map = {
    "Asia": 0,
    "Europe": 1,
    "Africa": 2,
    "America": 3,
    "Oceania": 4
}

country_map = {
    "India": 0,
    "USA": 1,
    "UK": 2,
    "France": 3,
    "Other": 4
}

# UI Inputs
col1, col2 = st.columns(2)

with col1:
    visit_year = st.number_input("Visit Year", 2000, 2025, 2013)
    continent_name = st.selectbox("Continent", list(continent_map.keys()))
    attraction_type = st.number_input("Attraction Type ID", min_value=1, value=63)

with col2:
    visit_month = st.number_input("Visit Month", 1, 12, 1)
    country_name = st.selectbox("Country", list(country_map.keys()))

continent = continent_map[continent_name]
country = country_map[country_name]

# ===============================
# VISIT MODE PREDICTION
# ===============================
st.subheader("🧭 Predicted Visit Mode")

# Create input with ALL required features
input_df = pd.DataFrame([{
    "Continent": continent,
    "Country": country,
    "AttractionTypeId": attraction_type,   # ✅ ADD THIS
    "Rating": 3.5,                          # default neutral
    "User_Avg_Rating": 3.5,
    "User_Total_Visits": 5
}])

# Ensure correct feature order (VERY IMPORTANT)
input_df = input_df[visit_mode_model.feature_names_in_]

prediction = visit_mode_model.predict(input_df)[0]

visit_mode_map = {
    0: "Business",
    1: "Family",
    2: "Friends",
    3: "Couples",
    4: "Solo"
}

st.success(
    f"Predicted Visit Mode: **{visit_mode_map.get(prediction, 'Unknown')}**"
)


# ===============================
# RECOMMENDATION SYSTEM (SAFE)
# ===============================
st.subheader("⭐ Recommended Attractions")

# Filter by attraction type if available
filtered_df = df[df["AttractionTypeId"] == attraction_type]

if filtered_df.empty:
    st.warning("No attractions found for selected type. Showing popular attractions instead.")
    filtered_df = df.copy()

# Popularity-based recommendation (memory safe)
top_attractions = (
    filtered_df.groupby("AttractionId")["Rating"]
    .mean()
    .sort_values(ascending=False)
    .head(5)
)

for i, (attr_id, rating) in enumerate(top_attractions.items(), start=1):
    st.write(f"**{i}. Attraction ID:** {attr_id} | ⭐ Avg Rating: {round(rating, 2)}")

# ===============================
# ANALYTICS SECTION
# ===============================
st.header("📊 Quick Insights")

col3, col4 = st.columns(2)

with col3:
    st.subheader("Top Continents by Visits")
    st.bar_chart(df["Continent"].value_counts())

with col4:
    st.subheader("Rating Distribution")
    st.bar_chart(df["Rating"].value_counts().sort_index())

# ===============================
# FOOTER
# ===============================
st.markdown("---")
st.caption("✅ Built for Tourism Experience Analytics Internship Project")
