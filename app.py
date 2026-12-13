import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="centered"
)

# Load the trained model
@st.cache_resource
def load_model():
    return joblib.load("house_price_model.joblib")

try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file 'house_price_model.joblib' not found. Please train and export the model first.")
    st.stop()

st.title("🏠 Real Estate Unit Price Predictor")
st.write(
    "Adjust the property attributes below to estimate the **House Price per Unit Area** "
    "using our trained predictive model."
)

st.divider()

col1, col2 = st.columns(2)

with col1:
    house_age = st.slider(
        "House Age (Years)",
        min_value=0.0,
        max_value=45.0,
        value=15.0,
        step=0.5
    )
    mrt_distance = st.number_input(
        "Distance to Nearest MRT Station (meters)",
        min_value=20.0,
        max_value=6500.0,
        value=500.0,
        step=25.0
    )
    convenience_stores = st.slider(
        "Number of Nearby Convenience Stores",
        min_value=0,
        max_value=10,
        value=4,
        step=1
    )

with col2:
    latitude = st.number_input(
        "Latitude",
        min_value=24.93000,
        max_value=25.02000,
        value=24.97110,
        step=0.00100,
        format="%.5f"
    )
    longitude = st.number_input(
        "Longitude",
        min_value=121.47000,
        max_value=121.57000,
        value=121.53863,
        step=0.00100,
        format="%.5f"
    )

def engineer_features(age, distance, stores, lat, lon):
    distance_to_city_center = np.sqrt((lat - 24.93000)**2 + (lon - 121.47000)**2)
    accessibility_score = stores / (distance + 1.0)
    high_store_density = 1 if stores >= 5 else 0
    transaction_season = 2
    
    age_category_young = 1 if 5.0 < age <= 15.0 else 0
    age_category_middle = 1 if 15.0 < age <= 30.0 else 0
    age_category_old = 1 if age > 30.0 else 0

    # Built to match the scaler index
    df_input = pd.DataFrame([{
        'No': 1,
        'X2 house age': age,
        'X3 distance to the nearest MRT station': distance,
        'X4 number of convenience stores': stores,
        'X5 latitude': lat,
        'X6 longitude': lon,
        'distance_to_city_center': distance_to_city_center,
        'accessibility_score': accessibility_score,
        'high_store_density': high_store_density,
        'transaction_season': transaction_season,
        'age_category_young': age_category_young,
        'age_category_middle': age_category_middle,
        'age_category_old': age_category_old
    }])
    return df_input

st.divider()

if st.button("Predict House Price", type="primary", use_container_width=True):
    prepared_features = engineer_features(house_age, mrt_distance, convenience_stores, latitude, longitude)
    
    # Assuming scaling pipeline was dumped within the model estimator or handled directly
    prediction = model.predict(prepared_features)[0]
    st.success(f"### Estimated Price per Unit Area: **{prediction:.2f}**")
    st.caption(
        "Note: Based on the UCI Real Estate dataset "
        "(1 unit = 10,000 New Taiwan Dollar / Ping, where 1 Ping = 3.3 m²)."
    )
