# Sri Lanka Tourism Arrival Predictor
# Streamlit Web Application

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ── Page config ──────────────────────────────────────────
st.set_page_config(
    page_title="🇱🇰 Sri Lanka Tourism Predictor",
    page_icon="🇱🇰",
    layout="centered"
)

# ── Load model ───────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load('../model/xgboost_model.pkl')

model = load_model()

# ── Load data for SHAP background ────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv('../data/sl_tourism_dataset.csv')
    return df[['Year', 'Month', 'Inflation_Rate_pct',
               'Exchange_Rate_LKR_USD', 'Oil_Price_USD',
               'Is_Peak_Season', 'GDP_Growth_pct']]

X_background = load_data()

# ── Header ───────────────────────────────────────────────
st.title("🇱🇰 Sri Lanka Tourism Arrival Predictor")
st.markdown("### Powered by XGBoost + SHAP Explainability")
st.markdown("Enter the economic indicators below to predict monthly tourist arrivals.")
st.divider()

# ── Input Section ────────────────────────────────────────
st.subheader("📊 Input Economic Indicators")

col1, col2 = st.columns(2)

with col1:
    month = st.selectbox("Month", options=list(range(1, 13)),
        format_func=lambda x: ['Jan','Feb','Mar','Apr','May','Jun',
                                'Jul','Aug','Sep','Oct','Nov','Dec'][x-1])
    year = st.number_input("Year", min_value=2024, max_value=2030, value=2025)
    inflation = st.number_input("Inflation Rate (%)", min_value=0.0,
                                max_value=100.0, value=3.5, step=0.1)

with col2:
    exchange_rate = st.number_input("Exchange Rate (LKR/USD)",
                                    min_value=100.0, max_value=500.0,
                                    value=305.0, step=1.0)
    oil_price = st.number_input("Oil Price (USD/barrel)",
                                min_value=20.0, max_value=200.0,
                                value=80.0, step=1.0)
    gdp_growth = st.number_input("GDP Growth (%)", min_value=-15.0,
                                  max_value=20.0, value=5.0, step=0.1)

# Auto-calculate peak season
is_peak = 1 if month in [11, 12, 1, 2, 3, 4] else 0
season_label = "✅ Peak Season (Nov–Apr)" if is_peak else "⛅ Off-Peak Season (May–Oct)"
st.info(f"Season detected: {season_label}")

st.divider()

# ── Prediction ───────────────────────────────────────────
if st.button("🔮 PREDICT TOURIST ARRIVALS", use_container_width=True):

    # Build input dataframe
    input_data = pd.DataFrame([{
        'Year': year,
        'Month': month,
        'Inflation_Rate_pct': inflation,
        'Exchange_Rate_LKR_USD': exchange_rate,
        'Oil_Price_USD': oil_price,
        'Is_Peak_Season': is_peak,
        'GDP_Growth_pct': gdp_growth
    }])

    # Make prediction
    prediction = model.predict(input_data)[0]
    prediction = max(0, round(prediction))

    # Show result
    st.success(f"### ✈️ Predicted Tourist Arrivals: {prediction:,}")

    month_name = ['Jan','Feb','Mar','Apr','May','Jun',
                  'Jul','Aug','Sep','Oct','Nov','Dec'][month-1]
    st.markdown(f"**Prediction for {month_name} {year}**")

    st.divider()

    # ── SHAP Explanation ─────────────────────────────────
    st.subheader("🔍 Why this prediction? (SHAP Explanation)")

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_data)

    feature_names = input_data.columns.tolist()
    shap_df = pd.DataFrame({
        'Feature': feature_names,
        'SHAP Value': shap_values[0],
        'Input Value': input_data.values[0]
    }).sort_values('SHAP Value', key=abs, ascending=True)

    # Plot SHAP bar chart
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ['tomato' if v < 0 else 'steelblue' for v in shap_df['SHAP Value']]
    bars = ax.barh(shap_df['Feature'], shap_df['SHAP Value'], color=colors)
    ax.axvline(x=0, color='black', linewidth=0.8)
    ax.set_xlabel('SHAP Value (impact on prediction)')
    ax.set_title('Feature Contributions to This Prediction')

    for bar, val in zip(bars, shap_df['SHAP Value']):
        ax.text(bar.get_width() + (500 if val >= 0 else -500),
                bar.get_y() + bar.get_height()/2,
                f'{val:+,.0f}', va='center',
                ha='left' if val >= 0 else 'right', fontsize=9)

    plt.tight_layout()
    st.pyplot(fig)

    # ── Feature table ─────────────────────────────────────
    st.subheader("📋 Detailed Feature Impact")
    display_df = shap_df.copy()
    display_df['Direction'] = display_df['SHAP Value'].apply(
        lambda x: '⬆️ Increases arrivals' if x > 0 else '⬇️ Decreases arrivals')
    display_df['SHAP Value'] = display_df['SHAP Value'].apply(lambda x: f'{x:+,.0f}')
    display_df['Input Value'] = display_df['Input Value'].apply(lambda x: f'{x}')
    st.dataframe(display_df[['Feature','Input Value','SHAP Value','Direction']],
                 use_container_width=True)

st.divider()
st.caption("MSc AI — Machine Learning Assignment | Sri Lanka Tourism Predictor | XGBoost + SHAP")