
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
import json

from tensorflow.keras.models import load_model

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(page_title="Rossmann Sales Forecasting", layout="wide")

st.title("Rossmann Sales and Customer Prediction Dashboard")

st.write("View sales and customer predictions and generate ""a custom 6-week sales forecast.")

# --------------------------------------------------
# Load Prediction Data
# --------------------------------------------------

prediction_data = pd.read_csv("dashboard_predictions.csv")

# --------------------------------------------------
# Load LSTM Forecast Components
# --------------------------------------------------

@st.cache_resource
def load_forecast_components():
    model = load_model("rossmann_lstm_model.keras")
    x_scaler = joblib.load("lstm_X_scaler.pkl")
    y_scaler = joblib.load("lstm_y_scaler.pkl")

    last_sequence = np.load("lstm_last_sequence.npy")

    with open("lstm_forecast_metadata.json", "r") as file:
        metadata = json.load(file)

    return (model, x_scaler, y_scaler, last_sequence, metadata)

(forecast_model, x_scaler, y_scaler, last_sequence, forecast_metadata) = load_forecast_components()

# --------------------------------------------------
# Sales and Customer Predictions
# --------------------------------------------------

st.header("Sales and Customer Predictions")

selected_id = st.selectbox("Select Record ID", prediction_data["Id"].tolist())

selected_record = prediction_data[prediction_data["Id"] == selected_id]

col1, col2 = st.columns(2)

with col1:
    st.metric("Predicted Sales", round(selected_record["Predicted Sales"].iloc[0], 2))

with col2:
    st.metric("Predicted Customers", round(selected_record["Predicted Customers"].iloc[0], 2))

# --------------------------------------------------
# Prediction Overview
# --------------------------------------------------

st.subheader("Prediction Overview")

overview_data = (prediction_data.head(100).melt(id_vars="Id", value_vars=["Predicted Sales", "Predicted Customers"],
                                                var_name="Prediction Type", value_name="Predicted Value"))

overview_fig = px.line(overview_data, x = "Id", y = "Predicted Value", color = "Prediction Type", title = "Predicted Sales and Customer Numbers")

st.plotly_chart(overview_fig, use_container_width=True)

# --------------------------------------------------
# Custom 6-Week Forecast
# --------------------------------------------------

st.header("Custom 6-Week Sales Forecast")

last_historical_date = pd.to_datetime(forecast_metadata["last_historical_date"])

minimum_forecast_date = (last_historical_date + pd.Timedelta(days=1))

selected_start_date = st.date_input("Select Forecast Start Date", value = minimum_forecast_date.date(), min_value = minimum_forecast_date.date())

if st.button("Generate 6-Week Forecast"):

    selected_start_date = pd.Timestamp(selected_start_date)

    gap_days = (selected_start_date - minimum_forecast_date).days

    total_forecast_days = (gap_days + 42)

    forecast_sequence = (last_sequence.copy())

    all_predictions = []

    for _ in range(total_forecast_days):

        sequence_scaled = (x_scaler.transform(forecast_sequence.reshape(1, -1)))

        sequence_3d = (sequence_scaled.reshape(1, len(forecast_sequence), 1))

        prediction_scaled = (forecast_model.predict(sequence_3d, verbose = 0))

        next_prediction = (y_scaler.inverse_transform(prediction_scaled)[0, 0])

        next_prediction = max(0, next_prediction)

        all_predictions.append(next_prediction)

        forecast_sequence = np.append(forecast_sequence[1:], next_prediction)

    selected_predictions = (all_predictions[gap_days:gap_days + 42])

    forecast_dates = pd.date_range(start = selected_start_date, periods = 42, freq = "D")

    custom_forecast = pd.DataFrame({"Date": forecast_dates, "Predicted Sales":selected_predictions})

    # --------------------------------------------------
    # Forecast Summary
    # --------------------------------------------------

    st.success("6-week forecast generated successfully.")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Average Forecast Sales", round(custom_forecast["Predicted Sales"].mean(), 2))

    with col2:
        st.metric("Maximum Forecast Sales", round(custom_forecast["Predicted Sales"].max(), 2))

    with col3:
        st.metric("Minimum Forecast Sales", round(custom_forecast["Predicted Sales"].min(), 2))

    # --------------------------------------------------
    # Forecast Chart
    # --------------------------------------------------

    forecast_fig = px.line(custom_forecast, x = "Date", y = "Predicted Sales", markers = True, title = "Next 6 Weeks Daily Sales Forecast")

    st.plotly_chart(forecast_fig, use_container_width=True)

    # --------------------------------------------------
    # Forecast Table
    # --------------------------------------------------

    st.subheader("42-Day Forecast Table")

    st.dataframe(custom_forecast, use_container_width=True)

    # --------------------------------------------------
    # Forecast Download
    # --------------------------------------------------

    forecast_csv = (custom_forecast.to_csv(index = False).encode("utf-8"))

    st.download_button(label="Download 6-Week Forecast", data = forecast_csv, file_name = "custom_6_week_forecast.csv", mime = "text/csv")

# --------------------------------------------------
# Final Prediction Download
# --------------------------------------------------

st.header("Download Prediction Results")

prediction_csv = (prediction_data.to_csv(index = False).encode("utf-8"))

st.download_button(label = "Download Sales and Customer Predictions", data = prediction_csv, file_name = "rossmann_predictions.csv", mime = "text/csv")
