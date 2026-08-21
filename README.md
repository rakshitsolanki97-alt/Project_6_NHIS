# Rossmann Sales and Customer Prediction

## Project Overview
This project focuses on analyzing the Rossmann Store Sales dataset and developing Machine Learning and Deep Learning models to predict future store sales.

The project includes Exploratory Data Analysis (EDA), feature engineering, machine learning modelling, LSTM-based time series forecasting, DVC data versioning, and deployment of an interactive prediction dashboard using Streamlit.

## Project Objectives
- Explore customer purchasing behaviour and sales patterns.
- Analyze the impact of promotions, holidays, customers, and competition on sales.
- Prepare and engineer relevant features for predictive modelling.
- Build and evaluate Machine Learning models for sales prediction.
- Develop an LSTM model for future sales forecasting.
- Track dataset versions using DVC.
- Deploy an interactive web application for sales and customer predictions.

## Exploratory Data Analysis
The analysis includes:
- Distribution of Daily Sales
- Promo2 Participation Analysis
- Customer vs Sales Relationship
- Sales Behaviour Before, During and After State Holidays
- Effect of Competition Distance on Sales
- Monthly Sales Trend Analysis
- Correlation Analysis using Heatmap

## Machine Learning Models
The following regression models were evaluated:

- Linear Regression
- Random Forest Regressor

Random Forest achieved significantly better predictive performance compared with Linear Regression and was selected as the stronger machine learning model.

## Deep Learning – LSTM Forecasting
A Long Short-Term Memory (LSTM) neural network was developed for time-series sales forecasting.

The model was used to generate a custom **6-week daily sales forecast**, allowing future sales behaviour to be analyzed over time.

## Streamlit Prediction Dashboard
An interactive Streamlit dashboard was developed to provide:

- Sales predictions
- Customer predictions
- Prediction visualization
- Custom 6-week sales forecasting
- Forecast summary statistics
- Downloadable prediction results

### Live Application

**Streamlit Dashboard:**  
https://project6nhis-6k6f9crn6rna9vtaqjjtse.streamlit.app/

## Data Version Control
DVC (Data Version Control) is used to track the main project datasets:

- `train.csv`
- `test.csv`
- `store.csv`

The corresponding `.dvc` files are included in this repository.

## Technologies Used
- Python
- Pandas
- NumPy
- Plotly
- Scikit-learn
- TensorFlow / Keras
- Streamlit
- Git
- GitHub
- DVC
- Jupyter Notebook

## Repository Structure
- `Rossmann Sales Forecasting.ipynb` – Complete analysis and modelling notebook
- `app.py` – Streamlit dashboard application
- `rossmann_lstm_model.keras` – Trained LSTM model
- `lstm_X_scaler.pkl` – LSTM input scaler
- `lstm_y_scaler.pkl` – LSTM target scaler
- `lstm_last_sequence.npy` – Sequence used for forecasting
- `lstm_forecast_metadata.json` – Forecast metadata
- `dashboard_predictions.csv` – Dashboard prediction data
- `six_week_forecast.csv` – Generated 6-week forecast
- `requirements.txt` – Deployment dependencies
- `train.csv.dvc` – DVC tracking file for training data
- `test.csv.dvc` – DVC tracking file for test data
- `store.csv.dvc` – DVC tracking file for store data

## Deployment
The prediction dashboard is deployed using **Streamlit Community Cloud** and connected to this GitHub repository.
