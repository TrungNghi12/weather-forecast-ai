# 🌤️ WeatherIQ — Next-Day Temperature Forecasting (Cà Mau)

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.2%2B-F7931E.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7%2B-118500.svg)](https://xgboost.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end Machine Learning pipeline and interactive Streamlit web dashboard for time-series forecasting of daily maximum temperatures (`tempmax`) in Cà Mau Province, Vietnam (2015 – 2025).

---

## 📌 Project Overview

Accurate local weather forecasting is vital for agriculture, aquaculture, and disaster prevention in coastal regions like Cà Mau. This project demonstrates a production-grade machine learning workflow:
- **Historical Data**: 10 years of daily meteorological metrics (~4,018 daily records, 33 raw features).
- **Goal**: Predict the next day's maximum temperature $TempMax(T+1)$ using features engineered up to day $T$.
- **Web App**: Interactive dashboard with real-time predictions, auto-generated data insights, deep analytics, and an integrated weather assistant chatbot.

---

## 🏗️ End-to-End Machine Learning Pipeline

```text
┌───────────────────────────┐     ┌───────────────────────────┐
│     Raw Weather Data      │ ──> │    Data Preprocessing     │
│   (camau_weather.csv)     │     │ (Interpolation & Cleaning)│
└───────────────────────────┘     └───────────────────────────┘
                                                │
                                                ▼
┌───────────────────────────┐     ┌───────────────────────────┐
│     Model Training &      │ <── │    Feature Engineering    │
│    TimeSeriesSplit CV     │     │ (Lag-1, 7-Day Roll Mean)  │
└───────────────────────────┘     └───────────────────────────┘
              │
              ▼
┌───────────────────────────┐     ┌───────────────────────────┐
│     Model Serialization   │ ──> │    Streamlit Web App      │
│ (.pkl Pipeline Artifact)  │     │  (Interactive Analytics)  │
└───────────────────────────┘     └───────────────────────────┘
```

### Key Engineering Steps:
1. **Data Preprocessing & Cleaning**:
   - Linear interpolation for continuous weather series (`tempmax`, `tempmin`, `dew`, `humidity`, `sealevelpressure`).
   - Zero-filling for event-driven attributes (`precip`, `cloudcover`, `windgust`).
2. **Feature Engineering**:
   - Target Definition ($y$): `target = tempmax(T+1)` (next-day maximum temperature).
   - Rolling Features: 7-day rolling mean (`tempmax_roll7`) to capture short-term thermal momentum.
   - Multicollinearity Control: Evaluated Variance Inflation Factor (VIF) and Pearson correlation matrix to prune redundant attributes.
3. **Validation Strategy**:
   - 80/20 Time-Series Train/Test Split (respecting chronological order to eliminate data leakage).
   - Evaluated models using 5-fold `TimeSeriesSplit` cross-validation.

---

## 📊 Model Performance & Benchmarks

Multiple regression techniques were trained and evaluated on the out-of-sample Test Set (~800 days):

| Model Algorithm | $R^2$ Score ↑ | MAE (°C) ↓ | RMSE (°C) ↓ | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Linear Regression** | **0.938** | **0.492** | **0.635** | 🟢 **Selected Model** |
| Ridge Regression ($L_2$) | 0.938 | 0.493 | 0.635 | ⚪ Evaluated |
| Lasso Regression ($L_1$) | 0.935 | 0.505 | 0.651 | ⚪ Evaluated |
| ElasticNet | 0.932 | 0.518 | 0.665 | ⚪ Evaluated |
| Random Forest Regressor | 0.924 | 0.541 | 0.702 | ⚪ Evaluated |
| XGBoost Regressor | 0.918 | 0.563 | 0.728 | ⚪ Evaluated |

> **Selection Rationale**: Linear Regression combined with `StandardScaler` achieved top-tier predictive power ($R^2 \approx 0.938$, $MAE < 0.5^\circ C$), low computational footprint, zero risk of tree-based extrapolation issues, and high business interpretability via regression coefficients.

---

## 🚀 Interactive Web Dashboard Features

The Streamlit dashboard (`app.py`) offers 4 analytical modules:

1. **📋 Overview & Auto Insights**: Key Performance Indicators (KPIs), dataset quality check, and rule-based natural language insight generation.
2. **📊 Visual Charts**: Historical temperature timelines, Actual vs. Predicted regression scatter plots, parameter distributions, and boxplots.
3. **🔬 Deep Analytics**: Pearson correlation heatmap, monthly seasonality profiles, model coefficient breakdown, and IQR outlier detection.
4. **🎯 Real-Time Prediction**: Input current weather parameters to compute $TempMax(T+1)$ predictions along with a $\pm MAE$ confidence interval.
5. **🤖 WeatherIQ Assistant**: Integrated chatbot to query data statistics, model metrics, and weather trends.

---

## 📂 Repository Structure

```text
weather-forecast-ai/
├── data/
│   └── camau_weather.csv                 # Daily weather dataset (2015 - 2025)
├── models/
│   └── linear_regression_model.pkl       # Serialized Scikit-Learn Pipeline
├── notebooks/
│   └── weather_forecasting_model.ipynb   # Complete EDA & Model Benchmark Notebook
├── .gitignore                            # Git exclusion rules
├── app.py                                # Streamlit Web Dashboard application
├── README.md                             # Project documentation
└── requirements.txt                      # Python dependencies
```

---

## ⚡ Quickstart Guide

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/weather-forecast-ai.git
cd weather-forecast-ai
```

### 2. Set Up Virtual Environment & Dependencies
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Launch the Streamlit App
```bash
streamlit run app.py
```

The web application will open automatically in your default browser at `http://localhost:8501`.

---

## 🛠️ Tech Stack & Libraries

- **Language**: Python 3.9+
- **Data Manipulation**: `pandas`, `numpy`
- **Machine Learning**: `scikit-learn`, `xgboost`, `joblib`, `statsmodels`
- **Visualization**: `matplotlib`, `seaborn`
- **Web Application**: `streamlit`

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.
