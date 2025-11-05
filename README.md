# Bitcoin Hashrate Threshold Prediction

A machine learning approach to forecast when Bitcoin's hashrate will reach a specific threshold (e.g., 2 ZH/s).

## Project Overview

This project implements multiple time-series forecasting models to predict the date when Bitcoin's 7-day SMA hashrate will cross a specified threshold.

## Features

- **Data Collection**: Automated fetching of hashrate data, BTC price, difficulty, and halving events
- **Target Definition**: Two modes:
  - First-touch: First date when 7-day SMA ≥ threshold
  - Sustained break: First date when 7-day SMA ≥ threshold and remains above for N consecutive days
- **Multiple Models**:
  - Baseline: SARIMA/ARIMA
  - SARIMAX with regressors (BTC price, difficulty, halving dummies)
  - Gradient Boosting (XGBoost/LightGBM)
  - Ensemble forecast
- **Evaluation**: Forecast dates with prediction intervals

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py --threshold 2.0 --mode first_touch --days 14
```

## Project Structure

```
.
├── main.py                 # Main execution script
├── data_collector.py       # Data fetching utilities
├── target_definition.py    # Target definition logic
├── models/
│   ├── __init__.py
│   ├── sarima_model.py     # SARIMA/ARIMA baseline
│   ├── sarimax_model.py    # SARIMAX with regressors
│   └── boosting_model.py  # XGBoost/LightGBM
├── utils.py                # Utility functions
└── requirements.txt
```

