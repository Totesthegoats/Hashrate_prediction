"""
Baseline SARIMA/ARIMA model for hashrate forecasting.
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from typing import Optional, Tuple
import warnings
warnings.filterwarnings('ignore')


class SARIMAModel:
    """SARIMA/ARIMA model for hashrate forecasting."""
    
    def __init__(self, log_transform: bool = True):
        """
        Initialize SARIMA model.
        
        Args:
            log_transform: Whether to log-transform the data
        """
        self.log_transform = log_transform
        self.model = None
        self.fitted_model = None
        self.order = None
        self.seasonal_order = None
    
    def _check_stationarity(self, series: pd.Series) -> bool:
        """Check if series is stationary using ADF test."""
        result = adfuller(series.dropna())
        return result[1] <= 0.05  # p-value <= 0.05 means stationary
    
    def _auto_select_order(self, series: pd.Series, max_p: int = 3, max_d: int = 2, 
                          max_q: int = 3, seasonal: bool = True) -> Tuple[Tuple, Optional[Tuple]]:
        """
        Automatically select ARIMA order using AIC.
        
        Args:
            series: Time series to fit
            max_p, max_d, max_q: Maximum values for p, d, q
            seasonal: Whether to include seasonal component
            
        Returns:
            (order, seasonal_order) tuple
        """
        best_aic = np.inf
        best_order = (1, 1, 1)
        best_seasonal_order = None
        
        # Try different combinations
        for p in range(max_p + 1):
            for d in range(max_d + 1):
                for q in range(max_q + 1):
                    try:
                        if seasonal:
                            # Try with seasonal component (weekly seasonality: 7 days)
                            seasonal_order = (1, 1, 1, 7)
                            model = SARIMAX(series, order=(p, d, q), 
                                          seasonal_order=seasonal_order,
                                          enforce_stationarity=False,
                                          enforce_invertibility=False)
                        else:
                            model = ARIMA(series, order=(p, d, q))
                        
                        fitted = model.fit(disp=False, maxiter=50)
                        aic = fitted.aic
                        
                        if aic < best_aic:
                            best_aic = aic
                            best_order = (p, d, q)
                            best_seasonal_order = seasonal_order if seasonal else None
                    except:
                        continue
        
        return best_order, best_seasonal_order
    
    def fit(self, hashrate_sma: pd.Series, auto_select: bool = True):
        """
        Fit SARIMA model to hashrate SMA.
        
        Args:
            hashrate_sma: 7-day SMA of hashrate
            auto_select: Whether to automatically select order
        """
        # Prepare data
        data = hashrate_sma.dropna()
        
        # Log transform if specified
        if self.log_transform:
            data = np.log1p(data)  # log1p to handle zeros/very small values
        
        # Auto-select order if requested
        if auto_select:
            self.order, self.seasonal_order = self._auto_select_order(data)
            print(f"  Selected order: {self.order}, seasonal: {self.seasonal_order}")
        else:
            # Default orders
            self.order = (2, 1, 2)
            self.seasonal_order = (1, 1, 1, 7) if len(data) > 14 else None
        
        # Fit model
        try:
            if self.seasonal_order:
                self.fitted_model = SARIMAX(data, order=self.order,
                                          seasonal_order=self.seasonal_order,
                                          enforce_stationarity=False,
                                          enforce_invertibility=False).fit(disp=False)
            else:
                self.fitted_model = ARIMA(data, order=self.order).fit(disp=False)
            
            self.model = self.fitted_model.model
        except Exception as e:
            print(f"  Warning: Model fitting failed: {e}")
            # Fallback to simple ARIMA(1,1,1)
            self.order = (1, 1, 1)
            self.seasonal_order = None
            self.fitted_model = ARIMA(data, order=self.order).fit(disp=False)
            self.model = self.fitted_model.model
    
    def forecast(self, steps: int, alpha: float = 0.05) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        Generate forecast with prediction intervals.
        
        Args:
            steps: Number of steps ahead to forecast
            alpha: Significance level for prediction intervals (default: 0.05 for 95% CI)
            
        Returns:
            (forecast, lower_bound, upper_bound) tuple
        """
        if self.fitted_model is None:
            raise ValueError("Model must be fitted before forecasting")
        
        # Generate forecast
        forecast_result = self.fitted_model.get_forecast(steps=steps, alpha=alpha)
        forecast = forecast_result.predicted_mean
        conf_int = forecast_result.conf_int()
        
        # Get column names (they vary by model type)
        conf_cols = conf_int.columns.tolist()
        lower_col = conf_cols[0] if len(conf_cols) >= 1 else 'lower'
        upper_col = conf_cols[1] if len(conf_cols) >= 2 else 'upper'
        
        # Inverse log transform if needed
        if self.log_transform:
            forecast = np.expm1(forecast)
            conf_int[lower_col] = np.expm1(conf_int[lower_col])
            conf_int[upper_col] = np.expm1(conf_int[upper_col])
        
        lower_bound = conf_int[lower_col]
        upper_bound = conf_int[upper_col]
        
        return forecast, lower_bound, upper_bound
    
    def get_model_summary(self) -> str:
        """Get model summary string."""
        if self.fitted_model is None:
            return "Model not fitted yet."
        return str(self.fitted_model.summary())

