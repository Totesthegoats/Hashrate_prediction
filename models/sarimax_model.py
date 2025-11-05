"""
SARIMAX model with exogenous regressors (BTC price, difficulty, halving dummies).
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from typing import Optional, Tuple
import warnings
warnings.filterwarnings('ignore')


class SARIMAXModel:
    """SARIMAX model with exogenous variables."""
    
    def __init__(self, log_transform: bool = True):
        """
        Initialize SARIMAX model.
        
        Args:
            log_transform: Whether to log-transform the target data
        """
        self.log_transform = log_transform
        self.model = None
        self.fitted_model = None
        self.order = (2, 1, 2)
        self.seasonal_order = (1, 1, 1, 7)
        self.exog_columns = []
    
    def fit(self, hashrate_sma: pd.Series, exog: pd.DataFrame, 
            order: Optional[Tuple] = None, seasonal_order: Optional[Tuple] = None):
        """
        Fit SARIMAX model.
        
        Args:
            hashrate_sma: 7-day SMA of hashrate (target)
            exog: DataFrame with exogenous variables (btc_price, difficulty, halving dummies)
            order: ARIMA order (p, d, q). If None, uses default (2, 1, 2)
            seasonal_order: Seasonal order (P, D, Q, s). If None, uses default (1, 1, 1, 7)
        """
        # Align data
        data = hashrate_sma.dropna()
        exog_aligned = exog.reindex(data.index).ffill().bfill()
        
        # Select relevant exogenous variables
        self.exog_columns = []
        if 'btc_price' in exog_aligned.columns:
            self.exog_columns.append('btc_price')
        if 'difficulty' in exog_aligned.columns:
            self.exog_columns.append('difficulty')
        halving_cols = [col for col in exog_aligned.columns if col.startswith('halving_')]
        self.exog_columns.extend(halving_cols)
        
        exog_data = exog_aligned[self.exog_columns].copy()
        
        # Clean data: remove NaN and inf values
        mask = ~(data.isna() | np.isinf(data))
        for col in exog_data.columns:
            mask = mask & ~(exog_data[col].isna() | np.isinf(exog_data[col]))
        
        data = data[mask]
        exog_data = exog_data[mask]
        
        # Log transform target if specified
        if self.log_transform:
            data = np.log1p(data)
            # Also log transform price and difficulty (they have exponential growth)
            if 'btc_price' in exog_data.columns:
                exog_data['btc_price'] = np.log1p(exog_data['btc_price'])
            if 'difficulty' in exog_data.columns:
                exog_data['difficulty'] = np.log1p(exog_data['difficulty'])
        
        # Final check: ensure no NaN or inf after transformations
        mask = ~(data.isna() | np.isinf(data))
        for col in exog_data.columns:
            mask = mask & ~(exog_data[col].isna() | np.isinf(exog_data[col]))
        
        data = data[mask]
        exog_data = exog_data[mask]
        
        if len(data) < 10:
            raise ValueError("Not enough valid data points after cleaning")
        
        # Set orders
        if order is not None:
            self.order = order
        if seasonal_order is not None:
            self.seasonal_order = seasonal_order
        
        # Remove seasonal order if not enough data
        if len(data) < 14:
            self.seasonal_order = None
        
        # Fit model
        try:
            if self.seasonal_order:
                self.fitted_model = SARIMAX(
                    data,
                    exog=exog_data,
                    order=self.order,
                    seasonal_order=self.seasonal_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False
                ).fit(disp=False, maxiter=100)
            else:
                self.fitted_model = SARIMAX(
                    data,
                    exog=exog_data,
                    order=self.order,
                    enforce_stationarity=False,
                    enforce_invertibility=False
                ).fit(disp=False, maxiter=100)
            
            self.model = self.fitted_model.model
        except Exception as e:
            print(f"  Warning: SARIMAX fitting failed: {e}")
            # Fallback to simpler model
            self.order = (1, 1, 1)
            self.seasonal_order = None
            self.fitted_model = SARIMAX(
                data,
                exog=exog_data,
                order=self.order,
                enforce_stationarity=False,
                enforce_invertibility=False
            ).fit(disp=False, maxiter=50)
            self.model = self.fitted_model.model
    
    def forecast(self, steps: int, exog: Optional[pd.DataFrame] = None, 
                 alpha: float = 0.05) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        Generate forecast with prediction intervals.
        
        Args:
            steps: Number of steps ahead to forecast
            exog: Future exogenous variables. If None, uses last known values
            alpha: Significance level for prediction intervals
            
        Returns:
            (forecast, lower_bound, upper_bound) tuple
        """
        if self.fitted_model is None:
            raise ValueError("Model must be fitted before forecasting")
        
        # Prepare future exogenous variables
        if exog is not None:
            exog_future = exog.reindex(pd.date_range(
                start=self.fitted_model.model.data.dates[-1] + pd.Timedelta(days=1),
                periods=steps,
                freq='D'
            ))[self.exog_columns]
            exog_future = exog_future.ffill().bfill()
        else:
            # Use last known values (simple forward fill)
            last_exog = self.fitted_model.model.data.orig_exog.iloc[-1:][self.exog_columns]
            exog_future = pd.DataFrame(
                np.tile(last_exog.values, (steps, 1)),
                columns=self.exog_columns,
                index=pd.date_range(
                    start=self.fitted_model.model.data.dates[-1] + pd.Timedelta(days=1),
                    periods=steps,
                    freq='D'
                )
            )
        
        # Generate forecast
        forecast_result = self.fitted_model.get_forecast(
            steps=steps,
            exog=exog_future,
            alpha=alpha
        )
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

