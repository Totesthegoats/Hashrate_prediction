"""
Gradient Boosting models (XGBoost/LightGBM) for hashrate forecasting.
"""

import pandas as pd
import numpy as np
from typing import Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False


class BoostingModel:
    """Gradient Boosting model for hashrate forecasting."""
    
    def __init__(self, model_type: str = 'xgboost', n_estimators: int = 100, 
                 max_depth: int = 6, learning_rate: float = 0.1):
        """
        Initialize boosting model.
        
        Args:
            model_type: 'xgboost' or 'lightgbm'
            n_estimators: Number of boosting rounds
            max_depth: Maximum tree depth
            learning_rate: Learning rate
        """
        self.model_type = model_type.lower()
        if self.model_type == 'xgboost' and not XGBOOST_AVAILABLE:
            raise ImportError("XGBoost not installed. Install with: pip install xgboost")
        if self.model_type == 'lightgbm' and not LIGHTGBM_AVAILABLE:
            raise ImportError("LightGBM not installed. Install with: pip install lightgbm")
        
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.model = None
        self.feature_names = []
    
    def _create_features(self, hashrate_sma: pd.Series, exog: Optional[pd.DataFrame] = None, 
                        lags: int = 7) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Create supervised learning features from time series.
        
        Args:
            hashrate_sma: 7-day SMA of hashrate
            exog: Exogenous variables DataFrame
            lags: Number of lag features to create
            
        Returns:
            (features_df, target_series) tuple
        """
        df = pd.DataFrame(index=hashrate_sma.index)
        df['hashrate_sma'] = hashrate_sma.values
        
        # Create lag features
        for lag in range(1, lags + 1):
            df[f'lag_{lag}'] = hashrate_sma.shift(lag)
        
        # Rolling statistics
        df['rolling_mean_7'] = hashrate_sma.rolling(window=7).mean()
        df['rolling_mean_30'] = hashrate_sma.rolling(window=30).mean()
        df['rolling_std_7'] = hashrate_sma.rolling(window=7).std()
        df['rolling_max_7'] = hashrate_sma.rolling(window=7).max()
        df['rolling_min_7'] = hashrate_sma.rolling(window=7).min()
        
        # Time-based features
        df['day_of_week'] = df.index.dayofweek
        df['day_of_month'] = df.index.day
        df['month'] = df.index.month
        df['quarter'] = df.index.quarter
        df['year'] = df.index.year
        df['days_since_start'] = (df.index - df.index.min()).days
        
        # Add exogenous variables if provided
        if exog is not None:
            exog_aligned = exog.reindex(df.index)
            for col in exog.columns:
                if col not in ['hashrate']:  # Avoid circular dependency
                    df[col] = exog_aligned[col].values
        
        # Target variable (shifted by 1 day for next-day prediction)
        target = df['hashrate_sma'].shift(-1)
        
        # Drop rows with NaN
        valid_idx = ~(df.isna().any(axis=1) | target.isna())
        df = df[valid_idx].copy()
        target = target[valid_idx].copy()
        
        return df, target
    
    def fit(self, hashrate_sma: pd.Series, exog: Optional[pd.DataFrame] = None,
            lags: int = 7, validation_split: float = 0.2):
        """
        Fit boosting model.
        
        Args:
            hashrate_sma: 7-day SMA of hashrate
            exog: Exogenous variables DataFrame
            lags: Number of lag features
            validation_split: Fraction of data to use for validation
        """
        # Create features
        X, y = self._create_features(hashrate_sma, exog, lags)
        self.feature_names = X.columns.tolist()
        
        # Split into train/validation
        split_idx = int(len(X) * (1 - validation_split))
        X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]
        
        # Train model
        if self.model_type == 'xgboost':
            self.model = xgb.XGBRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                random_state=42,
                n_jobs=-1
            )
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
        else:  # lightgbm
            train_data = lgb.Dataset(X_train, label=y_train)
            val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
            
            params = {
                'objective': 'regression',
                'metric': 'rmse',
                'boosting_type': 'gbdt',
                'num_leaves': 31,
                'learning_rate': self.learning_rate,
                'feature_fraction': 0.9,
                'bagging_fraction': 0.8,
                'bagging_freq': 5,
                'verbose': -1
            }
            
            self.model = lgb.train(
                params,
                train_data,
                num_boost_round=self.n_estimators,
                valid_sets=[val_data],
                callbacks=[lgb.early_stopping(stopping_rounds=10), lgb.log_evaluation(0)]
            )
    
    def forecast(self, steps: int, hashrate_sma: pd.Series, 
                 exog: Optional[pd.DataFrame] = None, alpha: float = 0.05,
                 n_samples: int = 100) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        Generate forecast with prediction intervals using bootstrapping.
        
        Args:
            steps: Number of steps ahead to forecast
            hashrate_sma: Historical hashrate SMA (for creating initial features)
            exog: Future exogenous variables
            alpha: Significance level for prediction intervals
            n_samples: Number of bootstrap samples for intervals
            
        Returns:
            (forecast, lower_bound, upper_bound) tuple
        """
        if self.model is None:
            raise ValueError("Model must be fitted before forecasting")
        
        # Initialize forecast series
        last_date = hashrate_sma.index[-1]
        forecast_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=steps, freq='D')
        forecast = pd.Series(index=forecast_dates, dtype=float)
        
        # Create extended series for feature creation
        extended_sma = hashrate_sma.copy()
        
        # Bootstrap samples for prediction intervals
        forecasts_samples = []
        
        for step in range(steps):
            # Create features for this step
            X_step, _ = self._create_features(extended_sma, exog, lags=7)
            X_step = X_step.iloc[[-1]]  # Last row only
            
            # Predict
            if self.model_type == 'xgboost':
                pred = self.model.predict(X_step)[0]
                # Simple bootstrap: predict multiple times with slight variations
                preds_bootstrap = []
                for _ in range(n_samples):
                    X_boot = X_step.copy()
                    # Add small noise to features
                    noise = np.random.normal(0, 0.01, size=X_boot.shape)
                    X_boot = X_boot + noise
                    preds_bootstrap.append(self.model.predict(X_boot)[0])
            else:  # lightgbm
                pred = self.model.predict(X_step.iloc[-1:])[0]
                preds_bootstrap = []
                for _ in range(n_samples):
                    X_boot = X_step.copy()
                    noise = np.random.normal(0, 0.01, size=X_boot.shape)
                    X_boot = X_boot + noise
                    preds_bootstrap.append(self.model.predict(X_boot.iloc[-1:])[0])
            
            forecast.iloc[step] = pred
            forecasts_samples.append(preds_bootstrap)
            
            # Add prediction to extended series for next step
            new_value = pd.Series([pred], index=[forecast_dates[step]])
            extended_sma = pd.concat([extended_sma, new_value])
        
        # Compute prediction intervals from bootstrap samples
        lower_bound = pd.Series(index=forecast_dates, dtype=float)
        upper_bound = pd.Series(index=forecast_dates, dtype=float)
        
        for step in range(steps):
            samples = forecasts_samples[step]
            lower_bound.iloc[step] = np.percentile(samples, (alpha / 2) * 100)
            upper_bound.iloc[step] = np.percentile(samples, (1 - alpha / 2) * 100)
        
        return forecast, lower_bound, upper_bound
    
    def get_feature_importance(self) -> pd.Series:
        """Get feature importance scores."""
        if self.model is None:
            raise ValueError("Model must be fitted first")
        
        if self.model_type == 'xgboost':
            importance = self.model.feature_importances_
        else:  # lightgbm
            importance = self.model.feature_importance(importance_type='gain')
        
        return pd.Series(importance, index=self.feature_names).sort_values(ascending=False)

