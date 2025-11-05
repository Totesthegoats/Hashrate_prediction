"""
Target definition module for threshold prediction.
"""

import pandas as pd
import numpy as np
from typing import Optional, Tuple


class TargetDefinition:
    """Defines and computes prediction targets based on threshold crossing."""
    
    def __init__(self, threshold: float, mode: str = "first_touch", sustained_days: int = 14):
        """
        Initialize target definition.
        
        Args:
            threshold: Hashrate threshold in ZH/s (e.g., 2.0 for 2 ZH/s)
            mode: 'first_touch' or 'sustained_break'
            sustained_days: Number of consecutive days required for sustained break
        """
        self.threshold = threshold
        self.mode = mode
        self.sustained_days = sustained_days
        
        if mode not in ['first_touch', 'sustained_break']:
            raise ValueError(f"Mode must be 'first_touch' or 'sustained_break', got {mode}")
    
    def compute_sma(self, hashrate: pd.Series, window: int = 7) -> pd.Series:
        """
        Compute simple moving average of hashrate.
        
        Args:
            hashrate: Daily hashrate series
            window: SMA window size (default: 7 days)
            
        Returns:
            Series with SMA values
        """
        return hashrate.rolling(window=window, min_periods=1).mean()
    
    def find_first_touch(self, sma: pd.Series) -> Optional[pd.Timestamp]:
        """
        Find first date when SMA >= threshold.
        
        Args:
            sma: 7-day SMA series
            
        Returns:
            First date when threshold is crossed, or None if never crossed
        """
        above_threshold = sma >= self.threshold
        if above_threshold.any():
            first_date = sma[above_threshold].index[0]
            return pd.Timestamp(first_date)
        return None
    
    def find_sustained_break(self, sma: pd.Series) -> Optional[pd.Timestamp]:
        """
        Find first date when SMA >= threshold and remains above for sustained_days.
        
        Args:
            sma: 7-day SMA series
            
        Returns:
            First date when sustained break occurs, or None if never occurs
        """
        above_threshold = sma >= self.threshold
        
        # Find consecutive periods above threshold
        for i in range(len(sma) - self.sustained_days + 1):
            window = above_threshold.iloc[i:i + self.sustained_days]
            if window.all():
                return pd.Timestamp(sma.index[i])
        
        return None
    
    def compute_target_date(self, hashrate: pd.Series) -> Optional[pd.Timestamp]:
        """
        Compute target date based on mode.
        
        Args:
            hashrate: Daily hashrate series
            
        Returns:
            Target date or None
        """
        sma = self.compute_sma(hashrate)
        
        if self.mode == "first_touch":
            return self.find_first_touch(sma)
        else:  # sustained_break
            return self.find_sustained_break(sma)
    
    def check_forecast_above_threshold(self, forecast: pd.Series) -> Optional[pd.Timestamp]:
        """
        Check if forecast crosses threshold and return first date.
        
        Args:
            forecast: Forecasted SMA series
            
        Returns:
            First date when forecast crosses threshold, or None
        """
        if self.mode == "first_touch":
            return self.find_first_touch(forecast)
        else:
            return self.find_sustained_break(forecast)

