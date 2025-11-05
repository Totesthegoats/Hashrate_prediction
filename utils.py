"""
Utility functions for the hashrate prediction project.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple, Optional
from datetime import datetime, timedelta

try:
    plt.style.use('seaborn-v0_8-darkgrid')
except:
    plt.style.use('seaborn-darkgrid')
sns.set_palette("husl")


def compute_sma(hashrate: pd.Series, window: int = 7) -> pd.Series:
    """
    Compute simple moving average.
    
    Args:
        hashrate: Daily hashrate series
        window: Window size for SMA
        
    Returns:
        SMA series
    """
    return hashrate.rolling(window=window, min_periods=1).mean()


def plot_forecast_results(data: pd.DataFrame, hashrate_col: str, 
                         forecasts: List[Tuple[str, pd.Series, pd.Series, pd.Series]],
                         threshold: float, target_date: Optional[datetime] = None,
                         save_path: Optional[str] = None):
    """
    Plot historical data and forecasts.
    
    Args:
        data: Historical data DataFrame
        hashrate_col: Column name for hashrate
        forecasts: List of (model_name, forecast, lower, upper) tuples
        threshold: Threshold value to plot
        target_date: Target date if known
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Plot historical hashrate
    sma = compute_sma(data[hashrate_col])
    ax.plot(sma.index, sma.values, label='Historical 7-day SMA', 
            color='black', linewidth=2, alpha=0.7)
    
    # Plot threshold line
    ax.axhline(y=threshold, color='red', linestyle='--', 
               linewidth=2, label=f'Threshold ({threshold} ZH/s)', alpha=0.7)
    
    # Plot forecasts
    colors = ['blue', 'green', 'orange', 'purple']
    for i, (model_name, forecast, lower, upper) in enumerate(forecasts):
        color = colors[i % len(colors)]
        ax.plot(forecast.index, forecast.values, 
               label=f'{model_name} Forecast', color=color, linewidth=2)
        ax.fill_between(forecast.index, lower.values, upper.values,
                       alpha=0.2, color=color, label=f'{model_name} 95% CI')
    
    # Plot target date if known
    if target_date:
        ax.axvline(x=target_date, color='red', linestyle=':', 
                  linewidth=2, label='Target Date', alpha=0.7)
    
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Hashrate (ZH/s)', fontsize=12)
    ax.set_title('Bitcoin Hashrate Forecast - Threshold Crossing Prediction', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Plot saved to {save_path}")
    else:
        plt.show()


def create_forecast_dates(last_date: pd.Timestamp, steps: int) -> pd.DatetimeIndex:
    """
    Create date range for forecasts.
    
    Args:
        last_date: Last date in historical data
        steps: Number of steps to forecast
        
    Returns:
        DatetimeIndex for forecast period
    """
    return pd.date_range(start=last_date + pd.Timedelta(days=1), periods=steps, freq='D')


def format_date_range(date: pd.Timestamp) -> str:
    """Format date for display."""
    return date.strftime('%Y-%m-%d')


def print_forecast_summary(model_name: str, threshold_date: Optional[pd.Timestamp],
                          forecast_mean: pd.Series, lower_bound: pd.Series,
                          upper_bound: pd.Series):
    """
    Print formatted forecast summary.
    
    Args:
        model_name: Name of the model
        threshold_date: Predicted threshold crossing date
        forecast_mean: Mean forecast
        lower_bound: Lower bound of forecast
        upper_bound: Upper bound of forecast
    """
    print(f"\n{'='*60}")
    print(f"Model: {model_name}")
    print(f"{'='*60}")
    
    if threshold_date:
        print(f"Predicted threshold crossing date: {format_date_range(threshold_date)}")
        print(f"Days from now: {(threshold_date - pd.Timestamp.now()).days}")
    else:
        print("Threshold not reached in forecast period")
    
    print(f"\nForecast statistics (next 30 days):")
    print(f"  Mean: {forecast_mean.head(30).mean():.4f} ZH/s")
    print(f"  Min: {forecast_mean.head(30).min():.4f} ZH/s")
    print(f"  Max: {forecast_mean.head(30).max():.4f} ZH/s")
    print(f"  95% CI lower: {lower_bound.head(30).min():.4f} ZH/s")
    print(f"  95% CI upper: {upper_bound.head(30).max():.4f} ZH/s")

