"""
Main execution script for Bitcoin hashrate threshold prediction.
"""

import pandas as pd
import numpy as np
import argparse
from datetime import datetime
from typing import List, Tuple, Optional

from data_collector import DataCollector
from target_definition import TargetDefinition
from models.sarima_model import SARIMAModel
from models.sarimax_model import SARIMAXModel
from models.boosting_model import BoostingModel
from utils import compute_sma, plot_forecast_results, print_forecast_summary


def ensemble_forecast(forecasts: List[Tuple[str, pd.Series, pd.Series, pd.Series]]) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    Create ensemble forecast by averaging multiple models.
    
    Args:
        forecasts: List of (model_name, forecast, lower, upper) tuples
        
    Returns:
        (ensemble_forecast, ensemble_lower, ensemble_upper) tuple
    """
    if not forecasts:
        raise ValueError("No forecasts provided for ensemble")
    
    # Align all forecasts to the same index
    all_indices = set()
    for _, forecast, _, _ in forecasts:
        all_indices.update(forecast.index)
    
    aligned_index = pd.DatetimeIndex(sorted(all_indices))
    
    # Average forecasts
    ensemble_forecast = pd.Series(index=aligned_index, dtype=float)
    ensemble_lower = pd.Series(index=aligned_index, dtype=float)
    ensemble_upper = pd.Series(index=aligned_index, dtype=float)
    
    for _, forecast, lower, upper in forecasts:
        forecast_aligned = forecast.reindex(aligned_index).ffill().bfill()
        lower_aligned = lower.reindex(aligned_index).ffill().bfill()
        upper_aligned = upper.reindex(aligned_index).ffill().bfill()
        
        ensemble_forecast = ensemble_forecast.add(forecast_aligned, fill_value=0)
        ensemble_lower = ensemble_lower.add(lower_aligned, fill_value=0)
        ensemble_upper = ensemble_upper.add(upper_aligned, fill_value=0)
    
    n_models = len(forecasts)
    ensemble_forecast /= n_models
    ensemble_lower /= n_models
    ensemble_upper /= n_models
    
    return ensemble_forecast, ensemble_lower, ensemble_upper


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description='Bitcoin Hashrate Threshold Prediction',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --threshold 2.0 --mode first_touch
  python main.py --threshold 2.0 --mode sustained_break --days 14 --forecast-steps 365
        """
    )
    
    parser.add_argument('--threshold', type=float, default=2.0,
                       help='Hashrate threshold in ZH/s (default: 2.0)')
    parser.add_argument('--mode', type=str, default='first_touch',
                       choices=['first_touch', 'sustained_break'],
                       help='Target definition mode (default: first_touch)')
    parser.add_argument('--days', type=int, default=14,
                       help='Number of consecutive days for sustained break (default: 14)')
    parser.add_argument('--forecast-steps', type=int, default=365,
                       help='Number of days to forecast ahead (default: 365)')
    parser.add_argument('--start-date', type=str, default='2018-01-01',
                       help='Start date for data collection (default: 2018-01-01)')
    parser.add_argument('--use-ensemble', action='store_true',
                       help='Use ensemble of all models (default: False)')
    parser.add_argument('--models', type=str, nargs='+',
                       choices=['sarima', 'sarimax', 'boosting'],
                       default=['sarima', 'sarimax', 'boosting'],
                       help='Models to use (default: all)')
    parser.add_argument('--save-plot', type=str, default=None,
                       help='Path to save forecast plot (optional)')
    
    args = parser.parse_args()
    
    print("="*70)
    print("Bitcoin Hashrate Threshold Prediction")
    print("="*70)
    print(f"\nConfiguration:")
    print(f"  Threshold: {args.threshold} ZH/s")
    print(f"  Mode: {args.mode}")
    if args.mode == 'sustained_break':
        print(f"  Sustained days: {args.days}")
    print(f"  Forecast horizon: {args.forecast_steps} days")
    print(f"  Models: {', '.join(args.models)}")
    print(f"  Ensemble: {args.use_ensemble}")
    print()
    
    # Step 1: Collect data
    print("Step 1: Data Collection")
    print("-"*70)
    collector = DataCollector()
    data = collector.collect_all_data(start_date=args.start_date)
    
    # Compute 7-day SMA
    data['hashrate_sma'] = compute_sma(data['hashrate'], window=7)
    
    # Step 2: Initialize target definition
    print("\nStep 2: Target Definition")
    print("-"*70)
    target_def = TargetDefinition(
        threshold=args.threshold,
        mode=args.mode,
        sustained_days=args.days
    )
    
    # Check if threshold already crossed in historical data
    historical_target_date = target_def.compute_target_date(data['hashrate'])
    if historical_target_date:
        print(f"  Historical threshold crossed on: {historical_target_date.strftime('%Y-%m-%d')}")
    else:
        print(f"  Threshold not yet crossed in historical data")
    
    # Step 3: Fit models and generate forecasts
    print("\nStep 3: Model Training and Forecasting")
    print("-"*70)
    
    hashrate_sma = data['hashrate_sma'].dropna()
    forecasts = []
    
    # Prepare exogenous variables
    exog = data[['btc_price', 'difficulty']].copy()
    halving_cols = [col for col in data.columns if col.startswith('halving_')]
    for col in halving_cols:
        exog[col] = data[col]
    
    # SARIMA model
    if 'sarima' in args.models:
        print("\n  Fitting SARIMA model...")
        try:
            sarima_model = SARIMAModel(log_transform=True)
            sarima_model.fit(hashrate_sma, auto_select=True)
            forecast, lower, upper = sarima_model.forecast(steps=args.forecast_steps)
            forecasts.append(('SARIMA', forecast, lower, upper))
            
            threshold_date = target_def.check_forecast_above_threshold(forecast)
            print_forecast_summary('SARIMA', threshold_date, forecast, lower, upper)
        except Exception as e:
            print(f"  Error fitting SARIMA: {e}")
    
    # SARIMAX model
    if 'sarimax' in args.models:
        print("\n  Fitting SARIMAX model...")
        try:
            sarimax_model = SARIMAXModel(log_transform=True)
            sarimax_model.fit(hashrate_sma, exog)
            forecast, lower, upper = sarimax_model.forecast(steps=args.forecast_steps, exog=exog)
            forecasts.append(('SARIMAX', forecast, lower, upper))
            
            threshold_date = target_def.check_forecast_above_threshold(forecast)
            print_forecast_summary('SARIMAX', threshold_date, forecast, lower, upper)
        except Exception as e:
            print(f"  Error fitting SARIMAX: {e}")
    
    # Boosting model
    if 'boosting' in args.models:
        print("\n  Fitting Boosting model (XGBoost)...")
        try:
            boosting_model = BoostingModel(model_type='xgboost', n_estimators=100)
            boosting_model.fit(hashrate_sma, exog, lags=7)
            forecast, lower, upper = boosting_model.forecast(
                steps=args.forecast_steps, 
                hashrate_sma=hashrate_sma,
                exog=exog
            )
            forecasts.append(('XGBoost', forecast, lower, upper))
            
            threshold_date = target_def.check_forecast_above_threshold(forecast)
            print_forecast_summary('XGBoost', threshold_date, forecast, lower, upper)
        except Exception as e:
            print(f"  Error fitting Boosting: {e}")
    
    # Ensemble forecast
    if args.use_ensemble and len(forecasts) > 1:
        print("\n  Creating ensemble forecast...")
        ensemble_forecast, ensemble_lower, ensemble_upper = ensemble_forecast(forecasts)
        forecasts.append(('Ensemble', ensemble_forecast, ensemble_lower, ensemble_upper))
        
        threshold_date = target_def.check_forecast_above_threshold(ensemble_forecast)
        print_forecast_summary('Ensemble', threshold_date, ensemble_forecast, 
                              ensemble_lower, ensemble_upper)
    
    # Step 4: Visualize results
    if forecasts:
        print("\nStep 4: Visualization")
        print("-"*70)
        plot_forecast_results(
            data,
            'hashrate',
            forecasts,
            args.threshold,
            historical_target_date,
            save_path=args.save_plot
        )
    
    print("\n" + "="*70)
    print("Forecast Complete!")
    print("="*70)


if __name__ == '__main__':
    main()

