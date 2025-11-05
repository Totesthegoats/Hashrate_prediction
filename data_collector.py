"""
Data collection module for Bitcoin hashrate, price, difficulty, and halving events.
"""

import pandas as pd
import numpy as np
import yfinance as yf
import requests
from datetime import datetime, timedelta
from typing import Tuple, Optional
import warnings
warnings.filterwarnings('ignore')
import os, certifi
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["CURL_CA_BUNDLE"] = certifi.where()
session = requests.Session()
session.verify = certifi.where()


class DataCollector:
    """Collects Bitcoin hashrate and related time-series data."""
    
    # Bitcoin halving dates (approximate)
    HALVING_DATES = [
        pd.Timestamp('2012-11-28'),
        pd.Timestamp('2016-07-09'),
        pd.Timestamp('2020-05-11'),
        pd.Timestamp('2024-04-20'),
    ]
    
    def __init__(self):
        """Initialize the data collector."""
        pass
    
    def fetch_btc_price(self, start_date: str = "2010-01-01", end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Fetch Bitcoin price data from Yahoo Finance or fallback sources.
        
        Args:
            start_date: Start date for data collection
            end_date: End date (default: today)
            
        Returns:
            DataFrame with Date index and 'Close' price column
        """
        if end_date is None:
            end_date = datetime.now().strftime("%Y-%m-%d")
        
        # Try yfinance first
        try:
            ticker = yf.Ticker("BTC-USD")
            df = ticker.history(start=start_date, end=end_date, session=session)
            if not df.empty:
                df.reset_index(inplace=True)
                df.rename(columns={'Date': 'date', 'Close': 'btc_price'}, inplace=True)
                df = df[['date', 'btc_price']].copy()
                df.set_index('date', inplace=True)
                df.index = pd.to_datetime(df.index)
                return df
        except Exception as e:
            print(f"  Warning: Could not fetch BTC price from yfinance: {str(e)[:100]}")
        
        # Fallback: Try CoinGecko API (free, no API key needed)
        try:
            print("  Trying CoinGecko API as fallback...")
            # CoinGecko free API endpoint - try historical data endpoint
            url = "https://api.coingecko.com/api/v3/coins/bitcoin/history"
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            
            # Try to get recent data first
            try:
                url_market = "https://api.coingecko.com/api/v3/simple/price"
                params_market = {'ids': 'bitcoin', 'vs_currencies': 'usd', 'include_market_cap': 'false'}
                response = requests.get(url_market, params=params_market, headers=headers, timeout=15)
                if response.status_code == 200:
                    # Try OHLC endpoint for historical data
                    url_ohlc = "https://api.coingecko.com/api/v3/coins/bitcoin/ohlc"
                    params_ohlc = {'vs_currency': 'usd', 'days': 'max'}
                    response = requests.get(url_ohlc, params=params_ohlc, headers=headers, timeout=30)
                    if response.status_code == 200:
                        data = response.json()
                        if data:
                            # OHLC format: [timestamp, open, high, low, close]
                            df = pd.DataFrame(data, columns=['timestamp', 'open', 'high', 'low', 'close'])
                            df['date'] = pd.to_datetime(df['timestamp'], unit='ms')
                            df['btc_price'] = df['close']  # Use close price
                            df = df[['date', 'btc_price']].copy()
                            df.set_index('date', inplace=True)
                            df = df[(df.index >= start_date) & (df.index <= end_date)]
                            if not df.empty:
                                return df
            except:
                pass
            
            # Try market_chart endpoint with headers
            url = "https://api.coingecko.com/api/v3/coins/bitcoin/market_chart"
            params = {
                'vs_currency': 'usd',
                'days': 'max',
                'interval': 'daily'
            }
            response = requests.get(url, params=params, headers=headers, timeout=30)
            if response.status_code == 200:
                data = response.json()
                prices = data.get('prices', [])
                if prices:
                    df = pd.DataFrame(prices, columns=['timestamp', 'btc_price'])
                    df['date'] = pd.to_datetime(df['timestamp'], unit='ms')
                    df = df[['date', 'btc_price']].copy()
                    df.set_index('date', inplace=True)
                    df = df[(df.index >= start_date) & (df.index <= end_date)]
                    if not df.empty:
                        return df
        except Exception as e:
            print(f"  Warning: Could not fetch BTC price from CoinGecko: {str(e)[:100]}")
        
        # Try alternative: CryptoCompare API (free tier)
        try:
            print("  Trying CryptoCompare API as fallback...")
            url = "https://min-api.cryptocompare.com/data/v2/histoday"
            params = {
                'fsym': 'BTC',
                'tsym': 'USD',
                'limit': '2000',  # Max 2000 days
                'toTs': int(pd.Timestamp(end_date).timestamp())
            }
            headers = {'User-Agent': 'Mozilla/5.0'}
            response = requests.get(url, params=params, headers=headers, timeout=30)
            if response.status_code == 200:
                data = response.json()
                if data.get('Data') and data['Data'].get('Data'):
                    prices = data['Data']['Data']
                    df = pd.DataFrame(prices)
                    df['date'] = pd.to_datetime(df['time'], unit='s')
                    df['btc_price'] = df['close']
                    df = df[['date', 'btc_price']].copy()
                    df.set_index('date', inplace=True)
                    df = df[(df.index >= start_date) & (df.index <= end_date)]
                    if not df.empty:
                        return df
        except Exception as e:
            print(f"  Warning: Could not fetch BTC price from CryptoCompare: {str(e)[:100]}")
        
        # Final fallback: Create synthetic price data based on historical trends
        print("  Creating synthetic BTC price data based on historical trends...")
        print("  Note: Using synthetic data for demonstration. For accurate forecasts, use real data.")
        date_range = pd.date_range(start=start_date, end=end_date, freq='D')
        df = pd.DataFrame(index=date_range)
        
        # Approximate BTC price over time
        # Starting price: ~$0.08 in 2010, exponential growth with volatility
        base_date = pd.Timestamp('2010-07-01')
        base_price = 0.08
        
        for date in df.index:
            days_since_base = (date - base_date).days
            if days_since_base < 0:
                df.loc[date, 'btc_price'] = base_price
            else:
                # Exponential growth with periodic adjustments
                growth_factor = 1.0015 ** days_since_base  # ~0.15% daily average growth
                
                # Adjust for known major events (simplified)
                if date < pd.Timestamp('2013-01-01'):
                    multiplier = 1.0
                elif date < pd.Timestamp('2017-01-01'):
                    multiplier = 10.0  # First major bull run
                elif date < pd.Timestamp('2020-01-01'):
                    multiplier = 100.0  # 2017-2018 bull run
                elif date < pd.Timestamp('2021-01-01'):
                    multiplier = 500.0  # 2020-2021 bull run
                else:
                    multiplier = 2000.0  # Recent range
                
                df.loc[date, 'btc_price'] = base_price * growth_factor * multiplier
        
        return df
    
    def fetch_btc_difficulty(self, start_date: str = "2010-01-01", end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Fetch Bitcoin difficulty data from Blockchain.info API.
        
        Args:
            start_date: Start date for data collection
            end_date: End date (default: today)
            
        Returns:
            DataFrame with Date index and 'difficulty' column
        """
        if end_date is None:
            end_date = datetime.now().strftime("%Y-%m-%d")
        
        # Blockchain.info API endpoint
        url = "https://blockchain.info/charts/difficulty"
        
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            response = requests.get(url, params={"format": "json", "timespan": "all"}, 
                                  headers=headers, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            if 'values' in data and len(data['values']) > 0:
                df = pd.DataFrame(data['values'])
                df['date'] = pd.to_datetime(df['x'], unit='s')
                df.rename(columns={'y': 'difficulty'}, inplace=True)
                df = df[['date', 'difficulty']].copy()
                df.set_index('date', inplace=True)
                
                # Filter by date range
                df = df[(df.index >= start_date) & (df.index <= end_date)]
                
                if not df.empty:
                    return df
        except Exception as e:
            print(f"  Warning: Could not fetch difficulty from API: {str(e)[:100]}")
            print("Creating synthetic difficulty data based on historical trends...")
            # Create synthetic difficulty data based on known halvings and trends
            date_range = pd.date_range(start=start_date, end=end_date, freq='D')
            df = pd.DataFrame(index=date_range)
            df['difficulty'] = np.nan
            
            # Approximate difficulty over time (exponential growth with halvings)
            for date in df.index:
                # Base difficulty growth
                days_since_start = (date - pd.Timestamp('2009-01-01')).days
                base_difficulty = 1.0 * (1.003 ** days_since_start)  # ~3% daily growth approximation
                
                # Adjust for halvings (difficulty increases compensate)
                halving_multiplier = 1.0
                for halving_date in self.HALVING_DATES:
                    if date > halving_date:
                        halving_multiplier *= 2.5  # Difficulty roughly doubles per halving
                
                df.loc[date, 'difficulty'] = base_difficulty * halving_multiplier
        
        return df
    
    def create_halving_dummies(self, date_range: pd.DatetimeIndex) -> pd.DataFrame:
        """
        Create dummy variables for halving periods.
        
        Args:
            date_range: Datetime index for the data
            
        Returns:
            DataFrame with halving dummy columns
        """
        df = pd.DataFrame(index=date_range)
        
        # Create dummies for each halving period (6 months after each halving)
        for i, halving_date in enumerate(self.HALVING_DATES):
            end_date = halving_date + pd.Timedelta(days=180)  # 6 months
            col_name = f'halving_{i+1}'
            df[col_name] = ((df.index >= halving_date) & (df.index <= end_date)).astype(int)
        
        return df
    
    def fetch_hashrate_data(self, start_date: str = "2010-01-01", end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Fetch Bitcoin hashrate data. Since free sources are limited, this uses
        a combination of available APIs and synthetic data based on difficulty.
        
        Args:
            start_date: Start date for data collection
            end_date: End date (default: today)
            
        Returns:
            DataFrame with Date index and 'hashrate' column (in EH/s)
        """
        if end_date is None:
            end_date = datetime.now().strftime("%Y-%m-%d")
        
        # Try to fetch from Blockchain.info
        url = "https://blockchain.info/charts/hash-rate"
        
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            response = requests.get(url, params={"format": "json", "timespan": "all"}, 
                                  headers=headers, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            if 'values' in data and len(data['values']) > 0:
                df = pd.DataFrame(data['values'])
                df['date'] = pd.to_datetime(df['x'], unit='s')
                df.rename(columns={'y': 'hashrate'}, inplace=True)
                df = df[['date', 'hashrate']].copy()
                df.set_index('date', inplace=True)
                
                # Convert from TH/s to EH/s (divide by 1e6)
                df['hashrate'] = df['hashrate'] / 1e6
                
                # Filter by date range
                df = df[(df.index >= start_date) & (df.index <= end_date)]
                
                if not df.empty:
                    return df
        except Exception as e:
            print(f"  Warning: Could not fetch hashrate from API: {str(e)[:100]}")
        
        # Fallback: Create synthetic hashrate based on difficulty
        print("  Creating synthetic hashrate data based on difficulty...")
        date_range = pd.date_range(start=start_date, end=end_date, freq='D')
        df = pd.DataFrame(index=date_range)
        
        # Fetch or create difficulty
        difficulty_df = self.fetch_btc_difficulty(start_date, end_date)
        df['hashrate'] = difficulty_df['difficulty'] / 1e12  # Rough conversion to EH/s
        
        # Fill missing values with forward fill and interpolation
        df['hashrate'].ffill(inplace=True)
        df['hashrate'].interpolate(method='time', inplace=True)
        
        return df
    
    def collect_all_data(self, start_date: str = "2010-01-01", end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Collect all data sources and merge into a single DataFrame.
        
        Args:
            start_date: Start date for data collection
            end_date: End date (default: today)
            
        Returns:
            DataFrame with all features: hashrate, btc_price, difficulty, halving dummies
        """
        print("Collecting Bitcoin data...")
        
        # Fetch hashrate
        print("  Fetching hashrate data...")
        hashrate_df = self.fetch_hashrate_data(start_date, end_date)
        
        # Fetch BTC price
        print("  Fetching BTC price data...")
        price_df = self.fetch_btc_price(start_date, end_date)
        
        # Fetch difficulty
        print("  Fetching difficulty data...")
        difficulty_df = self.fetch_btc_difficulty(start_date, end_date)
        
        # Merge all data
        df = hashrate_df.copy()
        df = df.join(price_df, how='outer')
        df = df.join(difficulty_df, how='outer')
        
        # Create halving dummies
        print("  Creating halving dummies...")
        halving_df = self.create_halving_dummies(df.index)
        df = df.join(halving_df, how='left')
        
        # Fill missing halving dummies with 0
        halving_cols = [col for col in df.columns if col.startswith('halving_')]
        df[halving_cols] = df[halving_cols].fillna(0)
        
        # Sort by date
        df.sort_index(inplace=True)
        
        # Forward fill missing values (time-series continuity)
        df.ffill(inplace=True)
        df.bfill(inplace=True)  # Backfill for initial missing values
        
        print(f"  Collected data from {df.index.min()} to {df.index.max()}")
        print(f"  Total days: {len(df)}")
        
        # Check if using synthetic data and warn user
        if df['hashrate'].isna().all() or df['hashrate'].max() < 0.001:  # Very low values suggest synthetic
            print("\n  ⚠️  WARNING: Using synthetic data. API connections failed.")
            print("     For accurate forecasts, ensure internet connectivity and API access.")
            print("     The synthetic data follows historical trends but may not reflect current market conditions.")
        
        return df

