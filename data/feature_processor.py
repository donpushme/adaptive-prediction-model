import pandas as pd
import numpy as np
import ta
from typing import Dict, List, Tuple, Optional, Union
import warnings
from datetime import datetime, timedelta
import logging

warnings.filterwarnings('ignore')


class FeatureProcessor:
    """
    Comprehensive feature engineering pipeline for cryptocurrency and gold price prediction.
    Generates 50-80 features including technical indicators, volume analysis, and market microstructure.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        
        # Feature configuration
        self.rolling_windows = self.config.get('rolling_windows', [7, 14, 30, 90])
        self.lag_periods = self.config.get('lag_periods', list(range(1, 11)))
        self.autocorr_lags = self.config.get('autocorr_lags', [1, 5, 10, 20, 50])
        
        # US trading hours (UTC)
        self.us_trading_start = 13  # 9 AM EST
        self.us_trading_end = 20    # 4 PM EST
        
    def process_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Process raw OHLCV data and generate comprehensive features.
        
        Args:
            df: DataFrame with columns ['timestamp', 'open', 'high', 'low', 'close', 'volume']
            
        Returns:
            DataFrame with all engineered features
        """
        df = df.copy()
        
        # Ensure timestamp is datetime
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        # Basic price features
        df = self._add_price_features(df)
        
        # Technical indicators
        df = self._add_technical_indicators(df)
        
        # Volume features
        df = self._add_volume_features(df)
        
        # Time-based features
        df = self._add_time_features(df)
        
        # Rolling statistics
        df = self._add_rolling_statistics(df)
        
        # Autocorrelation features
        df = self._add_autocorrelation_features(df)
        
        # Market microstructure features
        df = self._add_microstructure_features(df)
        
        # Momentum and volatility features
        df = self._add_momentum_features(df)
        
        # Multi-timeframe features
        df = self._add_multitimeframe_features(df)
        
        # Clean up and validate
        df = self._cleanup_features(df)
        
        return df
    
    def _add_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add basic price-based features."""
        # Returns
        df['returns'] = df['close'].pct_change()
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        
        # Price levels
        df['price_level'] = df['close']
        df['price_change'] = df['close'] - df['close'].shift(1)
        df['price_change_pct'] = df['price_change'] / df['close'].shift(1)
        
        # OHLC relationships
        df['hl_ratio'] = df['high'] / df['low']
        df['oc_ratio'] = df['open'] / df['close']
        df['body_size'] = abs(df['close'] - df['open'])
        df['upper_shadow'] = df['high'] - np.maximum(df['open'], df['close'])
        df['lower_shadow'] = np.minimum(df['open'], df['close']) - df['low']
        
        # Price ranges
        df['daily_range'] = df['high'] - df['low']
        df['daily_range_pct'] = df['daily_range'] / df['close']
        
        # Lagged returns
        for lag in self.lag_periods:
            df[f'returns_lag_{lag}'] = df['returns'].shift(lag)
            df[f'log_returns_lag_{lag}'] = df['log_returns'].shift(lag)
        
        return df
    
    def _add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add technical indicators."""
        # RSI
        df['rsi'] = ta.momentum.RSIIndicator(df['close']).rsi()
        
        # MACD
        macd = ta.trend.MACD(df['close'])
        df['macd'] = macd.macd()
        df['macd_signal'] = macd.macd_signal()
        df['macd_diff'] = macd.macd_diff()
        
        # Bollinger Bands
        bb = ta.volatility.BollingerBands(df['close'])
        df['bb_upper'] = bb.bollinger_hband()
        df['bb_lower'] = bb.bollinger_lband()
        df['bb_middle'] = bb.bollinger_mavg()
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
        df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
        
        # ATR (Average True Range)
        df['atr'] = ta.volatility.AverageTrueRange(df['high'], df['low'], df['close']).average_true_range()
        
        # Stochastic Oscillator
        stoch = ta.momentum.StochasticOscillator(df['high'], df['low'], df['close'])
        df['stoch_k'] = stoch.stoch()
        df['stoch_d'] = stoch.stoch_signal()
        
        # Williams %R
        df['williams_r'] = ta.momentum.WilliamsRIndicator(df['high'], df['low'], df['close']).williams_r()
        
        # Commodity Channel Index
        df['cci'] = ta.trend.CCIIndicator(df['high'], df['low'], df['close']).cci()
        
        # Parabolic SAR
        df['psar'] = ta.trend.PSARIndicator(df['high'], df['low'], df['close']).psar()
        
        # Ichimoku Cloud
        ichimoku = ta.trend.IchimokuIndicator(df['high'], df['low'])
        df['ichimoku_a'] = ichimoku.ichimoku_a()
        df['ichimoku_b'] = ichimoku.ichimoku_b()
        df['ichimoku_base'] = ichimoku.ichimoku_base_line()
        df['ichimoku_conversion'] = ichimoku.ichimoku_conversion_line()
        
        return df
    
    def _add_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add volume-based features."""
        # Volume indicators
        df['volume_sma'] = df['volume'].rolling(window=20).mean()
        df['volume_ratio'] = df['volume'] / df['volume_sma']
        
        # OBV (On-Balance Volume)
        df['obv'] = ta.volume.OnBalanceVolumeIndicator(df['close'], df['volume']).on_balance_volume()
        
        # VWAP (Volume Weighted Average Price)
        df['vwap'] = (df['close'] * df['volume']).rolling(window=20).sum() / df['volume'].rolling(window=20).sum()
        df['vwap_ratio'] = df['close'] / df['vwap']
        
        # Volume Price Trend
        df['vpt'] = ta.volume.VolumePriceTrendIndicator(df['close'], df['volume']).volume_price_trend()
        
        # Money Flow Index
        df['mfi'] = ta.volume.MFIIndicator(df['high'], df['low'], df['close'], df['volume']).money_flow_index()
        
        # Accumulation/Distribution Line
        df['adl'] = ta.volume.AccDistIndexIndicator(df['high'], df['low'], df['close'], df['volume']).acc_dist_index()
        
        # Chaikin Money Flow
        df['cmf'] = ta.volume.ChaikinMoneyFlowIndicator(df['high'], df['low'], df['close'], df['volume']).chaikin_money_flow()
        
        # Volume rate of change
        df['volume_roc'] = df['volume'].pct_change()
        
        # Volume-price relationships
        df['volume_price_trend'] = (df['close'] - df['close'].shift(1)) * df['volume']
        
        return df
    
    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-based features."""
        # Extract time components
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['day_of_month'] = df['timestamp'].dt.day
        df['month'] = df['timestamp'].dt.month
        df['quarter'] = df['timestamp'].dt.quarter
        
        # US trading hours
        df['us_trading_hours'] = ((df['hour'] >= self.us_trading_start) & 
                                 (df['hour'] < self.us_trading_end)).astype(int)
        
        # Time since market open/close
        df['hours_since_market_open'] = (df['hour'] - self.us_trading_start) % 24
        df['hours_until_market_close'] = (self.us_trading_end - df['hour']) % 24
        
        # Weekend indicator
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        # Month end/beginning
        df['is_month_end'] = (df['day_of_month'] >= 25).astype(int)
        df['is_month_beginning'] = (df['day_of_month'] <= 5).astype(int)
        
        # Cyclical encoding for time features
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        return df
    
    def _add_rolling_statistics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add rolling statistics features."""
        for window in self.rolling_windows:
            # Rolling returns
            df[f'returns_rolling_mean_{window}'] = df['returns'].rolling(window=window).mean()
            df[f'returns_rolling_std_{window}'] = df['returns'].rolling(window=window).std()
            df[f'returns_rolling_skew_{window}'] = df['returns'].rolling(window=window).skew()
            df[f'returns_rolling_kurt_{window}'] = df['returns'].rolling(window=window).kurt()
            
            # Rolling volatility
            df[f'volatility_{window}'] = df['returns'].rolling(window=window).std() * np.sqrt(252 * 288)  # Annualized
            
            # Rolling price statistics
            df[f'price_rolling_mean_{window}'] = df['close'].rolling(window=window).mean()
            df[f'price_rolling_std_{window}'] = df['close'].rolling(window=window).std()
            df[f'price_rolling_min_{window}'] = df['close'].rolling(window=window).min()
            df[f'price_rolling_max_{window}'] = df['close'].rolling(window=window).max()
            
            # Rolling volume statistics
            df[f'volume_rolling_mean_{window}'] = df['volume'].rolling(window=window).mean()
            df[f'volume_rolling_std_{window}'] = df['volume'].rolling(window=window).std()
            
            # Rolling high-low range
            df[f'hl_range_rolling_mean_{window}'] = df['daily_range_pct'].rolling(window=window).mean()
            
        return df
    
    def _add_autocorrelation_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add autocorrelation features."""
        for lag in self.autocorr_lags:
            # Returns autocorrelation
            df[f'returns_autocorr_{lag}'] = df['returns'].rolling(window=50).apply(
                lambda x: x.autocorr(lag=lag) if len(x) > lag else np.nan
            )
            
            # Volume autocorrelation
            df[f'volume_autocorr_{lag}'] = df['volume'].rolling(window=50).apply(
                lambda x: x.autocorr(lag=lag) if len(x) > lag else np.nan
            )
            
            # Price autocorrelation
            df[f'price_autocorr_{lag}'] = df['close'].rolling(window=50).apply(
                lambda x: x.autocorr(lag=lag) if len(x) > lag else np.nan
            )
        
        return df
    
    def _add_microstructure_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add market microstructure features."""
        # Price gaps
        df['price_gap'] = df['open'] - df['close'].shift(1)
        df['price_gap_pct'] = df['price_gap'] / df['close'].shift(1)
        
        # Volume gaps
        df['volume_gap'] = df['volume'] - df['volume'].shift(1)
        df['volume_gap_pct'] = df['volume_gap'] / df['volume'].shift(1)
        
        # Bid-ask spread proxy (using high-low range)
        df['spread_proxy'] = df['daily_range'] / df['close']
        
        # Price impact (volume-weighted price change)
        df['price_impact'] = df['price_change'] * df['volume'] / df['volume'].rolling(window=20).mean()
        
        # Volume-price correlation
        df['volume_price_corr'] = df['returns'].rolling(window=20).corr(df['volume_roc'])
        
        # Price momentum indicators
        df['price_momentum_1h'] = df['close'] / df['close'].shift(12) - 1  # 1 hour (12 * 5min)
        df['price_momentum_4h'] = df['close'] / df['close'].shift(48) - 1  # 4 hours
        df['price_momentum_1d'] = df['close'] / df['close'].shift(288) - 1  # 1 day
        
        # Volume momentum
        df['volume_momentum_1h'] = df['volume'] / df['volume'].shift(12) - 1
        df['volume_momentum_4h'] = df['volume'] / df['volume'].shift(48) - 1
        
        return df
    
    def _add_momentum_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add momentum and trend features."""
        # Moving averages
        for window in [5, 10, 20, 50, 100]:
            df[f'sma_{window}'] = df['close'].rolling(window=window).mean()
            df[f'ema_{window}'] = df['close'].ewm(span=window).mean()
            
            # Price vs moving average
            df[f'price_vs_sma_{window}'] = df['close'] / df[f'sma_{window}'] - 1
            df[f'price_vs_ema_{window}'] = df['close'] / df[f'ema_{window}'] - 1
        
        # Rate of change
        for window in [5, 10, 20, 50]:
            df[f'roc_{window}'] = df['close'].pct_change(window)
        
        # Momentum oscillators
        df['momentum'] = df['close'] - df['close'].shift(10)
        df['rate_of_change'] = df['close'] / df['close'].shift(10)
        
        # Trend strength
        df['adx'] = ta.trend.ADXIndicator(df['high'], df['low'], df['close']).adx()
        
        # Directional indicators
        df['plus_di'] = ta.trend.ADXIndicator(df['high'], df['low'], df['close']).adx_pos()
        df['minus_di'] = ta.trend.ADXIndicator(df['high'], df['low'], df['close']).adx_neg()
        
        return df
    
    def _add_multitimeframe_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add multi-timeframe aggregated features."""
        # Resample to different timeframes
        timeframes = {
            '1h': '1H',
            '4h': '4H', 
            '1d': '1D'
        }
        
        for tf_name, tf_code in timeframes.items():
            # Resample OHLCV
            resampled = df.set_index('timestamp').resample(tf_code).agg({
                'open': 'first',
                'high': 'max',
                'low': 'min',
                'close': 'last',
                'volume': 'sum'
            }).dropna()
            
            # Calculate features for this timeframe
            resampled[f'{tf_name}_returns'] = resampled['close'].pct_change()
            resampled[f'{tf_name}_volatility'] = resampled[f'{tf_name}_returns'].rolling(window=20).std()
            resampled[f'{tf_name}_volume_sma'] = resampled['volume'].rolling(window=20).mean()
            
            # Forward fill to match original timeframe
            resampled = resampled.reindex(df['timestamp']).ffill()
            
            # Add to original dataframe
            for col in [f'{tf_name}_returns', f'{tf_name}_volatility', f'{tf_name}_volume_sma']:
                df[col] = resampled[col].values
        
        return df
    
    def _cleanup_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean up and validate features."""
        # Remove infinite values
        df = df.replace([np.inf, -np.inf], np.nan)
        
        # Forward fill missing values (limited)
        df = df.fillna(method='ffill', limit=5)
        
        # Drop rows with too many missing values
        max_missing = len(df.columns) * 0.3  # Allow 30% missing values
        df = df.dropna(thresh=len(df.columns) - max_missing)
        
        # Ensure all numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df = df[numeric_cols]
        
        self.logger.info(f"Generated {len(df.columns)} features")
        
        return df
    
    def get_feature_names(self) -> List[str]:
        """Get list of all feature names."""
        # This would be populated after processing data
        return []
    
    def get_feature_groups(self) -> Dict[str, List[str]]:
        """Get features grouped by category."""
        return {
            'price_features': ['returns', 'log_returns', 'price_level', 'price_change'],
            'technical_indicators': ['rsi', 'macd', 'bb_upper', 'bb_lower', 'atr'],
            'volume_features': ['volume_ratio', 'obv', 'vwap', 'mfi'],
            'time_features': ['hour', 'day_of_week', 'us_trading_hours'],
            'rolling_statistics': [col for col in self.get_feature_names() if 'rolling' in col],
            'autocorrelation': [col for col in self.get_feature_names() if 'autocorr' in col],
            'microstructure': ['price_gap', 'volume_gap', 'spread_proxy'],
            'momentum': [col for col in self.get_feature_names() if 'momentum' in col],
            'multitimeframe': [col for col in self.get_feature_names() if any(tf in col for tf in ['1h_', '4h_', '1d_'])]
        } 