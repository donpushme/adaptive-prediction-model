#!/usr/bin/env python3
"""
Generate sample training data for cryptocurrency prediction model.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import argparse
from datetime import datetime, timedelta
import logging


def setup_logging():
    """Setup logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)


def generate_crypto_data(
    asset: str,
    start_date: datetime,
    end_date: datetime,
    base_price: float,
    volatility: float
) -> pd.DataFrame:
    """Generate synthetic cryptocurrency data."""
    
    # Generate timestamps (5-minute intervals)
    timestamps = pd.date_range(start=start_date, end=end_date, freq='5T')
    
    # Generate price data using geometric Brownian motion with jumps
    np.random.seed(42)  # For reproducibility
    
    n_periods = len(timestamps)
    prices = np.zeros(n_periods)
    prices[0] = base_price
    
    # Parameters
    mu = 0.0001  # Daily drift (0.01%)
    sigma = volatility  # Daily volatility
    jump_prob = 0.01  # 1% chance of jump per period
    jump_size = 0.05  # 5% jump size
    
    # Generate returns
    for i in range(1, n_periods):
        # Normal return
        normal_return = np.random.normal(mu, sigma)
        
        # Jump component
        if np.random.random() < jump_prob:
            jump_return = np.random.choice([jump_size, -jump_size])
        else:
            jump_return = 0
        
        # Total return
        total_return = normal_return + jump_return
        
        # Update price
        prices[i] = prices[i-1] * (1 + total_return)
    
    # Generate OHLCV data
    data = []
    for i, (timestamp, price) in enumerate(zip(timestamps, prices)):
        # Generate OHLC from price
        daily_volatility = sigma * 0.1  # Intraday volatility
        
        open_price = price * (1 + np.random.normal(0, daily_volatility))
        high_price = max(open_price, price) * (1 + abs(np.random.normal(0, daily_volatility)))
        low_price = min(open_price, price) * (1 - abs(np.random.normal(0, daily_volatility)))
        close_price = price
        
        # Generate volume (correlated with price movement)
        base_volume = 1000000  # Base volume
        price_change = abs(close_price - open_price) / open_price
        volume = base_volume * (1 + price_change * 10 + np.random.normal(0, 0.2))
        volume = max(volume, 100000)  # Minimum volume
        
        data.append({
            'timestamp': timestamp,
            'open': round(open_price, 2),
            'high': round(high_price, 2),
            'low': round(low_price, 2),
            'close': round(close_price, 2),
            'volume': int(volume)
        })
    
    return pd.DataFrame(data)


def main():
    parser = argparse.ArgumentParser(description='Generate sample cryptocurrency data')
    parser.add_argument('--output-dir', type=str, default='training_data',
                       help='Output directory for data files')
    parser.add_argument('--days', type=int, default=180,
                       help='Number of days of data to generate')
    parser.add_argument('--assets', nargs='+', 
                       default=['bitcoin', 'ethereum', 'solana', 'gold'],
                       help='Assets to generate data for')
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Asset configurations
    asset_configs = {
        'bitcoin': {'base_price': 50000, 'volatility': 0.02},
        'ethereum': {'base_price': 3000, 'volatility': 0.025},
        'solana': {'base_price': 100, 'volatility': 0.035},
        'gold': {'base_price': 2000, 'volatility': 0.015}
    }
    
    # Generate data for each asset
    start_date = datetime.now() - timedelta(days=args.days)
    end_date = datetime.now()
    
    for asset in args.assets:
        if asset not in asset_configs:
            logger.warning(f"Unknown asset: {asset}, skipping...")
            continue
        
        logger.info(f"Generating data for {asset}...")
        
        config = asset_configs[asset]
        df = generate_crypto_data(
            asset=asset,
            start_date=start_date,
            end_date=end_date,
            base_price=config['base_price'],
            volatility=config['volatility']
        )
        
        # Save to file
        output_file = output_dir / f"{asset}_5min.csv"
        df.to_csv(output_file, index=False)
        
        logger.info(f"Generated {len(df)} data points for {asset}")
        logger.info(f"Price range: ${df['close'].min():.2f} - ${df['close'].max():.2f}")
        logger.info(f"Data saved to: {output_file}")
    
    logger.info("Data generation completed!")


if __name__ == "__main__":
    main() 