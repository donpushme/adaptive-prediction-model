import numpy as np
from datetime import datetime, timedelta, timezone
import requests
import json
import time
import pandas as pd
import os
from typing import List, Dict, Optional

intervals = {'240m':'240', '60m':'60', '15m':'15', '5m':'5'}
start = '2021-01-01T00:00:00'
trading_pairs = ['Crypto.BTC/USD', 'Crypto.ETH/USD', 'Metal.XAU/USD', 'Crypto.SOL/USD']
BASE_URL = "https://benchmarks.pyth.network/v1/shims/tradingview/history"
time_interval = 30 * 24 * 60 * 60  # 30 days in seconds

# Create training_data directory if it doesn't exist
os.makedirs("./training_data", exist_ok=True)

# Define file names for each trading pair
file_names = {
    'Crypto.BTC/USD': 'bitcoin_5min.csv',
    'Crypto.ETH/USD': 'ethereum_5min.csv', 
    'Crypto.SOL/USD': 'solana_5min.csv', 
    'Metal.XAU/USD': 'xau_5min.csv'
}

# Prepare time range
start_dt = datetime.fromisoformat(start).replace(tzinfo=timezone.utc)
end_dt = datetime.now(timezone.utc)

def get_last_timestamp(csv_filename: str) -> Optional[datetime]:
    """Get the last timestamp from existing CSV file"""
    if os.path.exists(csv_filename):
        try:
            df = pd.read_csv(csv_filename)
            if not df.empty:
                # Convert timestamp column to datetime and get the last one
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                last_timestamp = df['timestamp'].max()
                print(f"Found existing data ending at: {last_timestamp}")
                return last_timestamp.replace(tzinfo=timezone.utc)
        except Exception as e:
            print(f"Error reading existing file {csv_filename}: {e}")
    return None


def remove_duplicates(data_list: List[Dict]) -> List[Dict]:
    """Remove duplicate entries based on timestamp"""
    if not data_list:
        return data_list
    
    # Convert to DataFrame for easier duplicate removal
    df = pd.DataFrame(data_list)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Remove duplicates based on timestamp, keeping the last occurrence
    df_unique = df.drop_duplicates(subset=['timestamp'], keep='last')
    df_unique = df_unique.sort_values('timestamp').reset_index(drop=True)
    
    # Convert back to list of dicts
    df_unique['timestamp'] = df_unique['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')
    unique_data = df_unique.to_dict('records')
    
    duplicates_removed = len(data_list) - len(unique_data)
    if duplicates_removed > 0:
        print(f"Removed {duplicates_removed} duplicate entries")
    
    return unique_data


def merge_with_existing_data(new_data: List[Dict], csv_filename: str) -> pd.DataFrame:
    """Merge new data with existing data, removing duplicates"""
    existing_data = []
    
    # Load existing data if file exists
    if os.path.exists(csv_filename):
        try:
            existing_df = pd.read_csv(csv_filename)
            if not existing_df.empty:
                existing_data = existing_df.to_dict('records')
                print(f"Loaded {len(existing_data)} existing records")
        except Exception as e:
            print(f"Error loading existing data: {e}")
    
    # Combine existing and new data
    combined_data = existing_data + new_data
    print(f"Combined data: {len(existing_data)} existing + {len(new_data)} new = {len(combined_data)} total")
    
    # Remove duplicates
    unique_data = remove_duplicates(combined_data)
    
    # Convert to DataFrame
    df = pd.DataFrame(unique_data)
    if not df.empty:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp').reset_index(drop=True)
        df['timestamp'] = df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')
    
    return df


def fetch_trading_pair_data(trading_pair: str, csv_filename: str) -> List[Dict]:
    """Fetch data for a specific trading pair, starting from last available timestamp"""
    print(f"\n=== Fetching data for {trading_pair} ===")
    
    # Check for existing data and get last timestamp
    last_timestamp = get_last_timestamp(csv_filename)
    
    # If we have existing data, start from the last timestamp + 5 minutes
    if last_timestamp:
        fetch_start = last_timestamp + timedelta(minutes=5)
        print(f"Continuing from: {fetch_start}")
    else:
        fetch_start = start_dt
        print(f"Starting fresh from: {fetch_start}")
    
    # If the start time is already at or past the end time, no need to fetch
    if fetch_start >= end_dt:
        print(f"Data is already up to date. Last timestamp: {last_timestamp}")
        return []
    
    all_data = []
    current_start = fetch_start
    
    while current_start < end_dt:
        current_end = min(current_start + timedelta(seconds=time_interval), end_dt)
        from_time = int(current_start.replace(tzinfo=timezone.utc).timestamp())
        to_time = int(current_end.replace(tzinfo=timezone.utc).timestamp())

        print(f"Fetching {trading_pair} from {current_start} to {current_end}")

        try:
            response = requests.get(BASE_URL, params={
                "symbol": trading_pair,
                "resolution": intervals['5m'],
                "from": from_time,
                "to": to_time
            }, timeout=30)
            response.raise_for_status()
            data = response.json()

            # Check for valid data
            if "s" in data and data["s"] == "ok" and "t" in data and data["t"]:
                # Process the new API response format
                timestamps = data["t"]
                opens = data["o"]
                highs = data["h"]
                lows = data["l"]
                closes = data["c"]
                volumes = data["v"]
                
                # Convert timestamps to datetime and create data points
                batch_data = []
                for i in range(len(timestamps)):
                    timestamp = datetime.fromtimestamp(timestamps[i], tz=timezone.utc)
                    
                    # Skip if this timestamp is before our start time (avoid boundary overlaps)
                    if timestamp < fetch_start:
                        continue
                        
                    data_point = {
                        'timestamp': timestamp.strftime('%Y-%m-%d %H:%M:%S'),
                        'open': float(opens[i]),
                        'high': float(highs[i]),
                        'low': float(lows[i]),
                        'close': float(closes[i]),
                        'volume': float(volumes[i]) if volumes[i] is not None else 0.0
                    }
                    batch_data.append(data_point)
                
                all_data.extend(batch_data)
                print(f"Added {len(batch_data)} new data points for {trading_pair}")
                
            elif "s" in data and data["s"] == "no_data":
                print(f"No data available for {trading_pair} from {current_start} to {current_end}")
            else:
                print(f"API error for {trading_pair}: {data.get('s', 'Unknown error')}")

        except requests.exceptions.RequestException as e:
            print(f"Request error for {trading_pair}: {e}")
        except Exception as e:
            print(f"Unexpected error for {trading_pair}: {e}")

        # Move to next window
        current_start = current_end
        time.sleep(1)  # Be polite to the API
    
    print(f"Total new data points fetched: {len(all_data)}")
    return all_data

def main():
    """Main function to fetch data for all trading pairs"""
    # Fetch data for all trading pairs
    for trading_pair in trading_pairs:
        try:
            csv_filename = f"./training_data/{file_names[trading_pair]}"
            
            # Fetch new data for this trading pair
            new_data = fetch_trading_pair_data(trading_pair, csv_filename)
            
            # Merge with existing data and remove duplicates
            df = merge_with_existing_data(new_data, csv_filename)
            
            if not df.empty:
                # Save to CSV
                df.to_csv(csv_filename, index=False)
                
                print(f"✅ Saved {len(df)} total data points to {csv_filename}")
                print(f"Data range: {df['timestamp'].iloc[0]} to {df['timestamp'].iloc[-1]}")
                
                # Validate data quality
                duplicates = df.duplicated(subset=['timestamp']).sum()
                if duplicates > 0:
                    print(f"⚠️  Warning: {duplicates} duplicate timestamps found!")
                
                missing_values = df.isnull().sum().sum()
                if missing_values > 0:
                    print(f"⚠️  Warning: {missing_values} missing values found!")
                
                # Data quality stats
                print(f"Price range: ${df['low'].min():.2f} - ${df['high'].max():.2f}")
                print(f"Latest data: {df['timestamp'].iloc[-1]}")
                
                # Save to npy for backward compatibility (optional)
                try:
                    closes = np.array(df['close'].values, dtype=np.float32)
                    times = np.array([datetime.strptime(ts, '%Y-%m-%d %H:%M:%S').timestamp() for ts in df['timestamp']], dtype=np.int64)
                    
                    npy_filename = f"./training_data/{file_names[trading_pair].replace('.csv', '.npy')}"
                    np.save(npy_filename, {"close": closes, "time": times})
                    print(f"💾 Also saved binary format: {npy_filename}")
                except Exception as npy_error:
                    print(f"⚠️  Could not save .npy format: {npy_error}")
                
            else:
                print(f"❌ No data to save for {trading_pair}")
                
        except Exception as e:
            print(f"❌ Error processing {trading_pair}: {e}")
            import traceback
            traceback.print_exc()

    print("\n=== Data Fetching Complete ===")
    print("Files saved:")
    for trading_pair, filename in file_names.items():
        filepath = f"./training_data/{filename}"
        if os.path.exists(filepath):
            df = pd.read_csv(filepath)
            print(f"  ✅ {filename}: {len(df)} data points")
        else:
            print(f"  ❌ {filename}: Not created")


if __name__ == "__main__":
    main()