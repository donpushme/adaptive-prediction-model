# Detailed CRPS Calculation Process

## Overview

CRPS (Continuous Ranked Probability Score) measures how well your Monte Carlo simulations predict real price movements. **Lower CRPS = Better Predictions**.

## Step-by-Step CRPS Calculation Process

### 1. **Data Preparation**

#### Input Data:
- **Predictions**: `miner_prediction` - List of 100 simulations, each containing 289 price points (24 hours × 12 intervals/hour + 1 initial)
- **Real Prices**: `real_prices` - List of actual price observations from external API
- **Time Increment**: 300 seconds (5 minutes)

#### Example Input:
```python
# Your predictions (100 simulations × 289 time points)
miner_prediction = [
    [{"time": "2025-01-30T17:33:00+00:00", "price": 50000}, ...],  # Simulation 1
    [{"time": "2025-01-30T17:33:00+00:00", "price": 60000}, ...],  # Simulation 2
    # ... 98 more simulations
]

# Real prices (sparse observations)
real_prices = [
    {"time": "2025-01-30T17:33:00+00:00", "price": 105165.69},
    {"time": "2025-01-30T17:38:00+00:00", "price": 105016.22},
    {"time": "2025-01-30T17:43:00+00:00", "price": 105066.94},
    # ... more observations
]
```

### 2. **Data Alignment and Filling**

#### Function: `full_fill_real_prices()`

This function aligns real prices with prediction time points and fills missing values with `NaN`:

```python
def full_fill_real_prices(prediction, real_prices):
    # Create lookup dictionary for real prices
    real_prices_dict = {entry["time"]: entry["price"] for entry in real_prices}
    
    # Fill missing times with NaN
    for entry in prediction:
        if entry["time"] not in real_prices_dict:
            real_prices_dict[entry["time"]] = np.nan
    
    # Return aligned list
    return [{"time": time, "price": price} for time, price in sorted(real_prices_dict.items())]
```

#### Result:
```python
# Aligned real prices (289 time points, missing values = NaN)
real_price_path = [
    {"time": "2025-01-30T17:33:00+00:00", "price": 105165.69},
    {"time": "2025-01-30T17:38:00+00:00", "price": 105016.22},
    {"time": "2025-01-30T17:43:00+00:00", "price": 105066.94},
    {"time": "2025-01-30T17:48:00+00:00", "price": np.nan},  # Missing observation
    # ... 285 more time points
]
```

### 3. **Data Conversion to Arrays**

#### Convert to NumPy Arrays:
```python
# Extract just the price values
predictions_path = [
    [50000, 51000, 52000, ...],  # Simulation 1 prices
    [60000, 70000, 80000, ...],  # Simulation 2 prices
    # ... 98 more simulations
]

real_price_path = [105165.69, 105016.22, 105066.94, np.nan, ...]
```

### 4. **CRPS Interval Definition**

The system calculates CRPS for **4 different time intervals**:

```python
scoring_intervals = {
    "5min": 300,      # 5 minutes = 1 step
    "30min": 1800,    # 30 minutes = 6 steps  
    "3hour": 10800,   # 3 hours = 36 steps
    "24hour_abs": 86400,  # 24 hours = 288 steps (absolute prices)
}
```

### 5. **Price Change Calculation**

#### Function: `calculate_price_changes_over_intervals()`

For each interval, calculate price changes in **basis points** (×10,000):

```python
def calculate_price_changes_over_intervals(price_paths, interval_steps, absolute_price=False):
    # Get prices at interval points
    interval_prices = price_paths[:, ::interval_steps]
    
    if absolute_price:
        return interval_prices[:, 1:]  # Return absolute prices for 24h
    
    # Calculate percentage changes in basis points
    return (np.diff(interval_prices, axis=1) / interval_prices[:, :-1]) * 10_000
```

#### Example for 5-minute intervals:
```python
# Original prices (first few steps)
simulation_1 = [50000, 51000, 52000, 53000, ...]
simulation_2 = [60000, 70000, 80000, 90000, ...]
real_prices = [105165.69, 105016.22, 105066.94, np.nan, ...]

# 5-minute changes (basis points)
sim_1_changes = [(51000-50000)/50000 * 10000, (52000-51000)/51000 * 10000, ...]
sim_1_changes = [200.0, 196.08, ...]  # 2% change = 200 basis points

real_changes = [(105016.22-105165.69)/105165.69 * 10000, ...]
real_changes = [-14.22, ...]  # -0.142% change = -14.22 basis points
```

### 6. **Missing Data Handling**

#### Function: `label_observed_blocks()`

Groups consecutive observed data and skips missing values:

```python
def label_observed_blocks(arr):
    # Example: [1.0, 2.0, np.nan, 4.0, np.nan, np.nan, 7.0, 8.0]
    # Result:  [0, 0, -1, 1, -1, -1, 2, 2]
    # Where: 0,1,2 = observed blocks, -1 = missing data
```

### 7. **CRPS Calculation for Each Interval**

#### Core CRPS Formula:
```python
from properscoring import crps_ensemble

# For each time interval
for t in range(num_intervals):
    forecasts = simulated_changes_block[:, t]  # 100 simulation values
    observation = real_changes_block[0, t]     # 1 real observation
    
    crps_score = crps_ensemble(observation, forecasts)
```

#### CRPS Ensemble Formula:
```
CRPS = (1/N) * Σ|y_n - x| - (1/2N²) * ΣΣ|y_n - y_m|
```

Where:
- `y_n` = forecast values (your 100 simulations)
- `x` = observation (real price change)
- `N` = number of forecasts (100)

#### Example Calculation:
```python
# Your 100 simulations for 5-minute change
forecasts = [200.0, 196.08, 180.0, 220.0, ...]  # 100 values
observation = -14.22  # Real 5-minute change

# First term: Average distance to observation
term1 = (1/100) * (|200.0 - (-14.22)| + |196.08 - (-14.22)| + ...)
term1 = (1/100) * (214.22 + 210.30 + 194.22 + 234.22 + ...)

# Second term: Ensemble spread
term2 = (1/2*100²) * (|200.0-196.08| + |200.0-180.0| + |196.08-180.0| + ...)
term2 = (1/20000) * (3.92 + 20.0 + 16.08 + ...)

CRPS = term1 - term2
```

### 8. **Special Handling for 24-Hour Interval**

For the 24-hour interval (`24hour_abs`), the system uses **absolute prices** instead of changes:

```python
if absolute_price:
    crps_values_block[t] = crps_values_block[t] / real_price_path[-1] * 10_000
```

This normalizes the CRPS score by the final real price.

### 9. **Aggregation Across All Intervals**

#### Final CRPS Score:
```python
# Sum CRPS across all intervals
total_crps = crps_5min + crps_30min + crps_3hour + crps_24hour
```

#### Example Breakdown:
```python
detailed_crps_data = [
    {"Interval": "5min", "Increment": 1, "CRPS": 45.2},
    {"Interval": "5min", "Increment": 2, "CRPS": 52.1},
    # ... more 5-minute intervals
    {"Interval": "5min", "Increment": "Total", "CRPS": 284.12},
    
    {"Interval": "30min", "Increment": 1, "CRPS": 120.5},
    # ... more 30-minute intervals
    {"Interval": "30min", "Increment": "Total", "CRPS": 479.69},
    
    {"Interval": "3hour", "Increment": 1, "CRPS": 350.2},
    # ... more 3-hour intervals
    {"Interval": "3hour", "Increment": "Total", "CRPS": 1080.5},
    
    {"Interval": "24hour_abs", "Increment": 1, "CRPS": 850.3},
    {"Interval": "24hour_abs", "Increment": "Total", "CRPS": 850.3},
    
    {"Interval": "Overall", "Increment": "Total", "CRPS": 2694.61}
]
```

## Key Insights for CRPS Optimization

### 1. **CRPS Rewards Both Accuracy and Uncertainty**
- **Too narrow ensemble**: High CRPS (underestimates uncertainty)
- **Too wide ensemble**: High CRPS (overestimates uncertainty)
- **Optimal spread**: Matches true market uncertainty

### 2. **Different Timeframes Need Different Approaches**
- **5min/30min**: Focus on short-term accuracy
- **3hour**: Balance short and medium-term
- **24hour**: Focus on long-term trends and extreme events

### 3. **Missing Data Impact**
- Missing real price observations are handled gracefully
- Only observed data points contribute to CRPS
- System continues even with sparse real price data

### 4. **Basis Points Scaling**
- All changes are calculated in basis points (×10,000)
- Makes CRPS comparable across different price levels
- 1% change = 100 basis points

### 5. **Ensemble Size Matters**
- Larger ensembles (100+ simulations) improve CRPS stability
- More simulations = better representation of uncertainty
- Balance between accuracy and computational cost

## Example CRPS Calculation Walkthrough

Let's trace through a complete example:

```python
# Your 100 simulations for ETH
predictions = [
    [50000, 51000, 52000, ...],  # Sim 1: 289 price points
    [60000, 70000, 80000, ...],  # Sim 2: 289 price points
    # ... 98 more simulations
]

# Real ETH prices (sparse observations)
real_prices = [
    {"time": "2025-01-30T17:33:00+00:00", "price": 105165.69},
    {"time": "2025-01-30T17:38:00+00:00", "price": 105016.22},
    {"time": "2025-01-30T17:43:00+00:00", "price": 105066.94},
]

# Step 1: Align and fill
aligned_real = [105165.69, 105016.22, 105066.94, np.nan, np.nan, ...]

# Step 2: Calculate 5-minute changes (basis points)
sim_1_5min_changes = [200.0, 196.08, 192.31, ...]  # 100 simulations
real_5min_changes = [-14.22, 4.83, np.nan, ...]    # Real changes

# Step 3: Calculate CRPS for each 5-minute interval
crps_5min_1 = crps_ensemble(-14.22, [200.0, 196.08, ...])  # ~45.2
crps_5min_2 = crps_ensemble(4.83, [196.08, 192.31, ...])   # ~52.1

# Step 4: Aggregate across all intervals
total_crps = 284.12 + 479.69 + 1080.5 + 850.3 = 2694.61
```

## Optimization Strategies Based on CRPS Calculation

### 1. **Volatility Scaling**
- Adjust your volatility multiplier to match real market volatility
- Test different multipliers: 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 20.0
- Find the multiplier that minimizes total CRPS

### 2. **Distribution Method Selection**
- Use different methods for different market conditions
- Normal: Low skew/kurtosis markets
- Student-t: High kurtosis (fat tails)
- Cornish-Fisher: High skewness
- Mixed: Complex distributions

### 3. **Ensemble Diversity**
- Ensure your 100 simulations capture true uncertainty
- Avoid overfitting to any single distribution
- Balance between accuracy and spread

### 4. **Time-Varying Parameters**
- Use your 288 predictions (one per 5-minute interval)
- Account for changing market conditions
- Adapt volatility, skewness, kurtosis over time

The key to lowering CRPS is creating simulations that accurately represent both the **mean direction** and **uncertainty** of real price movements across all time intervals. 