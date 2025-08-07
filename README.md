# Cryptocurrency and Gold Price Prediction Model

A comprehensive AI model for predicting cryptocurrency and gold price distributions using advanced neural networks with multiple distribution parameters for Monte Carlo simulation optimization.

## Features

- **Multi-Asset Support**: Bitcoin, Ethereum, Solana, Gold (XAU)
- **Advanced Architecture**: LSTM/Transformer with attention mechanisms
- **Distribution Parameters**: Volatility, Skewness, Kurtosis, Conditional Mean, Autocorrelation, Jump Intensity
- **CRPS Optimization**: Continuous Ranked Probability Score minimization
- **Real-time Inference**: MongoDB integration for live predictions
- **Comprehensive Features**: 50-80 features including technical indicators, volume analysis, and market microstructure

## Project Structure

```
adaptive-model/
├── models/
│   ├── __init__.py
│   ├── distribution_predictor.py      # Main neural network model
│   ├── attention_mechanisms.py        # Attention layers
│   └── mixture_density.py            # Mixture density network heads
├── training/
│   ├── __init__.py
│   ├── advanced_trainer.py           # Training pipeline with CRPS
│   ├── multi_asset_trainer.py        # Multi-asset training
│   └── loss_functions.py             # CRPS and custom losses
├── data/
│   ├── __init__.py
│   ├── feature_processor.py          # Feature engineering pipeline
│   ├── database_manager.py           # MongoDB operations
│   └── data_generators.py            # Memory-efficient data loading
├── inference/
│   ├── __init__.py
│   ├── realtime_predictor.py         # Real-time inference
│   └── multi_asset_predictor.py      # Batch predictions
├── utils/
│   ├── __init__.py
│   ├── config.py                     # Configuration management
│   ├── metrics.py                    # Evaluation metrics
│   └── visualization.py              # Plotting utilities
├── scripts/
│   ├── train_model.py                # Training script
│   ├── predict_realtime.py           # Real-time prediction
│   └── evaluate_model.py             # Model evaluation
├── config/
│   ├── model_config.yaml             # Model hyperparameters
│   └── training_config.yaml          # Training configuration
├── training_data/                    # Placeholder for data
├── models_saved/                     # Saved model checkpoints
├── logs/                             # Training logs
└── requirements.txt
```

## Installation

1. **Clone the repository**:
```bash
git clone <repository-url>
cd adaptive-model
```

2. **Create virtual environment**:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Set up MongoDB** (optional but recommended):
```bash
# Install MongoDB
sudo apt install mongodb  # Ubuntu/Debian
# or
brew install mongodb-community  # macOS

# Start MongoDB
sudo systemctl start mongodb

# Test and setup database
python scripts/setup_database.py
```

5. **Set up environment variables**:
```bash
# Create .env file with MongoDB connection
echo "MONGODB_CONNECTION_STRING=mongodb://localhost:27017/crypto_predictions" > .env
```

## Data Preparation

1. **Prepare training data** in `training_data/` directory:
```
training_data/
├── bitcoin_5min.csv
├── ethereum_5min.csv
├── solana_5min.csv
└── gold_5min.csv
```

2. **Data format** (CSV with columns):
```csv
timestamp,open,high,low,close,volume
2024-01-01 00:00:00,50000.0,50100.0,49900.0,50050.0,1000000
```

## Usage

### Training

1. **Single Asset Training**:
```bash
python scripts/train_model.py --asset bitcoin --config config/training_config.yaml
```

2. **Multi-Asset Training**:
```bash
python scripts/train_model.py --multi-asset --config config/training_config.yaml
```

### Real-time Prediction

```bash
python scripts/predict_realtime.py --asset bitcoin --model-path models_saved/bitcoin_latest.ckpt
```

### Model Evaluation

```bash
python scripts/evaluate_model.py --asset bitcoin --model-path models_saved/bitcoin_latest.ckpt
```

## Model Architecture

### Distribution Parameters

The model predicts 6 key distribution parameters for each 5-minute interval:

1. **Volatility (σ)**: `softplus` activation, always positive
2. **Skewness (γ)**: `tanh` activation, bounded between [-1, 1]
3. **Kurtosis (κ)**: `softplus + 3` activation, ensures κ > 3
4. **Conditional Mean (μ)**: Linear activation
5. **Autocorrelation (ρ)**: `tanh` activation, bounded between [-1, 1]
6. **Jump Intensity (λ)**: `sigmoid` activation, bounded between [0, 1]

### Feature Engineering

The model uses 50-80 features including:

- **Price Features**: OHLCV, returns, log returns
- **Technical Indicators**: RSI, MACD, Bollinger Bands, ATR
- **Volume Features**: Volume-price relationships, OBV, VWAP
- **Time Features**: Hour of day, day of week, US trading hours
- **Rolling Statistics**: Volatility, skewness, kurtosis windows
- **Autocorrelation**: Multiple lag coefficients
- **Market Microstructure**: Price gaps, volume patterns

### CRPS Optimization

The model minimizes CRPS (Continuous Ranked Probability Score) across multiple time intervals:
- 5-minute intervals
- 30-minute intervals  
- 3-hour intervals
- 24-hour intervals

## Configuration

### Model Configuration (`config/model_config.yaml`)

```yaml
model:
  architecture: "lstm_attention"  # or "transformer"
  hidden_size: 256
  num_layers: 4
  dropout: 0.2
  attention_heads: 8
  
output_heads:
  volatility:
    activation: "softplus"
    hidden_size: 128
  skewness:
    activation: "tanh"
    hidden_size: 128
  kurtosis:
    activation: "softplus_plus_3"
    hidden_size: 128
  conditional_mean:
    activation: "linear"
    hidden_size: 128
  autocorrelation:
    activation: "tanh"
    hidden_size: 128
  jump_intensity:
    activation: "sigmoid"
    hidden_size: 128
```

### Training Configuration (`config/training_config.yaml`)

```yaml
training:
  batch_size: 64
  learning_rate: 0.001
  max_epochs: 100
  early_stopping_patience: 10
  
loss_weights:
  crps: 1.0
  volatility_mse: 0.1
  skewness_mse: 0.1
  kurtosis_mse: 0.1
  mean_mse: 0.1
  autocorr_mse: 0.1
  jump_mse: 0.1

data:
  sequence_length: 288  # 24 hours at 5-minute intervals
  forecast_horizon: 288
  train_split: 0.7
  val_split: 0.15
  test_split: 0.15
```

## Performance Monitoring

The model includes comprehensive monitoring:

- **Training Metrics**: Loss curves, parameter convergence
- **Validation Metrics**: CRPS scores, parameter accuracy
- **Real-time Monitoring**: Prediction confidence, model drift detection
- **Database Logging**: All predictions stored in MongoDB with timestamps

## API Integration

The model provides REST API endpoints for real-time predictions:

```python
# Example API usage
import requests

response = requests.post("http://localhost:8000/predict", {
    "asset": "bitcoin",
    "current_price": 50000,
    "volume": 1000000
})

predictions = response.json()
# Returns distribution parameters for next 288 intervals
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

MIT License - see LICENSE file for details

## Support

For questions and support, please open an issue on GitHub or contact the development team. 