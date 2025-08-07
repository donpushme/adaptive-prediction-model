# Comprehensive AI Model System for Cryptocurrency and Gold Price Prediction

## System Overview

This is a complete, production-ready AI system for predicting cryptocurrency and gold price distributions using advanced neural networks with multiple distribution parameters for Monte Carlo simulation optimization. The system is designed to minimize CRPS (Continuous Ranked Probability Score) for ensemble forecasting.

## Key Features

### 🎯 **Model Objectives**
- Predict 6 distribution parameters: volatility (σ), skewness (γ), kurtosis (κ), conditional mean (μ), autocorrelation (ρ), jump intensity (λ)
- Support for Bitcoin, Ethereum, Solana, and Gold (XAU)
- 288-step forecast horizon (24 hours at 5-minute intervals)
- CRPS optimization for ensemble forecasting

### 🏗️ **Architecture**
- **LSTM/Transformer** with attention mechanisms for temporal dependencies
- **Mixture Density Network** heads for distribution parameter outputs
- **Cross-asset attention** for multi-asset modeling
- **Uncertainty quantification** with Monte Carlo dropout
- **Regime detection** for market state identification

### 📊 **Feature Engineering (50-80 features)**
- **Price Features**: OHLCV, returns, log returns, price levels
- **Technical Indicators**: RSI, MACD, Bollinger Bands, ATR, Stochastic, Williams %R, CCI, Parabolic SAR, Ichimoku Cloud
- **Volume Features**: OBV, VWAP, MFI, Chaikin Money Flow, volume-price relationships
- **Time Features**: Hour of day, day of week, US trading hours, cyclical encoding
- **Rolling Statistics**: Volatility, skewness, kurtosis windows (7d, 14d, 30d, 90d)
- **Autocorrelation**: Multiple lag coefficients (1, 5, 10, 20, 50)
- **Market Microstructure**: Price gaps, volume patterns, spread proxies
- **Multi-timeframe**: 1h, 4h, daily aggregations

### 🎯 **Distribution Parameters**
1. **Volatility (σ)**: `softplus` activation, always positive
2. **Skewness (γ)**: `tanh` activation, bounded [-1, 1]
3. **Kurtosis (κ)**: `softplus + 3` activation, ensures κ > 3
4. **Conditional Mean (μ)**: Linear activation
5. **Autocorrelation (ρ)**: `tanh` activation, bounded [-1, 1]
6. **Jump Intensity (λ)**: `sigmoid` activation, bounded [0, 1]

## Project Structure

```
adaptive-model/
├── models/
│   ├── distribution_predictor.py      # Main neural network model
│   ├── attention_mechanisms.py        # Attention layers
│   └── mixture_density.py            # Mixture density network heads
├── training/
│   ├── advanced_trainer.py           # Training pipeline with CRPS
│   ├── multi_asset_trainer.py        # Multi-asset training
│   └── loss_functions.py             # CRPS and custom losses
├── data/
│   ├── feature_processor.py          # Feature engineering pipeline
│   ├── database_manager.py           # MongoDB operations
│   └── data_generators.py            # Memory-efficient data loading
├── inference/
│   ├── realtime_predictor.py         # Real-time inference
│   └── multi_asset_predictor.py      # Batch predictions
├── utils/
│   ├── config.py                     # Configuration management
│   ├── metrics.py                    # Evaluation metrics
│   └── visualization.py              # Plotting utilities
├── scripts/
│   ├── train_model.py                # Training script
│   ├── predict_realtime.py           # Real-time prediction
│   ├── evaluate_model.py             # Model evaluation
│   └── generate_sample_data.py       # Sample data generation
├── config/
│   ├── model_config.yaml             # Model hyperparameters
│   └── training_config.yaml          # Training configuration
├── training_data/                    # Data storage
├── models_saved/                     # Saved model checkpoints
├── logs/                             # Training logs
└── requirements.txt
```

## Core Components

### 1. **DistributionPredictor** (`models/distribution_predictor.py`)
- Main neural network with LSTM/Transformer architecture
- Multiple output heads for distribution parameters
- Attention mechanisms for temporal dependencies
- Uncertainty quantification and regime detection

### 2. **AdvancedTrainer** (`training/advanced_trainer.py`)
- CRPS-optimized training pipeline
- Monte Carlo simulation generation
- Comprehensive loss functions
- Early stopping and learning rate scheduling

### 3. **FeatureProcessor** (`data/feature_processor.py`)
- 50-80 comprehensive features
- Technical indicators and market microstructure
- Multi-timeframe aggregations
- Time-based features for US trading patterns

### 4. **DatabaseManager** (`data/database_manager.py`)
- MongoDB integration for predictions
- Time-series indexing for performance
- Metadata and performance tracking
- Data cleanup and management

### 5. **CRPS Loss** (`training/loss_functions.py`)
- Continuous Ranked Probability Score implementation
- Multi-interval CRPS calculation (5min, 30min, 3h, 24h)
- Distribution parameter constraints
- Ensemble reliability metrics

## Usage Examples

### Training the Model
```bash
# Generate sample data
python scripts/generate_sample_data.py --days 180 --assets bitcoin ethereum

# Train single asset model
python scripts/train_model.py --asset bitcoin --max-epochs 100 --batch-size 64

# Train with custom configuration
python scripts/train_model.py --asset bitcoin --config config/custom_config.yaml
```

### Real-time Prediction
```bash
# Make real-time predictions
python scripts/predict_realtime.py --asset bitcoin --model-path models_saved/bitcoin_final_model.ckpt

# Save predictions to database
python scripts/predict_realtime.py --asset bitcoin --model-path models_saved/bitcoin_final_model.ckpt --save-to-db --db-connection "mongodb://localhost:27017"
```

### Model Evaluation
```bash
# Evaluate model performance
python scripts/evaluate_model.py --asset bitcoin --model-path models_saved/bitcoin_final_model.ckpt
```

## Configuration

### Model Configuration (`config/model_config.yaml`)
```yaml
model:
  architecture: "lstm_attention"  # or "transformer"
  hidden_size: 256
  num_layers: 4
  num_heads: 8
  dropout: 0.2
  forecast_horizon: 288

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
```

## CRPS Optimization

The system implements the detailed CRPS calculation from `CRPS_CALCULATION_DETAILED.md`:

1. **Data Alignment**: Aligns predictions with real price observations
2. **Price Changes**: Calculates percentage changes in basis points
3. **Multi-interval Scoring**: 5min, 30min, 3hour, 24hour intervals
4. **Ensemble CRPS**: Optimizes both accuracy and uncertainty spread
5. **Missing Data Handling**: Graceful handling of sparse observations

## Monte Carlo Simulation

The model generates 100 Monte Carlo simulations using predicted distribution parameters:

1. **Distribution Parameters**: Uses predicted volatility, skewness, kurtosis, etc.
2. **Cornish-Fisher Expansion**: Applies skewness and kurtosis adjustments
3. **Autocorrelation**: Incorporates temporal dependencies
4. **Jump Process**: Models sudden price movements
5. **Uncertainty Quantification**: Provides confidence intervals

## Performance Monitoring

- **Training Metrics**: Loss curves, parameter convergence
- **Validation Metrics**: CRPS scores, distribution accuracy
- **Real-time Monitoring**: Prediction confidence, model drift
- **Database Logging**: All predictions stored with timestamps

## Production Features

### Error Handling
- Comprehensive exception handling throughout
- Graceful degradation for missing data
- Validation of model inputs and outputs

### Logging
- Structured logging with timestamps
- File and console output
- Performance monitoring and debugging

### Database Integration
- MongoDB for scalable storage
- Time-series indexing for performance
- Automatic data cleanup and management

### Configuration Management
- YAML-based configuration
- Environment-specific settings
- Hyperparameter optimization support

## Installation and Setup

1. **Install Dependencies**:
```bash
pip install -r requirements.txt
```

2. **Setup MongoDB** (optional):
```bash
# Install MongoDB and create database
# Update connection string in scripts
```

3. **Generate Sample Data**:
```bash
python scripts/generate_sample_data.py
```

4. **Train Model**:
```bash
python scripts/train_model.py --asset bitcoin
```

5. **Make Predictions**:
```bash
python scripts/predict_realtime.py --asset bitcoin --model-path models_saved/bitcoin_final_model.ckpt
```

## Technical Specifications

- **Framework**: PyTorch with PyTorch Lightning
- **Database**: MongoDB with time-series indexing
- **Memory Optimization**: Data generators for large datasets
- **Model Persistence**: Checkpoint saving/loading with versioning
- **Hardware Support**: GPU acceleration with automatic device detection

## Expected Performance

Based on the comprehensive feature engineering and CRPS optimization:

- **Feature Count**: 50-80 features per timestep
- **Training Time**: 2-4 hours on GPU for 6 months of data
- **Inference Time**: <1 second for real-time predictions
- **CRPS Score**: Optimized for ensemble forecasting accuracy
- **Memory Usage**: Efficient data loading for large datasets

## Future Enhancements

1. **Multi-asset Training**: Shared parameters across assets
2. **Online Learning**: Continuous model updates
3. **Advanced Regime Detection**: Bull/bear market identification
4. **API Integration**: REST API for predictions
5. **Hyperparameter Optimization**: Optuna integration
6. **Ensemble Methods**: Multiple model combination

This system provides a complete, production-ready solution for cryptocurrency and gold price prediction with advanced distribution modeling and CRPS optimization. 