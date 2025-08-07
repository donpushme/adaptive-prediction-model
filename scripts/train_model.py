#!/usr/bin/env python3
"""
Training script for cryptocurrency and gold price prediction model.
"""

import argparse
import yaml
import torch
import torch.nn as nn
import torch.utils.data as data
import pandas as pd
import numpy as np
from pathlib import Path
import logging
import sys
import os
from typing import Dict, Tuple

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from models.distribution_predictor import DistributionPredictor
from training.advanced_trainer import AdvancedTrainer
from data.feature_processor import FeatureProcessor
from data.database_manager import DatabaseManager
from utils.config import load_config
from utils.metrics import calculate_crps_metrics, calculate_distribution_metrics


def setup_logging():
    """Setup logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/training.log'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)


def load_data(asset: str, data_dir: str = "training_data") -> pd.DataFrame:
    """Load training data for specified asset."""
    data_path = Path(data_dir) / f"{asset}_5min.csv"
    
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    df = pd.read_csv(data_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    return df


def create_data_loaders(
    features: np.ndarray,
    targets: Dict[str, np.ndarray],
    asset_ids: np.ndarray,
    config: Dict,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15
) -> Tuple[data.DataLoader, data.DataLoader, data.DataLoader]:
    """Create train, validation, and test data loaders."""
    
    # Calculate split indices
    total_samples = len(features)
    train_end = int(total_samples * train_ratio)
    val_end = int(total_samples * (train_ratio + val_ratio))
    
    # Split data
    train_features = features[:train_end]
    train_targets = {k: v[:train_end] for k, v in targets.items()}
    train_asset_ids = asset_ids[:train_end]
    
    val_features = features[train_end:val_end]
    val_targets = {k: v[train_end:val_end] for k, v in targets.items()}
    val_asset_ids = asset_ids[train_end:val_end]
    
    test_features = features[val_end:]
    test_targets = {k: v[val_end:] for k, v in targets.items()}
    test_asset_ids = asset_ids[val_end:]
    
    # Create datasets
    train_dataset = CryptoDataset(train_features, train_targets, train_asset_ids)
    val_dataset = CryptoDataset(val_features, val_targets, val_asset_ids)
    test_dataset = CryptoDataset(test_features, test_targets, test_asset_ids)
    
    # Create data loaders
    train_loader = data.DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=config['data'].get('num_workers', 4),
        pin_memory=config['data'].get('pin_memory', True)
    )
    
    val_loader = data.DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['data'].get('num_workers', 4),
        pin_memory=config['data'].get('pin_memory', True)
    )
    
    test_loader = data.DataLoader(
        test_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['data'].get('num_workers', 4),
        pin_memory=config['data'].get('pin_memory', True)
    )
    
    return train_loader, val_loader, test_loader


class CryptoDataset(data.Dataset):
    """Dataset class for cryptocurrency data."""
    
    def __init__(self, features: np.ndarray, targets: Dict[str, np.ndarray], asset_ids: np.ndarray):
        self.features = torch.FloatTensor(features)
        self.targets = {k: torch.FloatTensor(v) for k, v in targets.items()}
        self.asset_ids = torch.LongTensor(asset_ids)
        
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return (
            self.features[idx],
            {k: v[idx] for k, v in self.targets.items()},
            self.asset_ids[idx]
        )


def prepare_targets(df: pd.DataFrame, forecast_horizon: int = 288) -> Dict[str, np.ndarray]:
    """Prepare target variables for training."""
    targets = {}
    
    # Calculate returns
    returns = df['close'].pct_change().dropna()
    
    # Rolling statistics for targets
    for window in [7, 14, 30]:
        # Volatility
        targets[f'volatility_{window}'] = returns.rolling(window=window).std().values
        
        # Skewness
        targets[f'skewness_{window}'] = returns.rolling(window=window).skew().values
        
        # Kurtosis
        targets[f'kurtosis_{window}'] = returns.rolling(window=window).kurt().values
    
    # Autocorrelation
    for lag in [1, 5, 10]:
        targets[f'autocorr_{lag}'] = returns.rolling(window=50).apply(
            lambda x: x.autocorr(lag=lag) if len(x) > lag else np.nan
        ).values
    
    # Conditional mean (simple moving average)
    targets['conditional_mean'] = returns.rolling(window=20).mean().values
    
    # Jump intensity (simplified - based on large returns)
    jump_threshold = returns.rolling(window=100).std() * 3
    targets['jump_intensity'] = (abs(returns) > jump_threshold).rolling(window=20).mean().values
    
    # Forward fill missing values
    for key in targets:
        targets[key] = pd.Series(targets[key]).fillna(method='ffill').fillna(0).values
    
    # Create forecast horizon targets (simplified - using current values)
    for key in list(targets.keys()):
        if key not in ['volatility_7', 'skewness_7', 'kurtosis_7', 'conditional_mean', 'autocorr_1', 'jump_intensity']:
            continue
            
        # Expand to forecast horizon
        expanded_target = np.zeros((len(targets[key]), forecast_horizon))
        for i in range(len(targets[key])):
            expanded_target[i, :] = targets[key][i]
        
        targets[key] = expanded_target
    
    return targets


def main():
    parser = argparse.ArgumentParser(description='Train cryptocurrency prediction model')
    parser.add_argument('--asset', type=str, required=True, 
                       choices=['bitcoin', 'ethereum', 'solana', 'gold'],
                       help='Asset to train on')
    parser.add_argument('--config', type=str, default='config/model_config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--data-dir', type=str, default='training_data',
                       help='Directory containing training data')
    parser.add_argument('--output-dir', type=str, default='models_saved',
                       help='Directory to save trained models')
    parser.add_argument('--max-epochs', type=int, default=100,
                       help='Maximum number of training epochs')
    parser.add_argument('--batch-size', type=int, default=64,
                       help='Training batch size')
    parser.add_argument('--learning-rate', type=float, default=0.001,
                       help='Learning rate')
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging()
    logger.info(f"Starting training for asset: {args.asset}")
    
    # Load configuration
    config = load_config(args.config)
    
    # Override config with command line arguments
    config['training']['max_epochs'] = args.max_epochs
    config['training']['batch_size'] = args.batch_size
    config['training']['learning_rate'] = args.learning_rate
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Load data
    logger.info("Loading training data...")
    df = load_data(args.asset, args.data_dir)
    logger.info(f"Loaded {len(df)} data points")
    
    # Feature engineering
    logger.info("Processing features...")
    feature_processor = FeatureProcessor(config.get('feature_engineering', {}))
    processed_df = feature_processor.process_data(df)
    
    # Prepare features and targets
    feature_cols = [col for col in processed_df.columns if col not in ['timestamp']]
    features = processed_df[feature_cols].values
    
    # Remove rows with NaN values
    valid_mask = ~np.isnan(features).any(axis=1)
    features = features[valid_mask]
    
    logger.info(f"Feature matrix shape: {features.shape}")
    
    # Prepare targets
    logger.info("Preparing targets...")
    targets = prepare_targets(df.iloc[valid_mask], config['model']['forecast_horizon'])
    
    # Create asset IDs (0 for single asset training)
    asset_ids = np.zeros(len(features), dtype=int)
    
    # Create data loaders
    logger.info("Creating data loaders...")
    train_loader, val_loader, test_loader = create_data_loaders(
        features, targets, asset_ids, config
    )
    
    # Initialize model
    logger.info("Initializing model...")
    model = DistributionPredictor(
        input_size=features.shape[1],
        hidden_size=config['model']['hidden_size'],
        num_layers=config['model']['num_layers'],
        num_heads=config['model']['num_heads'],
        dropout=config['model']['dropout'],
        forecast_horizon=config['model']['forecast_horizon'],
        architecture=config['model']['architecture'],
        learning_rate=config['training']['learning_rate'],
        loss_weights=config['loss_weights']
    )
    
    # Initialize trainer
    logger.info("Initializing trainer...")
    trainer = AdvancedTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        config=config
    )
    
    # Train model
    logger.info("Starting training...")
    trainer.fit(max_epochs=config['training']['max_epochs'])
    
    # Test model
    logger.info("Running final evaluation...")
    test_results = trainer.test()
    
    # Save final model
    model_path = output_dir / f"{args.asset}_final_model.ckpt"
    trainer.save_checkpoint(str(model_path))
    logger.info(f"Model saved to {model_path}")
    
    # Save training configuration
    config_path = output_dir / f"{args.asset}_training_config.yaml"
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    logger.info("Training completed successfully!")


if __name__ == "__main__":
    main() 