#!/usr/bin/env python3
"""
Real-time prediction script for cryptocurrency and gold price prediction model.
"""

import argparse
import torch
import numpy as np
import pandas as pd
from pathlib import Path
import logging
import sys
import yaml
from datetime import datetime, timedelta
import json
from typing import Dict

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from models.distribution_predictor import DistributionPredictor
from data.feature_processor import FeatureProcessor
from data.database_manager import DatabaseManager
from utils.config import load_config


def setup_logging():
    """Setup logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/prediction.log'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)


def load_latest_data(asset: str, data_dir: str = "training_data", hours: int = 24) -> pd.DataFrame:
    """Load the latest data for real-time prediction."""
    data_path = Path(data_dir) / f"{asset}_5min.csv"
    
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    df = pd.read_csv(data_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    # Get latest data
    cutoff_time = datetime.now() - timedelta(hours=hours)
    df = df[df['timestamp'] >= cutoff_time]
    
    return df


def prepare_features_for_prediction(
    df: pd.DataFrame, 
    feature_processor: FeatureProcessor,
    sequence_length: int = 288
) -> torch.Tensor:
    """Prepare features for real-time prediction."""
    # Process features
    processed_df = feature_processor.process_data(df)
    
    # Get feature columns
    feature_cols = [col for col in processed_df.columns if col not in ['timestamp']]
    features = processed_df[feature_cols].values
    
    # Remove rows with NaN values
    valid_mask = ~np.isnan(features).any(axis=1)
    features = features[valid_mask]
    
    # Get the last sequence_length samples
    if len(features) >= sequence_length:
        features = features[-sequence_length:]
    else:
        # Pad with the first available features if not enough data
        padding = np.tile(features[0], (sequence_length - len(features), 1))
        features = np.vstack([padding, features])
    
    # Convert to tensor
    features_tensor = torch.FloatTensor(features).unsqueeze(0)  # Add batch dimension
    
    return features_tensor


def generate_monte_carlo_simulations(
    predictions: Dict[str, torch.Tensor],
    current_price: float,
    num_simulations: int = 100,
    simulation_steps: int = 288
) -> np.ndarray:
    """Generate Monte Carlo price simulations."""
    device = next(iter(predictions.values())).device
    
    # Extract distribution parameters
    volatility = predictions['volatility'].squeeze().cpu().numpy()
    skewness = predictions['skewness'].squeeze().cpu().numpy()
    kurtosis = predictions['kurtosis'].squeeze().cpu().numpy()
    conditional_mean = predictions['conditional_mean'].squeeze().cpu().numpy()
    autocorrelation = predictions['autocorrelation'].squeeze().cpu().numpy()
    jump_intensity = predictions['jump_intensity'].squeeze().cpu().numpy()
    
    # Initialize simulations
    simulations = np.zeros((num_simulations, simulation_steps))
    simulations[:, 0] = current_price
    
    # Generate simulations step by step
    for t in range(1, simulation_steps):
        # Get parameters for current step
        vol_t = volatility[t-1]
        skew_t = skewness[t-1]
        kurt_t = kurtosis[t-1]
        mean_t = conditional_mean[t-1]
        autocorr_t = autocorrelation[t-1]
        jump_t = jump_intensity[t-1]
        
        # Generate random innovations
        innovations = np.random.randn(num_simulations)
        
        # Apply autocorrelation
        if t > 1:
            prev_returns = (simulations[:, t-1] - simulations[:, t-2]) / simulations[:, t-2]
            innovations = autocorr_t * prev_returns + np.sqrt(1 - autocorr_t**2) * innovations
        
        # Apply skewness and kurtosis adjustments (Cornish-Fisher expansion)
        innovations = apply_skewness_kurtosis(innovations, skew_t, kurt_t)
        
        # Apply volatility scaling
        innovations = innovations * vol_t / 10000  # Convert to percentage
        
        # Add conditional mean
        returns = mean_t + innovations
        
        # Apply jump process
        jump_mask = np.random.rand(num_simulations) < jump_t
        jump_size = np.random.randn(num_simulations) * vol_t * 2
        returns = returns + jump_mask * jump_size / 10000
        
        # Update prices
        simulations[:, t] = simulations[:, t-1] * (1 + returns)
    
    return simulations


def apply_skewness_kurtosis(innovations: np.ndarray, skewness: float, kurtosis: float) -> np.ndarray:
    """Apply skewness and kurtosis adjustments using Cornish-Fisher expansion."""
    # Standardize innovations
    z = (innovations - np.mean(innovations)) / (np.std(innovations) + 1e-8)
    
    # Cornish-Fisher expansion
    gamma1 = skewness
    gamma2 = kurtosis - 3  # Excess kurtosis
    
    # Apply transformation
    transformed = z + (gamma1 * (z**2 - 1)) / 6 + (gamma2 * (z**3 - 3*z)) / 24
    
    return transformed


def format_predictions_for_output(
    predictions: Dict[str, torch.Tensor],
    simulations: np.ndarray,
    confidence: torch.Tensor
) -> Dict:
    """Format predictions for output."""
    output = {}
    
    # Distribution parameters
    for key, value in predictions.items():
        if key in ['volatility', 'skewness', 'kurtosis', 'conditional_mean', 'autocorrelation', 'jump_intensity']:
            output[key] = value.squeeze().cpu().numpy().tolist()
    
    # Confidence scores
    output['confidence'] = confidence.squeeze().cpu().numpy().tolist()
    
    # Monte Carlo simulations
    output['simulations'] = simulations.tolist()
    
    # Summary statistics
    output['summary'] = {
        'mean_price_path': np.mean(simulations, axis=0).tolist(),
        'std_price_path': np.std(simulations, axis=0).tolist(),
        'percentile_5': np.percentile(simulations, 5, axis=0).tolist(),
        'percentile_95': np.percentile(simulations, 95, axis=0).tolist(),
        'final_price_mean': float(np.mean(simulations[:, -1])),
        'final_price_std': float(np.std(simulations[:, -1]))
    }
    
    return output


def main():
    parser = argparse.ArgumentParser(description='Real-time cryptocurrency prediction')
    parser.add_argument('--asset', type=str, required=True,
                       choices=['bitcoin', 'ethereum', 'solana', 'gold'],
                       help='Asset to predict')
    parser.add_argument('--model-path', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--config', type=str, default='config/model_config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--data-dir', type=str, default='training_data',
                       help='Directory containing data')
    parser.add_argument('--output-file', type=str, default=None,
                       help='Output file for predictions (JSON)')
    parser.add_argument('--num-simulations', type=int, default=100,
                       help='Number of Monte Carlo simulations')
    parser.add_argument('--save-to-db', action='store_true',
                       help='Save predictions to database')
    parser.add_argument('--db-connection', type=str, default=None,
                       help='MongoDB connection string')
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging()
    logger.info(f"Starting real-time prediction for {args.asset}")
    
    # Load configuration
    config = load_config(args.config)
    
    # Load model
    logger.info("Loading model...")
    model = DistributionPredictor.load_from_checkpoint(
        args.model_path,
        input_size=config['model']['hidden_size'],  # This will be overridden
        hidden_size=config['model']['hidden_size'],
        num_layers=config['model']['num_layers'],
        num_heads=config['model']['num_heads'],
        dropout=config['model']['dropout'],
        forecast_horizon=config['model']['forecast_horizon'],
        architecture=config['model']['architecture']
    )
    model.eval()
    
    # Load data
    logger.info("Loading latest data...")
    df = load_latest_data(args.asset, args.data_dir)
    
    # Initialize feature processor
    feature_processor = FeatureProcessor(config.get('feature_engineering', {}))
    
    # Prepare features
    logger.info("Preparing features...")
    features = prepare_features_for_prediction(
        df, feature_processor, config['data']['sequence_length']
    )
    
    # Get current price
    current_price = df['close'].iloc[-1]
    logger.info(f"Current {args.asset} price: ${current_price:.2f}")
    
    # Make prediction
    logger.info("Making prediction...")
    with torch.no_grad():
        predictions = model.predict_distribution_parameters(features)
    
    # Generate Monte Carlo simulations
    logger.info("Generating Monte Carlo simulations...")
    simulations = generate_monte_carlo_simulations(
        predictions, current_price, args.num_simulations, config['model']['forecast_horizon']
    )
    
    # Format output
    output = format_predictions_for_output(
        predictions, simulations, predictions.get('confidence', torch.tensor(0.5))
    )
    
    # Add metadata
    output['metadata'] = {
        'asset': args.asset,
        'timestamp': datetime.now().isoformat(),
        'current_price': current_price,
        'model_version': 'v1.0',
        'num_simulations': args.num_simulations,
        'forecast_horizon': config['model']['forecast_horizon']
    }
    
    # Save to file if specified
    if args.output_file:
        with open(args.output_file, 'w') as f:
            json.dump(output, f, indent=2)
        logger.info(f"Predictions saved to {args.output_file}")
    
    # Save to database if specified
    if args.save_to_db and args.db_connection:
        logger.info("Saving to database...")
        db_manager = DatabaseManager(args.db_connection)
        db_manager.store_predictions(
            asset=args.asset,
            timestamp=datetime.now(),
            predictions={k: np.array(v) for k, v in output.items() if k not in ['metadata', 'summary']},
            confidence=np.mean(output['confidence']),
            model_version='v1.0'
        )
        db_manager.close()
    
    # Print summary
    print(f"\n=== {args.asset.upper()} PREDICTION SUMMARY ===")
    print(f"Current Price: ${current_price:.2f}")
    print(f"Predicted Final Price: ${output['summary']['final_price_mean']:.2f} ± ${output['summary']['final_price_std']:.2f}")
    print(f"Confidence: {np.mean(output['confidence']):.3f}")
    print(f"Simulations: {args.num_simulations}")
    print(f"Forecast Horizon: {config['model']['forecast_horizon']} steps (24 hours)")
    
    logger.info("Prediction completed successfully!")


if __name__ == "__main__":
    main() 