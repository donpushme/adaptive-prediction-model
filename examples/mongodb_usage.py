#!/usr/bin/env python3
"""
Example script showing how to use MongoDB with the cryptocurrency prediction system.
"""

import sys
from pathlib import Path
import numpy as np
from datetime import datetime, timedelta

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from data.database_manager import DatabaseManager


def example_mongodb_usage():
    """Example of using MongoDB with the prediction system."""
    
    # MongoDB connection string
    connection_string = "mongodb://localhost:27017/crypto_predictions"
    
    print("=== MongoDB Usage Example ===\n")
    
    try:
        # Initialize database manager
        print("1. Connecting to MongoDB...")
        db_manager = DatabaseManager(connection_string)
        print("✅ Connected successfully!\n")
        
        # Example 1: Store predictions
        print("2. Storing sample predictions...")
        sample_predictions = {
            'volatility': np.array([0.02, 0.025, 0.03]),
            'skewness': np.array([-0.1, 0.0, 0.1]),
            'kurtosis': np.array([3.5, 4.0, 4.5]),
            'conditional_mean': np.array([0.001, 0.002, 0.003]),
            'autocorrelation': np.array([0.1, 0.2, 0.3]),
            'jump_intensity': np.array([0.01, 0.02, 0.03])
        }
        
        db_manager.store_predictions(
            asset="bitcoin",
            timestamp=datetime.now(),
            predictions=sample_predictions,
            confidence=0.85,
            model_version="v1.0"
        )
        print("✅ Predictions stored!\n")
        
        # Example 2: Retrieve predictions
        print("3. Retrieving predictions...")
        end_time = datetime.now()
        start_time = end_time - timedelta(hours=1)
        
        predictions = db_manager.get_predictions(
            asset="bitcoin",
            start_time=start_time,
            end_time=end_time
        )
        print(f"✅ Retrieved {len(predictions)} predictions\n")
        
        # Example 3: Store performance metrics
        print("4. Storing performance metrics...")
        performance_metrics = {
            'crps_5min': 45.2,
            'crps_30min': 120.5,
            'crps_3hour': 350.2,
            'crps_24hour': 850.3,
            'total_crps': 1366.2,
            'volatility_mse': 0.001,
            'skewness_mse': 0.002,
            'kurtosis_mse': 0.003
        }
        
        db_manager.store_performance_metrics(
            asset="bitcoin",
            timestamp=datetime.now(),
            metrics=performance_metrics,
            model_version="v1.0"
        )
        print("✅ Performance metrics stored!\n")
        
        # Example 4: Get prediction summary
        print("5. Getting prediction summary...")
        summary = db_manager.get_prediction_summary("bitcoin", hours=24)
        print("✅ Prediction summary:")
        for key, value in summary.items():
            print(f"   {key}: {value}")
        print()
        
        # Example 5: Database statistics
        print("6. Database statistics...")
        stats = db_manager.get_database_stats()
        print("✅ Database stats:")
        for key, value in stats.items():
            print(f"   {key}: {value}")
        print()
        
        # Example 6: Store model metadata
        print("7. Storing model metadata...")
        metadata = {
            'architecture': 'lstm_attention',
            'hidden_size': 256,
            'num_layers': 4,
            'training_epochs': 100,
            'final_loss': 0.045,
            'feature_count': 75,
            'training_data_size': '6 months'
        }
        
        db_manager.store_model_metadata(
            model_version="v1.0",
            asset="bitcoin",
            metadata=metadata
        )
        print("✅ Model metadata stored!\n")
        
        # Example 7: Retrieve model metadata
        print("8. Retrieving model metadata...")
        retrieved_metadata = db_manager.get_model_metadata("v1.0", "bitcoin")
        if retrieved_metadata:
            print("✅ Model metadata:")
            for key, value in retrieved_metadata['metadata'].items():
                print(f"   {key}: {value}")
        print()
        
        # Clean up example data
        print("9. Cleaning up example data...")
        db_manager.predictions.delete_many({"asset": "bitcoin", "model_version": "v1.0"})
        db_manager.performance.delete_many({"asset": "bitcoin", "model_version": "v1.0"})
        db_manager.metadata.delete_many({"model_version": "v1.0", "asset": "bitcoin"})
        print("✅ Example data cleaned up!\n")
        
        # Close connection
        db_manager.close()
        print("✅ Database connection closed!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\nMake sure MongoDB is running:")
        print("  sudo systemctl start mongodb")
        print("\nOr test the connection:")
        print("  python scripts/setup_database.py --test-only")


def example_with_real_prediction():
    """Example using real prediction data."""
    
    print("\n=== Real Prediction Example ===\n")
    
    # This would be used after training a model
    connection_string = "mongodb://localhost:27017/crypto_predictions"
    
    try:
        db_manager = DatabaseManager(connection_string)
        
        # Simulate real prediction data (288 steps = 24 hours)
        forecast_horizon = 288
        
        real_predictions = {
            'volatility': np.random.gamma(2, 0.01, forecast_horizon),  # Positive values
            'skewness': np.tanh(np.random.normal(0, 0.5, forecast_horizon)),  # Bounded [-1, 1]
            'kurtosis': np.random.gamma(2, 1, forecast_horizon) + 3,  # > 3
            'conditional_mean': np.random.normal(0, 0.001, forecast_horizon),  # Any value
            'autocorrelation': np.tanh(np.random.normal(0, 0.3, forecast_horizon)),  # Bounded [-1, 1]
            'jump_intensity': np.random.beta(2, 20, forecast_horizon)  # Bounded [0, 1]
        }
        
        # Store with realistic metadata
        db_manager.store_predictions(
            asset="ethereum",
            timestamp=datetime.now(),
            predictions=real_predictions,
            confidence=0.78,
            model_version="v1.0"
        )
        
        print("✅ Real prediction data stored for Ethereum!")
        print(f"   Forecast horizon: {forecast_horizon} steps (24 hours)")
        print(f"   Volatility range: {real_predictions['volatility'].min():.4f} - {real_predictions['volatility'].max():.4f}")
        print(f"   Confidence: 0.78")
        
        # Clean up
        db_manager.predictions.delete_many({"asset": "ethereum", "model_version": "v1.0"})
        db_manager.close()
        
    except Exception as e:
        print(f"❌ Error in real prediction example: {e}")


if __name__ == "__main__":
    example_mongodb_usage()
    example_with_real_prediction()
    
    print("\n=== Usage Summary ===")
    print("To use MongoDB with the prediction system:")
    print("1. Ensure MongoDB is running")
    print("2. Use the connection string: mongodb://localhost:27017/crypto_predictions")
    print("3. Pass --save-to-db flag to prediction scripts")
    print("4. Or use DatabaseManager class directly in your code") 