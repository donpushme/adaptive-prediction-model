#!/usr/bin/env python3
"""
Setup and test MongoDB connection for the cryptocurrency prediction system.
"""

import argparse
import sys
from pathlib import Path
import logging
import yaml
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError
import os
from dotenv import load_dotenv

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from data.database_manager import DatabaseManager


def setup_logging():
    """Setup logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)


def load_database_config(config_path: str = "config/database_config.yaml"):
    """Load database configuration from YAML file."""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config['database']
    except FileNotFoundError:
        print(f"Database config file not found: {config_path}")
        return None
    except Exception as e:
        print(f"Error loading database config: {e}")
        return None


def test_connection(connection_string: str, database_name: str = "crypto_predictions"):
    """Test MongoDB connection."""
    try:
        # Test basic connection
        client = MongoClient(connection_string, serverSelectionTimeoutMS=5000)
        client.admin.command('ping')
        print("✅ MongoDB connection successful!")
        
        # Test database access
        db = client[database_name]
        collections = db.list_collection_names()
        print(f"✅ Database '{database_name}' accessible")
        print(f"   Existing collections: {collections}")
        
        # Test write operation
        test_collection = db.test_connection
        test_doc = {"test": True, "timestamp": "2024-01-01"}
        result = test_collection.insert_one(test_doc)
        print(f"✅ Write test successful (inserted ID: {result.inserted_id})")
        
        # Clean up test data
        test_collection.delete_one({"_id": result.inserted_id})
        print("✅ Read/delete test successful")
        
        client.close()
        return True
        
    except ConnectionFailure:
        print("❌ MongoDB connection failed - server not reachable")
        return False
    except ServerSelectionTimeoutError:
        print("❌ MongoDB connection timeout - check server status")
        return False
    except Exception as e:
        print(f"❌ MongoDB connection error: {e}")
        return False


def setup_database(connection_string: str, database_name: str = "crypto_predictions"):
    """Setup database with required collections and indexes."""
    try:
        # Initialize database manager
        db_manager = DatabaseManager(connection_string, database_name)
        
        # Test database operations
        print("Testing database operations...")
        
        # Test storing predictions
        test_predictions = {
            "volatility": [0.02, 0.025, 0.03],
            "skewness": [-0.1, 0.0, 0.1],
            "kurtosis": [3.5, 4.0, 4.5],
            "conditional_mean": [0.001, 0.002, 0.003],
            "autocorrelation": [0.1, 0.2, 0.3],
            "jump_intensity": [0.01, 0.02, 0.03]
        }
        
        db_manager.store_predictions(
            asset="test_bitcoin",
            timestamp="2024-01-01T00:00:00",
            predictions=test_predictions,
            confidence=0.85,
            model_version="test_v1.0"
        )
        print("✅ Prediction storage test successful")
        
        # Test retrieving predictions
        predictions = db_manager.get_predictions(
            asset="test_bitcoin",
            start_time="2024-01-01T00:00:00",
            end_time="2024-01-02T00:00:00"
        )
        print(f"✅ Prediction retrieval test successful ({len(predictions)} records)")
        
        # Test performance metrics storage
        test_metrics = {
            "crps_5min": 45.2,
            "crps_30min": 120.5,
            "crps_3hour": 350.2,
            "crps_24hour": 850.3,
            "total_crps": 1366.2
        }
        
        db_manager.store_performance_metrics(
            asset="test_bitcoin",
            timestamp="2024-01-01T00:00:00",
            metrics=test_metrics,
            model_version="test_v1.0"
        )
        print("✅ Performance metrics storage test successful")
        
        # Test database statistics
        stats = db_manager.get_database_stats()
        print("✅ Database statistics:")
        for key, value in stats.items():
            print(f"   {key}: {value}")
        
        # Clean up test data
        db_manager.predictions.delete_many({"asset": "test_bitcoin"})
        db_manager.performance.delete_many({"asset": "test_bitcoin"})
        print("✅ Test data cleanup successful")
        
        db_manager.close()
        return True
        
    except Exception as e:
        print(f"❌ Database setup error: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description='Setup and test MongoDB connection')
    parser.add_argument('--connection-string', type=str, default=None,
                       help='MongoDB connection string')
    parser.add_argument('--database-name', type=str, default='crypto_predictions',
                       help='Database name')
    parser.add_argument('--config-file', type=str, default='config/database_config.yaml',
                       help='Database configuration file')
    parser.add_argument('--test-only', action='store_true',
                       help='Only test connection, do not setup database')
    parser.add_argument('--setup-only', action='store_true',
                       help='Only setup database, skip connection test')
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging()
    
    # Load environment variables
    load_dotenv()
    
    # Get connection string
    connection_string = args.connection_string
    
    if not connection_string:
        # Try environment variable
        connection_string = os.getenv('MONGODB_CONNECTION_STRING')
    
    if not connection_string:
        # Try config file
        config = load_database_config(args.config_file)
        if config:
            connection_string = config['connection_string']
            database_name = config.get('database_name', args.database_name)
        else:
            # Default connection string
            connection_string = "mongodb://localhost:27017/crypto_predictions"
            database_name = args.database_name
    else:
        database_name = args.database_name
    
    print(f"Using connection string: {connection_string}")
    print(f"Database name: {database_name}")
    
    # Test connection
    if not args.setup_only:
        print("\n=== Testing MongoDB Connection ===")
        if not test_connection(connection_string, database_name):
            print("❌ Connection test failed. Please check your MongoDB setup.")
            sys.exit(1)
    
    # Setup database
    if not args.test_only:
        print("\n=== Setting up Database ===")
        if not setup_database(connection_string, database_name):
            print("❌ Database setup failed.")
            sys.exit(1)
    
    print("\n✅ MongoDB setup completed successfully!")
    print("\nYou can now use the database with the following connection string:")
    print(f"   {connection_string}")
    print("\nTo use in scripts:")
    print(f"   python scripts/predict_realtime.py --asset bitcoin --model-path models_saved/bitcoin_final_model.ckpt --save-to-db --db-connection '{connection_string}'")


if __name__ == "__main__":
    main() 