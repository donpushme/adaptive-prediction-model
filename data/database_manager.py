import pymongo
from pymongo import MongoClient
from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
import json


class DatabaseManager:
    """MongoDB manager for storing cryptocurrency predictions and metadata."""
    
    def __init__(self, connection_string: str, database_name: str = "crypto_predictions"):
        self.client = MongoClient(connection_string)
        self.db = self.client[database_name]
        self.logger = logging.getLogger(__name__)
        
        # Collections
        self.predictions = self.db.predictions
        self.metadata = self.db.metadata
        self.performance = self.db.performance
        self.features = self.db.features
        
        # Create indexes for time-series queries
        self._create_indexes()
        
    def _create_indexes(self):
        """Create database indexes for optimal query performance."""
        # Time-series indexes
        self.predictions.create_index([("timestamp", pymongo.ASCENDING)])
        self.predictions.create_index([("asset", pymongo.ASCENDING), ("timestamp", pymongo.ASCENDING)])
        
        # Performance indexes
        self.performance.create_index([("timestamp", pymongo.ASCENDING)])
        self.performance.create_index([("asset", pymongo.ASCENDING), ("timestamp", pymongo.ASCENDING)])
        
        # Metadata indexes
        self.metadata.create_index([("model_version", pymongo.ASCENDING)])
        self.metadata.create_index([("asset", pymongo.ASCENDING)])
        
    def store_predictions(
        self, 
        asset: str,
        timestamp: datetime,
        predictions: Dict[str, np.ndarray],
        confidence: Optional[float] = None,
        model_version: Optional[str] = None
    ):
        """Store model predictions in database."""
        try:
            # Convert numpy arrays to lists for JSON serialization
            pred_data = {}
            for key, value in predictions.items():
                if isinstance(value, np.ndarray):
                    pred_data[key] = value.tolist()
                else:
                    pred_data[key] = value
            
            document = {
                "asset": asset,
                "timestamp": timestamp,
                "predictions": pred_data,
                "confidence": confidence,
                "model_version": model_version,
                "created_at": datetime.utcnow()
            }
            
            # Insert with upsert to avoid duplicates
            self.predictions.update_one(
                {"asset": asset, "timestamp": timestamp},
                {"$set": document},
                upsert=True
            )
            
            self.logger.info(f"Stored predictions for {asset} at {timestamp}")
            
        except Exception as e:
            self.logger.error(f"Error storing predictions: {e}")
            raise
    
    def get_predictions(
        self, 
        asset: str, 
        start_time: datetime, 
        end_time: datetime
    ) -> List[Dict]:
        """Retrieve predictions for a specific asset and time range."""
        try:
            cursor = self.predictions.find({
                "asset": asset,
                "timestamp": {
                    "$gte": start_time,
                    "$lte": end_time
                }
            }).sort("timestamp", pymongo.ASCENDING)
            
            return list(cursor)
            
        except Exception as e:
            self.logger.error(f"Error retrieving predictions: {e}")
            raise
    
    def get_latest_predictions(self, asset: str) -> Optional[Dict]:
        """Get the most recent predictions for an asset."""
        try:
            latest = self.predictions.find_one(
                {"asset": asset},
                sort=[("timestamp", pymongo.DESCENDING)]
            )
            return latest
            
        except Exception as e:
            self.logger.error(f"Error retrieving latest predictions: {e}")
            raise
    
    def store_performance_metrics(
        self,
        asset: str,
        timestamp: datetime,
        metrics: Dict[str, float],
        model_version: Optional[str] = None
    ):
        """Store model performance metrics."""
        try:
            document = {
                "asset": asset,
                "timestamp": timestamp,
                "metrics": metrics,
                "model_version": model_version,
                "created_at": datetime.utcnow()
            }
            
            self.performance.insert_one(document)
            self.logger.info(f"Stored performance metrics for {asset}")
            
        except Exception as e:
            self.logger.error(f"Error storing performance metrics: {e}")
            raise
    
    def get_performance_history(
        self, 
        asset: str, 
        start_time: datetime, 
        end_time: datetime
    ) -> pd.DataFrame:
        """Get performance history as DataFrame."""
        try:
            cursor = self.performance.find({
                "asset": asset,
                "timestamp": {
                    "$gte": start_time,
                    "$lte": end_time
                }
            }).sort("timestamp", pymongo.ASCENDING)
            
            data = list(cursor)
            if not data:
                return pd.DataFrame()
            
            # Convert to DataFrame
            df = pd.DataFrame(data)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            return df
            
        except Exception as e:
            self.logger.error(f"Error retrieving performance history: {e}")
            raise
    
    def store_model_metadata(
        self,
        model_version: str,
        asset: str,
        metadata: Dict[str, Any]
    ):
        """Store model metadata and configuration."""
        try:
            document = {
                "model_version": model_version,
                "asset": asset,
                "metadata": metadata,
                "created_at": datetime.utcnow(),
                "updated_at": datetime.utcnow()
            }
            
            self.metadata.update_one(
                {"model_version": model_version, "asset": asset},
                {"$set": document},
                upsert=True
            )
            
            self.logger.info(f"Stored metadata for model {model_version}")
            
        except Exception as e:
            self.logger.error(f"Error storing model metadata: {e}")
            raise
    
    def get_model_metadata(self, model_version: str, asset: str) -> Optional[Dict]:
        """Retrieve model metadata."""
        try:
            metadata = self.metadata.find_one({
                "model_version": model_version,
                "asset": asset
            })
            return metadata
            
        except Exception as e:
            self.logger.error(f"Error retrieving model metadata: {e}")
            raise
    
    def store_feature_data(
        self,
        asset: str,
        timestamp: datetime,
        features: Dict[str, float]
    ):
        """Store feature data for analysis."""
        try:
            document = {
                "asset": asset,
                "timestamp": timestamp,
                "features": features,
                "created_at": datetime.utcnow()
            }
            
            self.features.insert_one(document)
            
        except Exception as e:
            self.logger.error(f"Error storing feature data: {e}")
            raise
    
    def get_feature_data(
        self, 
        asset: str, 
        start_time: datetime, 
        end_time: datetime
    ) -> pd.DataFrame:
        """Get feature data as DataFrame."""
        try:
            cursor = self.features.find({
                "asset": asset,
                "timestamp": {
                    "$gte": start_time,
                    "$lte": end_time
                }
            }).sort("timestamp", pymongo.ASCENDING)
            
            data = list(cursor)
            if not data:
                return pd.DataFrame()
            
            df = pd.DataFrame(data)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            return df
            
        except Exception as e:
            self.logger.error(f"Error retrieving feature data: {e}")
            raise
    
    def get_prediction_summary(self, asset: str, hours: int = 24) -> Dict[str, Any]:
        """Get summary of recent predictions."""
        try:
            end_time = datetime.utcnow()
            start_time = end_time - timedelta(hours=hours)
            
            predictions = self.get_predictions(asset, start_time, end_time)
            
            if not predictions:
                return {"error": "No predictions found"}
            
            # Calculate summary statistics
            summary = {
                "asset": asset,
                "time_range": f"{start_time} to {end_time}",
                "total_predictions": len(predictions),
                "latest_prediction": predictions[-1]["timestamp"],
                "avg_confidence": np.mean([p.get("confidence", 0) for p in predictions]),
                "model_versions": list(set(p.get("model_version") for p in predictions if p.get("model_version")))
            }
            
            return summary
            
        except Exception as e:
            self.logger.error(f"Error generating prediction summary: {e}")
            raise
    
    def cleanup_old_data(self, days: int = 30):
        """Clean up old data to manage storage."""
        try:
            cutoff_date = datetime.utcnow() - timedelta(days=days)
            
            # Delete old predictions
            result = self.predictions.delete_many({
                "timestamp": {"$lt": cutoff_date}
            })
            self.logger.info(f"Deleted {result.deleted_count} old predictions")
            
            # Delete old performance data
            result = self.performance.delete_many({
                "timestamp": {"$lt": cutoff_date}
            })
            self.logger.info(f"Deleted {result.deleted_count} old performance records")
            
            # Delete old feature data
            result = self.features.delete_many({
                "timestamp": {"$lt": cutoff_date}
            })
            self.logger.info(f"Deleted {result.deleted_count} old feature records")
            
        except Exception as e:
            self.logger.error(f"Error cleaning up old data: {e}")
            raise
    
    def get_database_stats(self) -> Dict[str, Any]:
        """Get database statistics."""
        try:
            stats = {
                "predictions_count": self.predictions.count_documents({}),
                "performance_count": self.performance.count_documents({}),
                "metadata_count": self.metadata.count_documents({}),
                "features_count": self.features.count_documents({}),
                "database_size": self.db.command("dbStats")["dataSize"],
                "collections": list(self.db.list_collection_names())
            }
            
            return stats
            
        except Exception as e:
            self.logger.error(f"Error getting database stats: {e}")
            raise
    
    def close(self):
        """Close database connection."""
        self.client.close()
        self.logger.info("Database connection closed") 