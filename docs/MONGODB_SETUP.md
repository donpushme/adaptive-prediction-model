# MongoDB Setup Guide for Cryptocurrency Prediction System

This guide explains how to set up and configure MongoDB for the cryptocurrency prediction system.

## Quick Start

### 1. Install MongoDB

#### Option A: Local Installation
```bash
# Ubuntu/Debian
sudo apt update
sudo apt install mongodb

# macOS (using Homebrew)
brew tap mongodb/brew
brew install mongodb-community

# Start MongoDB service
sudo systemctl start mongodb  # Linux
brew services start mongodb-community  # macOS
```

#### Option B: Docker
```bash
# Pull and run MongoDB container
docker run -d --name mongodb -p 27017:27017 mongo:latest

# Or with persistent storage
docker run -d --name mongodb -p 27017:27017 -v mongodb_data:/data/db mongo:latest
```

#### Option C: MongoDB Atlas (Cloud)
1. Go to [MongoDB Atlas](https://www.mongodb.com/atlas)
2. Create a free cluster
3. Get your connection string

### 2. Test Connection

```bash
# Test MongoDB connection
python scripts/setup_database.py --test-only

# Setup database with indexes
python scripts/setup_database.py
```

## Connection String Formats

### Local MongoDB
```
mongodb://localhost:27017/crypto_predictions
```

### MongoDB with Authentication
```
mongodb://username:password@localhost:27017/crypto_predictions
```

### MongoDB Atlas (Cloud)
```
mongodb+srv://username:password@cluster.mongodb.net/crypto_predictions
```

### Docker MongoDB
```
mongodb://mongo:27017/crypto_predictions
```

## Configuration Methods

### Method 1: Environment Variable
Create a `.env` file in the project root:
```bash
# .env
MONGODB_CONNECTION_STRING=mongodb://localhost:27017/crypto_predictions
```

### Method 2: Configuration File
Edit `config/database_config.yaml`:
```yaml
database:
  connection_string: "mongodb://localhost:27017/crypto_predictions"
  database_name: "crypto_predictions"
```

### Method 3: Command Line
```bash
python scripts/setup_database.py --connection-string "mongodb://localhost:27017/crypto_predictions"
```

## Using MongoDB with Scripts

### Real-time Prediction with Database Storage
```bash
python scripts/predict_realtime.py \
  --asset bitcoin \
  --model-path models_saved/bitcoin_final_model.ckpt \
  --save-to-db \
  --db-connection "mongodb://localhost:27017/crypto_predictions"
```

### Using Environment Variable
```bash
export MONGODB_CONNECTION_STRING="mongodb://localhost:27017/crypto_predictions"
python scripts/predict_realtime.py --asset bitcoin --model-path models_saved/bitcoin_final_model.ckpt --save-to-db
```

## Database Collections

The system creates the following collections:

- **predictions**: Model predictions with timestamps
- **metadata**: Model configuration and version information
- **performance**: Training and evaluation metrics
- **features**: Feature data for analysis

## Indexes

The system automatically creates indexes for optimal performance:

```javascript
// Time-series indexes
db.predictions.createIndex({"timestamp": 1})
db.predictions.createIndex({"asset": 1, "timestamp": 1})

// Performance indexes
db.performance.createIndex({"timestamp": 1})
db.performance.createIndex({"asset": 1, "timestamp": 1})

// Metadata indexes
db.metadata.createIndex({"model_version": 1})
db.metadata.createIndex({"asset": 1})
```

## Troubleshooting

### Connection Issues

#### 1. MongoDB Not Running
```bash
# Check MongoDB status
sudo systemctl status mongodb

# Start MongoDB
sudo systemctl start mongodb
```

#### 2. Port Already in Use
```bash
# Check what's using port 27017
sudo lsof -i :27017

# Kill process if needed
sudo kill -9 <PID>
```

#### 3. Authentication Issues
```bash
# Create user in MongoDB
mongo
use crypto_predictions
db.createUser({
  user: "crypto_user",
  pwd: "your_password",
  roles: ["readWrite"]
})
```

### Performance Issues

#### 1. Slow Queries
```bash
# Check query performance
db.predictions.find().explain("executionStats")
```

#### 2. Large Data Sets
```bash
# Enable compression
db.adminCommand({setParameter: 1, wiredTigerConcurrentReadTransactions: 128})
```

## Monitoring

### Database Statistics
```bash
# Get database stats
python -c "
from data.database_manager import DatabaseManager
db = DatabaseManager('mongodb://localhost:27017/crypto_predictions')
print(db.get_database_stats())
db.close()
"
```

### Collection Statistics
```bash
# Connect to MongoDB shell
mongo crypto_predictions

# Check collection sizes
db.predictions.stats()
db.performance.stats()
```

## Backup and Restore

### Backup Database
```bash
# Create backup
mongodump --db crypto_predictions --out ./backup

# Compress backup
tar -czf crypto_predictions_backup.tar.gz ./backup
```

### Restore Database
```bash
# Restore from backup
mongorestore --db crypto_predictions ./backup/crypto_predictions
```

## Security Best Practices

### 1. Enable Authentication
```bash
# Edit MongoDB config
sudo nano /etc/mongod.conf

# Add authentication
security:
  authorization: enabled
```

### 2. Network Security
```bash
# Bind to localhost only
net:
  bindIp: 127.0.0.1
  port: 27017
```

### 3. SSL/TLS (for production)
```bash
# Enable SSL
net:
  ssl:
    mode: requireSSL
    PEMKeyFile: /path/to/mongodb.pem
```

## Production Deployment

### 1. Replica Set Setup
```bash
# Initialize replica set
rs.initiate({
  _id: "crypto_rs",
  members: [
    {_id: 0, host: "localhost:27017"},
    {_id: 1, host: "localhost:27018"},
    {_id: 2, host: "localhost:27019"}
  ]
})
```

### 2. Connection String for Replica Set
```
mongodb://localhost:27017,localhost:27018,localhost:27019/crypto_predictions?replicaSet=crypto_rs
```

### 3. Monitoring
```bash
# Install MongoDB monitoring tools
pip install pymongo[monitoring]

# Enable monitoring in connection
client = MongoClient(
    "mongodb://localhost:27017/crypto_predictions",
    serverSelectionTimeoutMS=5000,
    monitor=True
)
```

## Example Usage

### Complete Setup Example
```bash
# 1. Install MongoDB
sudo apt install mongodb

# 2. Start MongoDB
sudo systemctl start mongodb

# 3. Test connection
python scripts/setup_database.py --test-only

# 4. Setup database
python scripts/setup_database.py

# 5. Use in prediction script
python scripts/predict_realtime.py \
  --asset bitcoin \
  --model-path models_saved/bitcoin_final_model.ckpt \
  --save-to-db \
  --db-connection "mongodb://localhost:27017/crypto_predictions"
```

This setup provides a robust, scalable database solution for storing and retrieving cryptocurrency prediction data with optimal performance and security. 