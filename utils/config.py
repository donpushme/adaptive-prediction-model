import yaml
import json
from pathlib import Path
from typing import Dict, Any, Optional
import logging


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def save_config(config: Dict[str, Any], config_path: str):
    """
    Save configuration to YAML file.
    
    Args:
        config: Configuration dictionary
        config_path: Path to save configuration file
    """
    config_path = Path(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, indent=2)


def merge_configs(base_config: Dict[str, Any], override_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Merge two configuration dictionaries.
    
    Args:
        base_config: Base configuration
        override_config: Configuration to override base values
        
    Returns:
        Merged configuration
    """
    merged = base_config.copy()
    
    for key, value in override_config.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = value
    
    return merged


def validate_config(config: Dict[str, Any]) -> bool:
    """
    Validate configuration parameters.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        True if valid, raises ValueError if invalid
    """
    required_keys = [
        'model.hidden_size',
        'model.num_layers',
        'model.forecast_horizon',
        'training.batch_size',
        'training.learning_rate',
        'data.sequence_length'
    ]
    
    for key in required_keys:
        keys = key.split('.')
        current = config
        for k in keys:
            if k not in current:
                raise ValueError(f"Missing required configuration key: {key}")
            current = current[k]
    
    # Validate specific values
    if config['model']['hidden_size'] <= 0:
        raise ValueError("hidden_size must be positive")
    
    if config['model']['num_layers'] <= 0:
        raise ValueError("num_layers must be positive")
    
    if config['training']['batch_size'] <= 0:
        raise ValueError("batch_size must be positive")
    
    if config['training']['learning_rate'] <= 0:
        raise ValueError("learning_rate must be positive")
    
    return True


def get_default_config() -> Dict[str, Any]:
    """
    Get default configuration.
    
    Returns:
        Default configuration dictionary
    """
    return {
        'model': {
            'architecture': 'lstm_attention',
            'hidden_size': 256,
            'num_layers': 4,
            'num_heads': 8,
            'dropout': 0.2,
            'forecast_horizon': 288
        },
        'training': {
            'batch_size': 64,
            'learning_rate': 0.001,
            'weight_decay': 0.01,
            'max_epochs': 100,
            'early_stopping_patience': 10
        },
        'data': {
            'sequence_length': 288,
            'train_split': 0.7,
            'val_split': 0.15,
            'test_split': 0.15
        },
        'loss_weights': {
            'crps': 1.0,
            'volatility_mse': 0.1,
            'skewness_mse': 0.1,
            'kurtosis_mse': 0.1,
            'mean_mse': 0.1,
            'autocorr_mse': 0.1,
            'jump_mse': 0.1
        }
    }


def create_config_template(output_path: str):
    """
    Create a configuration template file.
    
    Args:
        output_path: Path to save template
    """
    config = get_default_config()
    save_config(config, output_path)
    print(f"Configuration template created at: {output_path}") 