import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class MixtureDensityHead(nn.Module):
    """Mixture Density Network head for distribution parameter prediction."""
    
    def __init__(self, input_size, hidden_size, num_components=3, output_size=1):
        super().__init__()
        self.num_components = num_components
        self.output_size = output_size
        
        # Shared feature extractor
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # Mixture components
        self.pi_head = nn.Linear(hidden_size // 2, num_components)  # Mixing weights
        self.mu_head = nn.Linear(hidden_size // 2, num_components * output_size)  # Means
        self.sigma_head = nn.Linear(hidden_size // 2, num_components * output_size)  # Standard deviations
        
    def forward(self, x):
        features = self.feature_extractor(x)
        
        # Predict mixture parameters
        pi = F.softmax(self.pi_head(features), dim=-1)  # Mixing weights
        mu = self.mu_head(features).view(-1, self.num_components, self.output_size)  # Means
        sigma = F.softplus(self.sigma_head(features)).view(-1, self.num_components, self.output_size)  # Standard deviations
        
        return pi, mu, sigma


class DistributionParameterHead(nn.Module):
    """Individual output head for specific distribution parameters."""
    
    def __init__(self, input_size, hidden_size, param_type, output_size=1):
        super().__init__()
        self.param_type = param_type
        self.output_size = output_size
        
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        self.output_layer = nn.Linear(hidden_size // 2, output_size)
        
        # Parameter-specific activation functions
        if param_type == "volatility":
            self.activation = nn.Softplus()
        elif param_type == "skewness":
            self.activation = nn.Tanh()
        elif param_type == "kurtosis":
            self.activation = lambda x: F.softplus(x) + 3.0  # Ensure kurtosis > 3
        elif param_type == "conditional_mean":
            self.activation = lambda x: x  # Linear activation
        elif param_type == "autocorrelation":
            self.activation = nn.Tanh()
        elif param_type == "jump_intensity":
            self.activation = nn.Sigmoid()
        else:
            self.activation = lambda x: x
            
    def forward(self, x):
        features = self.feature_extractor(x)
        output = self.output_layer(features)
        return self.activation(output)


class MultiParameterHead(nn.Module):
    """Combined head for all distribution parameters."""
    
    def __init__(self, input_size, hidden_size, forecast_horizon=288):
        super().__init__()
        self.forecast_horizon = forecast_horizon
        
        # Individual parameter heads
        self.volatility_head = DistributionParameterHead(
            input_size, hidden_size, "volatility", forecast_horizon
        )
        self.skewness_head = DistributionParameterHead(
            input_size, hidden_size, "skewness", forecast_horizon
        )
        self.kurtosis_head = DistributionParameterHead(
            input_size, hidden_size, "kurtosis", forecast_horizon
        )
        self.mean_head = DistributionParameterHead(
            input_size, hidden_size, "conditional_mean", forecast_horizon
        )
        self.autocorr_head = DistributionParameterHead(
            input_size, hidden_size, "autocorrelation", forecast_horizon
        )
        self.jump_head = DistributionParameterHead(
            input_size, hidden_size, "jump_intensity", forecast_horizon
        )
        
        # Confidence scoring head
        self.confidence_head = nn.Sequential(
            nn.Linear(input_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, forecast_horizon),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        """Forward pass returning all distribution parameters."""
        return {
            'volatility': self.volatility_head(x),
            'skewness': self.skewness_head(x),
            'kurtosis': self.kurtosis_head(x),
            'conditional_mean': self.mean_head(x),
            'autocorrelation': self.autocorr_head(x),
            'jump_intensity': self.jump_head(x),
            'confidence': self.confidence_head(x)
        }


class UncertaintyQuantification(nn.Module):
    """Uncertainty quantification for distribution parameters."""
    
    def __init__(self, input_size, hidden_size, num_samples=100):
        super().__init__()
        self.num_samples = num_samples
        
        # Monte Carlo dropout layers
        self.dropout_layers = nn.ModuleList([
            nn.Dropout(0.1),
            nn.Dropout(0.1),
            nn.Dropout(0.1)
        ])
        
        # Uncertainty estimation
        self.uncertainty_head = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 6)  # 6 distribution parameters
        )
        
    def forward(self, x, training=True):
        """Forward pass with uncertainty estimation."""
        if training:
            # Apply dropout for uncertainty estimation
            for dropout in self.dropout_layers:
                x = dropout(x)
        
        uncertainty = self.uncertainty_head(x)
        return uncertainty


class RegimeDetectionHead(nn.Module):
    """Head for detecting market regimes (bull/bear/sideways)."""
    
    def __init__(self, input_size, hidden_size, num_regimes=3):
        super().__init__()
        self.num_regimes = num_regimes
        
        self.regime_head = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, num_regimes),
            nn.Softmax(dim=-1)
        )
        
    def forward(self, x):
        """Forward pass returning regime probabilities."""
        return self.regime_head(x) 