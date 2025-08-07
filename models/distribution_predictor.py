import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from typing import Dict, List, Tuple, Optional
import numpy as np

from .attention_mechanisms import SelfAttention, TemporalAttention, CrossAssetAttention
from .mixture_density import MultiParameterHead, UncertaintyQuantification, RegimeDetectionHead


class DistributionPredictor(pl.LightningModule):
    """
    Main neural network model for cryptocurrency and gold price prediction.
    Predicts distribution parameters for Monte Carlo simulation optimization.
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.2,
        forecast_horizon: int = 288,
        architecture: str = "lstm_attention",
        num_assets: int = 4,
        learning_rate: float = 0.001,
        loss_weights: Optional[Dict[str, float]] = None
    ):
        super().__init__()
        self.save_hyperparameters()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout = dropout
        self.forecast_horizon = forecast_horizon
        self.architecture = architecture
        self.num_assets = num_assets
        self.learning_rate = learning_rate
        
        # Default loss weights
        self.loss_weights = loss_weights or {
            'crps': 1.0,
            'volatility_mse': 0.1,
            'skewness_mse': 0.1,
            'kurtosis_mse': 0.1,
            'mean_mse': 0.1,
            'autocorr_mse': 0.1,
            'jump_mse': 0.1
        }
        
        # Input projection
        self.input_projection = nn.Linear(input_size, hidden_size)
        
        # Architecture selection
        if architecture == "lstm_attention":
            self._build_lstm_attention()
        elif architecture == "transformer":
            self._build_transformer()
        else:
            raise ValueError(f"Unsupported architecture: {architecture}")
        
        # Output heads
        self.parameter_head = MultiParameterHead(
            hidden_size, hidden_size // 2, forecast_horizon
        )
        
        # Uncertainty quantification
        self.uncertainty_head = UncertaintyQuantification(
            hidden_size, hidden_size // 2
        )
        
        # Regime detection
        self.regime_head = RegimeDetectionHead(
            hidden_size, hidden_size // 2
        )
        
        # Cross-asset attention (for multi-asset training)
        self.cross_asset_attention = CrossAssetAttention(
            hidden_size, num_heads, num_assets, dropout
        )
        
    def _build_lstm_attention(self):
        """Build LSTM with attention architecture."""
        self.lstm = nn.LSTM(
            input_size=self.hidden_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout if self.num_layers > 1 else 0,
            batch_first=True,
            bidirectional=True
        )
        
        # Attention mechanism
        self.temporal_attention = TemporalAttention(
            self.hidden_size * 2, self.num_heads, self.dropout
        )
        
        # Output projection
        self.output_projection = nn.Linear(self.hidden_size * 2, self.hidden_size)
        
    def _build_transformer(self):
        """Build Transformer architecture."""
        self.transformer_layers = nn.ModuleList([
            SelfAttention(self.hidden_size, self.num_heads, self.dropout)
            for _ in range(self.num_layers)
        ])
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(self.hidden_size, max_len=1000)
        
    def forward(
        self, 
        x: torch.Tensor, 
        asset_ids: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the model.
        
        Args:
            x: Input features [batch_size, seq_len, input_size]
            asset_ids: Asset identifiers for multi-asset training
            return_attention: Whether to return attention weights
            
        Returns:
            Dictionary containing all distribution parameters and metadata
        """
        batch_size, seq_len, _ = x.shape
        
        # Input projection
        x = self.input_projection(x)
        
        # Apply architecture-specific processing
        if self.architecture == "lstm_attention":
            x, attention_weights = self._forward_lstm_attention(x)
        else:  # transformer
            x, attention_weights = self._forward_transformer(x)
        
        # Cross-asset attention if asset_ids provided
        if asset_ids is not None:
            x, cross_attention = self.cross_asset_attention(x, asset_ids)
            if return_attention:
                attention_weights['cross_asset'] = cross_attention
        
        # Global pooling for final representation
        # Use attention-weighted average
        if return_attention:
            pooled_x = torch.mean(x, dim=1)  # Simple average for now
        else:
            pooled_x = torch.mean(x, dim=1)
        
        # Generate predictions
        parameters = self.parameter_head(pooled_x)
        uncertainty = self.uncertainty_head(pooled_x, self.training)
        regime_probs = self.regime_head(pooled_x)
        
        # Prepare output
        output = {
            **parameters,
            'uncertainty': uncertainty,
            'regime_probs': regime_probs
        }
        
        if return_attention:
            output['attention_weights'] = attention_weights
            
        return output
    
    def _forward_lstm_attention(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """Forward pass through LSTM with attention."""
        # LSTM processing
        lstm_out, _ = self.lstm(x)
        
        # Temporal attention
        attended_out, attention_weights = self.temporal_attention(lstm_out)
        
        # Output projection
        output = self.output_projection(attended_out)
        
        return output, {'temporal': attention_weights}
    
    def _forward_transformer(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """Forward pass through Transformer."""
        # Add positional encoding
        x = self.pos_encoding(x)
        
        attention_weights = {}
        
        # Apply transformer layers
        for i, layer in enumerate(self.transformer_layers):
            x = layer(x)
            # Note: SelfAttention doesn't return attention weights in current implementation
        
        return x, attention_weights
    
    def predict_distribution_parameters(
        self, 
        x: torch.Tensor,
        asset_ids: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """Predict distribution parameters for Monte Carlo simulation."""
        with torch.no_grad():
            predictions = self.forward(x, asset_ids)
            
        # Ensure parameter constraints
        predictions['volatility'] = torch.clamp(predictions['volatility'], min=1e-6)
        predictions['kurtosis'] = torch.clamp(predictions['kurtosis'], min=3.0)
        predictions['jump_intensity'] = torch.clamp(predictions['jump_intensity'], 0.0, 1.0)
        
        return predictions
    
    def training_step(self, batch, batch_idx):
        """Training step with multiple loss components."""
        x, y, asset_ids = batch
        
        # Forward pass
        predictions = self.forward(x, asset_ids)
        
        # Calculate losses
        losses = self._calculate_losses(predictions, y)
        total_loss = sum(self.loss_weights[k] * v for k, v in losses.items())
        
        # Log losses
        for name, loss in losses.items():
            self.log(f'train_{name}_loss', loss, prog_bar=True)
        self.log('train_total_loss', total_loss, prog_bar=True)
        
        return total_loss
    
    def validation_step(self, batch, batch_idx):
        """Validation step."""
        x, y, asset_ids = batch
        
        # Forward pass
        predictions = self.forward(x, asset_ids)
        
        # Calculate losses
        losses = self._calculate_losses(predictions, y)
        total_loss = sum(self.loss_weights[k] * v for k, v in losses.items())
        
        # Log losses
        for name, loss in losses.items():
            self.log(f'val_{name}_loss', loss, prog_bar=True)
        self.log('val_total_loss', total_loss, prog_bar=True)
        
        return total_loss
    
    def _calculate_losses(
        self, 
        predictions: Dict[str, torch.Tensor], 
        targets: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Calculate all loss components."""
        losses = {}
        
        # MSE losses for individual parameters
        for param in ['volatility', 'skewness', 'kurtosis', 'conditional_mean', 'autocorrelation', 'jump_intensity']:
            if param in targets and param in predictions:
                losses[f'{param}_mse'] = F.mse_loss(predictions[param], targets[param])
        
        # CRPS loss (placeholder - will be implemented in training module)
        losses['crps'] = torch.tensor(0.0, device=self.device)
        
        return losses
    
    def configure_optimizers(self):
        """Configure optimizer and learning rate scheduler."""
        optimizer = torch.optim.AdamW(
            self.parameters(), 
            lr=self.learning_rate,
            weight_decay=0.01
        )
        
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val_total_loss'
            }
        }


class PositionalEncoding(nn.Module):
    """Positional encoding for Transformer architecture."""
    
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input."""
        return x + self.pe[:x.size(0), :]


class MultiAssetDistributionPredictor(DistributionPredictor):
    """Extension for multi-asset training with shared parameters."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # Asset-specific adapters
        self.asset_adapters = nn.ModuleDict({
            'bitcoin': nn.Linear(self.hidden_size, self.hidden_size),
            'ethereum': nn.Linear(self.hidden_size, self.hidden_size),
            'solana': nn.Linear(self.hidden_size, self.hidden_size),
            'gold': nn.Linear(self.hidden_size, self.hidden_size)
        })
        
    def forward(self, x: torch.Tensor, asset_ids: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass with asset-specific processing."""
        # Get base predictions
        base_output = super().forward(x, asset_ids)
        
        # Apply asset-specific adapters
        asset_names = ['bitcoin', 'ethereum', 'solana', 'gold']
        adapted_features = []
        
        for i, asset_name in enumerate(asset_names):
            mask = (asset_ids == i)
            if mask.any():
                asset_features = base_output['conditional_mean'][mask]
                adapted_features.append(self.asset_adapters[asset_name](asset_features))
        
        if adapted_features:
            base_output['asset_adapted_mean'] = torch.cat(adapted_features, dim=0)
        
        return base_output 