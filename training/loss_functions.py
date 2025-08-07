import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
from properscoring import crps_ensemble
import warnings


class CRPSLoss(nn.Module):
    """
    Continuous Ranked Probability Score (CRPS) loss function.
    Based on the detailed CRPS calculation from CRPS_CALCULATION_DETAILED.md
    """
    
    def __init__(self, intervals: Dict[str, int] = None):
        super().__init__()
        
        # Default scoring intervals (in seconds)
        self.intervals = intervals or {
            "5min": 300,      # 5 minutes = 1 step
            "30min": 1800,    # 30 minutes = 6 steps  
            "3hour": 10800,   # 3 hours = 36 steps
            "24hour_abs": 86400,  # 24 hours = 288 steps (absolute prices)
        }
        
    def forward(
        self, 
        predictions: torch.Tensor, 
        targets: torch.Tensor,
        interval_steps: int = 1,
        absolute_price: bool = False
    ) -> torch.Tensor:
        """
        Calculate CRPS loss for given predictions and targets.
        
        Args:
            predictions: Predicted price paths [batch_size, num_simulations, seq_len]
            targets: Target price paths [batch_size, seq_len]
            interval_steps: Number of steps per interval
            absolute_price: Whether to use absolute prices (for 24h interval)
            
        Returns:
            CRPS loss value
        """
        batch_size, num_sims, seq_len = predictions.shape
        
        # Calculate price changes over intervals
        pred_changes = self._calculate_price_changes(predictions, interval_steps, absolute_price)
        target_changes = self._calculate_price_changes(targets.unsqueeze(1), interval_steps, absolute_price).squeeze(1)
        
        # Calculate CRPS for each interval
        crps_values = []
        
        for t in range(pred_changes.shape[-1]):
            if not torch.isnan(target_changes[:, t]).all():
                # Get valid predictions and targets
                valid_mask = ~torch.isnan(target_changes[:, t])
                if valid_mask.any():
                    forecasts = pred_changes[valid_mask, :, t]  # [valid_batch, num_sims]
                    observations = target_changes[valid_mask, t]  # [valid_batch]
                    
                    # Calculate CRPS for this interval
                    interval_crps = self._crps_ensemble(observations, forecasts)
                    crps_values.append(interval_crps)
        
        if not crps_values:
            return torch.tensor(0.0, device=predictions.device)
        
        return torch.stack(crps_values).mean()
    
    def _calculate_price_changes(
        self, 
        price_paths: torch.Tensor, 
        interval_steps: int, 
        absolute_price: bool = False
    ) -> torch.Tensor:
        """
        Calculate price changes over intervals.
        
        Args:
            price_paths: [batch_size, num_sims, seq_len] or [batch_size, seq_len]
            interval_steps: Number of steps per interval
            absolute_price: Whether to return absolute prices
            
        Returns:
            Price changes or absolute prices
        """
        # Get prices at interval points
        interval_prices = price_paths[:, :, ::interval_steps]
        
        if absolute_price:
            return interval_prices[:, :, 1:]  # Return absolute prices for 24h
        
        # Calculate percentage changes in basis points
        changes = (torch.diff(interval_prices, dim=-1) / interval_prices[:, :, :-1]) * 10_000
        return changes
    
    def _crps_ensemble(self, observations: torch.Tensor, forecasts: torch.Tensor) -> torch.Tensor:
        """
        Calculate CRPS ensemble score.
        
        Args:
            observations: [batch_size] - Real observations
            forecasts: [batch_size, num_forecasts] - Ensemble forecasts
            
        Returns:
            CRPS score
        """
        batch_size, num_forecasts = forecasts.shape
        
        # First term: Average distance to observation
        term1 = torch.mean(torch.abs(forecasts - observations.unsqueeze(1)), dim=1)
        
        # Second term: Ensemble spread
        # Calculate pairwise differences between forecasts
        forecast_diff = forecasts.unsqueeze(2) - forecasts.unsqueeze(1)  # [batch, num_forecasts, num_forecasts]
        term2 = torch.mean(torch.abs(forecast_diff), dim=(1, 2)) / 2
        
        crps = term1 - term2
        return torch.mean(crps)
    
    def calculate_multi_interval_crps(
        self, 
        predictions: torch.Tensor, 
        targets: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Calculate CRPS for multiple time intervals.
        
        Args:
            predictions: [batch_size, num_simulations, seq_len]
            targets: [batch_size, seq_len]
            
        Returns:
            Dictionary with CRPS scores for each interval
        """
        crps_scores = {}
        
        for interval_name, interval_seconds in self.intervals.items():
            # Convert seconds to steps (assuming 5-minute intervals)
            interval_steps = interval_seconds // 300
            
            if interval_name == "24hour_abs":
                crps_scores[interval_name] = self.forward(
                    predictions, targets, interval_steps, absolute_price=True
                )
            else:
                crps_scores[interval_name] = self.forward(
                    predictions, targets, interval_steps, absolute_price=False
                )
        
        return crps_scores


class DistributionLoss(nn.Module):
    """Combined loss function for distribution parameter prediction."""
    
    def __init__(self, loss_weights: Optional[Dict[str, float]] = None):
        super().__init__()
        
        self.loss_weights = loss_weights or {
            'crps': 1.0,
            'volatility_mse': 0.1,
            'skewness_mse': 0.1,
            'kurtosis_mse': 0.1,
            'mean_mse': 0.1,
            'autocorr_mse': 0.1,
            'jump_mse': 0.1,
            'uncertainty': 0.05
        }
        
        self.crps_loss = CRPSLoss()
        self.mse_loss = nn.MSELoss()
        
    def forward(
        self, 
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        price_predictions: Optional[torch.Tensor] = None,
        price_targets: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Calculate combined loss for distribution parameters.
        
        Args:
            predictions: Model predictions
            targets: Ground truth targets
            price_predictions: Monte Carlo price simulations
            price_targets: Real price observations
            
        Returns:
            Dictionary of loss components
        """
        losses = {}
        
        # MSE losses for individual parameters
        for param in ['volatility', 'skewness', 'kurtosis', 'conditional_mean', 'autocorrelation', 'jump_intensity']:
            if param in targets and param in predictions:
                losses[f'{param}_mse'] = self.mse_loss(predictions[param], targets[param])
        
        # CRPS loss if price predictions are available
        if price_predictions is not None and price_targets is not None:
            crps_scores = self.crps_loss.calculate_multi_interval_crps(price_predictions, price_targets)
            losses['crps'] = sum(crps_scores.values())
        
        # Uncertainty regularization
        if 'uncertainty' in predictions:
            # Encourage reasonable uncertainty estimates
            uncertainty_penalty = torch.mean(torch.abs(predictions['uncertainty'] - 0.1))
            losses['uncertainty'] = uncertainty_penalty
        
        # Parameter constraint penalties
        constraint_losses = self._calculate_constraint_losses(predictions)
        losses.update(constraint_losses)
        
        return losses
    
    def _calculate_constraint_losses(self, predictions: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Calculate losses for parameter constraints."""
        constraint_losses = {}
        
        # Volatility should be positive
        if 'volatility' in predictions:
            neg_vol_penalty = torch.mean(F.relu(-predictions['volatility']))
            constraint_losses['volatility_constraint'] = neg_vol_penalty
        
        # Kurtosis should be > 3
        if 'kurtosis' in predictions:
            low_kurt_penalty = torch.mean(F.relu(3.0 - predictions['kurtosis']))
            constraint_losses['kurtosis_constraint'] = low_kurt_penalty
        
        # Jump intensity should be between 0 and 1
        if 'jump_intensity' in predictions:
            jump_range_penalty = torch.mean(F.relu(predictions['jump_intensity'] - 1.0) + 
                                          F.relu(-predictions['jump_intensity']))
            constraint_losses['jump_constraint'] = jump_range_penalty
        
        return constraint_losses


class FocalLoss(nn.Module):
    """Focal loss for handling class imbalance in regime detection."""
    
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Calculate focal loss.
        
        Args:
            predictions: [batch_size, num_classes] - Log probabilities
            targets: [batch_size] - Target class indices
            
        Returns:
            Focal loss value
        """
        ce_loss = F.cross_entropy(predictions, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


class HuberLoss(nn.Module):
    """Huber loss for robust parameter estimation."""
    
    def __init__(self, delta: float = 1.0):
        super().__init__()
        self.delta = delta
        
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Calculate Huber loss."""
        return F.huber_loss(predictions, targets, delta=self.delta)


class QuantileLoss(nn.Module):
    """Quantile loss for uncertainty quantification."""
    
    def __init__(self, quantiles: List[float] = None):
        super().__init__()
        self.quantiles = quantiles or [0.1, 0.25, 0.5, 0.75, 0.9]
        
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Calculate quantile loss.
        
        Args:
            predictions: [batch_size, num_quantiles] - Predicted quantiles
            targets: [batch_size] - Target values
            
        Returns:
            Quantile loss value
        """
        losses = []
        for i, q in enumerate(self.quantiles):
            diff = targets - predictions[:, i]
            loss = torch.mean(torch.max(q * diff, (q - 1) * diff))
            losses.append(loss)
        
        return torch.stack(losses).mean() 