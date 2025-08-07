import numpy as np
import torch
from typing import Dict, List, Tuple, Optional
import pandas as pd
from scipy import stats


def calculate_crps_metrics(
    predictions: torch.Tensor, 
    targets: torch.Tensor,
    intervals: Optional[Dict[str, int]] = None
) -> Dict[str, float]:
    """
    Calculate CRPS metrics for different time intervals.
    
    Args:
        predictions: Monte Carlo predictions [batch_size, num_simulations, seq_len]
        targets: Target values [batch_size, seq_len]
        intervals: Dictionary of interval names and step sizes
        
    Returns:
        Dictionary of CRPS metrics
    """
    if intervals is None:
        intervals = {
            "5min": 1,
            "30min": 6,
            "3hour": 36,
            "24hour": 288
        }
    
    metrics = {}
    
    for interval_name, interval_steps in intervals.items():
        # Calculate price changes over intervals
        pred_changes = _calculate_price_changes(predictions, interval_steps)
        target_changes = _calculate_price_changes(targets.unsqueeze(1), interval_steps).squeeze(1)
        
        # Calculate CRPS for this interval
        crps_values = []
        for t in range(pred_changes.shape[-1]):
            if not torch.isnan(target_changes[:, t]).all():
                valid_mask = ~torch.isnan(target_changes[:, t])
                if valid_mask.any():
                    forecasts = pred_changes[valid_mask, :, t]
                    observations = target_changes[valid_mask, t]
                    crps = _crps_ensemble(observations, forecasts)
                    crps_values.append(crps.item())
        
        if crps_values:
            metrics[f'crps_{interval_name}'] = np.mean(crps_values)
        else:
            metrics[f'crps_{interval_name}'] = np.nan
    
    # Overall CRPS
    if any(not np.isnan(v) for v in metrics.values()):
        metrics['crps_overall'] = np.nanmean(list(metrics.values()))
    else:
        metrics['crps_overall'] = np.nan
    
    return metrics


def calculate_distribution_metrics(
    predictions: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor]
) -> Dict[str, float]:
    """
    Calculate metrics for distribution parameter predictions.
    
    Args:
        predictions: Model predictions
        targets: Ground truth targets
        
    Returns:
        Dictionary of distribution metrics
    """
    metrics = {}
    
    for param in ['volatility', 'skewness', 'kurtosis', 'conditional_mean', 'autocorrelation', 'jump_intensity']:
        if param in predictions and param in targets:
            pred = predictions[param]
            target = targets[param]
            
            # MSE
            mse = torch.mean((pred - target) ** 2).item()
            metrics[f'{param}_mse'] = mse
            
            # MAE
            mae = torch.mean(torch.abs(pred - target)).item()
            metrics[f'{param}_mae'] = mae
            
            # R-squared
            r2 = _calculate_r2(pred, target)
            metrics[f'{param}_r2'] = r2
    
    return metrics


def calculate_ensemble_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor
) -> Dict[str, float]:
    """
    Calculate ensemble-specific metrics.
    
    Args:
        predictions: Ensemble predictions [batch_size, num_simulations, seq_len]
        targets: Target values [batch_size, seq_len]
        
    Returns:
        Dictionary of ensemble metrics
    """
    metrics = {}
    
    # Ensemble mean
    ensemble_mean = torch.mean(predictions, dim=1)  # [batch_size, seq_len]
    
    # Bias
    bias = torch.mean(ensemble_mean - targets).item()
    metrics['bias'] = bias
    
    # Ensemble spread
    ensemble_std = torch.std(predictions, dim=1)  # [batch_size, seq_len]
    avg_spread = torch.mean(ensemble_std).item()
    metrics['avg_spread'] = avg_spread
    
    # Reliability (calibration)
    reliability = _calculate_reliability(predictions, targets)
    metrics['reliability'] = reliability
    
    # Sharpness
    sharpness = torch.mean(ensemble_std).item()
    metrics['sharpness'] = sharpness
    
    return metrics


def calculate_regime_metrics(
    regime_predictions: torch.Tensor,
    regime_targets: torch.Tensor
) -> Dict[str, float]:
    """
    Calculate metrics for regime detection.
    
    Args:
        regime_predictions: Predicted regime probabilities [batch_size, num_regimes]
        regime_targets: True regime labels [batch_size]
        
    Returns:
        Dictionary of regime metrics
    """
    metrics = {}
    
    # Accuracy
    predicted_regimes = torch.argmax(regime_predictions, dim=1)
    accuracy = torch.mean((predicted_regimes == regime_targets).float()).item()
    metrics['regime_accuracy'] = accuracy
    
    # Cross-entropy loss
    ce_loss = torch.nn.functional.cross_entropy(regime_predictions, regime_targets).item()
    metrics['regime_ce_loss'] = ce_loss
    
    return metrics


def _calculate_price_changes(
    price_paths: torch.Tensor, 
    interval_steps: int
) -> torch.Tensor:
    """Calculate price changes over intervals."""
    # Get prices at interval points
    interval_prices = price_paths[:, :, ::interval_steps]
    
    # Calculate percentage changes in basis points
    changes = (torch.diff(interval_prices, dim=-1) / interval_prices[:, :, :-1]) * 10_000
    return changes


def _crps_ensemble(observations: torch.Tensor, forecasts: torch.Tensor) -> torch.Tensor:
    """Calculate CRPS ensemble score."""
    # First term: Average distance to observation
    term1 = torch.mean(torch.abs(forecasts - observations.unsqueeze(1)), dim=1)
    
    # Second term: Ensemble spread
    forecast_diff = forecasts.unsqueeze(2) - forecasts.unsqueeze(1)
    term2 = torch.mean(torch.abs(forecast_diff), dim=(1, 2)) / 2
    
    crps = term1 - term2
    return torch.mean(crps)


def _calculate_r2(predictions: torch.Tensor, targets: torch.Tensor) -> float:
    """Calculate R-squared coefficient."""
    ss_res = torch.sum((targets - predictions) ** 2)
    ss_tot = torch.sum((targets - torch.mean(targets)) ** 2)
    
    if ss_tot == 0:
        return 0.0
    
    r2 = 1 - (ss_res / ss_tot)
    return r2.item()


def _calculate_reliability(
    predictions: torch.Tensor, 
    targets: torch.Tensor,
    num_bins: int = 10
) -> float:
    """
    Calculate reliability (calibration) of ensemble predictions.
    
    Args:
        predictions: Ensemble predictions [batch_size, num_simulations, seq_len]
        targets: Target values [batch_size, seq_len]
        num_bins: Number of probability bins
        
    Returns:
        Reliability score
    """
    # Calculate empirical coverage for different quantiles
    quantiles = torch.linspace(0, 1, num_bins + 1)
    reliability_scores = []
    
    for i in range(len(quantiles) - 1):
        lower_q = quantiles[i]
        upper_q = quantiles[i + 1]
        
        # Calculate prediction intervals
        lower_bounds = torch.quantile(predictions, lower_q, dim=1)
        upper_bounds = torch.quantile(predictions, upper_q, dim=1)
        
        # Calculate empirical coverage
        coverage = torch.mean((targets >= lower_bounds) & (targets <= upper_bounds)).item()
        expected_coverage = upper_q - lower_q
        
        reliability_scores.append(abs(coverage - expected_coverage))
    
    return np.mean(reliability_scores)


def calculate_rolling_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    window: int = 100
) -> Dict[str, np.ndarray]:
    """
    Calculate rolling metrics over time.
    
    Args:
        predictions: Predictions [batch_size, seq_len]
        targets: Targets [batch_size, seq_len]
        window: Rolling window size
        
    Returns:
        Dictionary of rolling metrics
    """
    batch_size, seq_len = predictions.shape
    
    # Initialize arrays
    rolling_mse = np.zeros(seq_len - window + 1)
    rolling_mae = np.zeros(seq_len - window + 1)
    rolling_correlation = np.zeros(seq_len - window + 1)
    
    for i in range(seq_len - window + 1):
        pred_window = predictions[:, i:i+window]
        target_window = targets[:, i:i+window]
        
        # MSE
        rolling_mse[i] = torch.mean((pred_window - target_window) ** 2).item()
        
        # MAE
        rolling_mae[i] = torch.mean(torch.abs(pred_window - target_window)).item()
        
        # Correlation
        pred_flat = pred_window.flatten()
        target_flat = target_window.flatten()
        correlation = torch.corrcoef(torch.stack([pred_flat, target_flat]))[0, 1].item()
        rolling_correlation[i] = correlation if not torch.isnan(torch.tensor(correlation)) else 0.0
    
    return {
        'rolling_mse': rolling_mse,
        'rolling_mae': rolling_mae,
        'rolling_correlation': rolling_correlation
    }


def calculate_uncertainty_metrics(
    predictions: torch.Tensor,
    uncertainties: torch.Tensor,
    targets: torch.Tensor
) -> Dict[str, float]:
    """
    Calculate uncertainty quantification metrics.
    
    Args:
        predictions: Model predictions
        uncertainties: Predicted uncertainties
        targets: True targets
        
    Returns:
        Dictionary of uncertainty metrics
    """
    metrics = {}
    
    # Calibration error
    calibration_error = _calculate_calibration_error(predictions, uncertainties, targets)
    metrics['calibration_error'] = calibration_error
    
    # Sharpness
    sharpness = torch.mean(uncertainties).item()
    metrics['sharpness'] = sharpness
    
    # Negative log-likelihood (assuming Gaussian)
    nll = _calculate_negative_log_likelihood(predictions, uncertainties, targets)
    metrics['negative_log_likelihood'] = nll
    
    return metrics


def _calculate_calibration_error(
    predictions: torch.Tensor,
    uncertainties: torch.Tensor,
    targets: torch.Tensor,
    num_bins: int = 10
) -> float:
    """Calculate calibration error."""
    # Normalize residuals
    residuals = (targets - predictions) / uncertainties
    
    # Calculate empirical vs expected quantiles
    quantiles = torch.linspace(0, 1, num_bins + 1)
    calibration_errors = []
    
    for i in range(len(quantiles) - 1):
        expected_quantile = quantiles[i + 1] - quantiles[i]
        empirical_quantile = torch.mean((residuals >= quantiles[i]) & (residuals < quantiles[i + 1])).item()
        calibration_errors.append(abs(empirical_quantile - expected_quantile))
    
    return np.mean(calibration_errors)


def _calculate_negative_log_likelihood(
    predictions: torch.Tensor,
    uncertainties: torch.Tensor,
    targets: torch.Tensor
) -> float:
    """Calculate negative log-likelihood assuming Gaussian distribution."""
    # Log-likelihood for Gaussian
    log_likelihood = -0.5 * torch.log(2 * torch.pi * uncertainties**2) - 0.5 * ((targets - predictions) / uncertainties)**2
    nll = -torch.mean(log_likelihood)
    return nll.item() 