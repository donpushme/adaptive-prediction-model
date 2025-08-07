import torch
import torch.nn as nn
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger, WandbLogger
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging
import os
from datetime import datetime

from .loss_functions import CRPSLoss, DistributionLoss
from ..models.distribution_predictor import DistributionPredictor
from ..data.feature_processor import FeatureProcessor
from ..utils.metrics import calculate_crps_metrics, calculate_distribution_metrics


class AdvancedTrainer(pl.LightningModule):
    """
    Advanced training pipeline with CRPS optimization for distribution parameter prediction.
    """
    
    def __init__(
        self,
        model: DistributionPredictor,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        test_loader: Optional[torch.utils.data.DataLoader] = None,
        config: Dict[str, Any] = None
    ):
        super().__init__()
        self.save_hyperparameters(ignore=['model', 'train_loader', 'val_loader', 'test_loader'])
        
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.config = config or {}
        
        # Loss functions
        self.crps_loss = CRPSLoss()
        self.distribution_loss = DistributionLoss(
            loss_weights=self.config.get('loss_weights', {})
        )
        
        # Metrics tracking
        self.train_metrics = {}
        self.val_metrics = {}
        self.test_metrics = {}
        
        # Monte Carlo simulation parameters
        self.num_simulations = self.config.get('num_simulations', 100)
        self.simulation_steps = self.config.get('simulation_steps', 288)
        
        # Setup logging
        self.setup_logging()
        
    def setup_logging(self):
        """Setup logging configuration."""
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)
        
        # Create logs directory if it doesn't exist
        os.makedirs('logs', exist_ok=True)
        
        # File handler
        fh = logging.FileHandler(f'logs/training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
        fh.setLevel(logging.INFO)
        
        # Console handler
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)
        
        self.logger.addHandler(fh)
        self.logger.addHandler(ch)
        
    def forward(self, x: torch.Tensor, asset_ids: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """Forward pass through the model."""
        return self.model(x, asset_ids)
    
    def training_step(self, batch: Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Training step with CRPS optimization."""
        x, targets, asset_ids = batch
        
        # Forward pass
        predictions = self.forward(x, asset_ids)
        
        # Generate Monte Carlo simulations for CRPS calculation
        price_simulations = self._generate_monte_carlo_simulations(predictions, x[:, -1, :])  # Use last price as starting point
        
        # Calculate losses
        losses = self._calculate_training_losses(predictions, targets, price_simulations, x[:, -1, :])
        
        # Log losses
        for name, loss in losses.items():
            self.log(f'train_{name}_loss', loss, prog_bar=True, on_step=True, on_epoch=True)
        
        # Calculate total loss
        total_loss = sum(losses.values())
        self.log('train_total_loss', total_loss, prog_bar=True, on_step=True, on_epoch=True)
        
        return total_loss
    
    def validation_step(self, batch: Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Validation step."""
        x, targets, asset_ids = batch
        
        # Forward pass
        predictions = self.forward(x, asset_ids)
        
        # Generate Monte Carlo simulations
        price_simulations = self._generate_monte_carlo_simulations(predictions, x[:, -1, :])
        
        # Calculate losses
        losses = self._calculate_training_losses(predictions, targets, price_simulations, x[:, -1, :])
        
        # Calculate CRPS metrics
        crps_metrics = calculate_crps_metrics(price_simulations, x[:, -1:, :])
        
        # Calculate distribution metrics
        dist_metrics = calculate_distribution_metrics(predictions, targets)
        
        # Log metrics
        for name, loss in losses.items():
            self.log(f'val_{name}_loss', loss, prog_bar=True, on_epoch=True)
        
        for name, metric in crps_metrics.items():
            self.log(f'val_{name}', metric, prog_bar=True, on_epoch=True)
            
        for name, metric in dist_metrics.items():
            self.log(f'val_{name}', metric, prog_bar=True, on_epoch=True)
        
        total_loss = sum(losses.values())
        self.log('val_total_loss', total_loss, prog_bar=True, on_epoch=True)
        
        return total_loss
    
    def test_step(self, batch: Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Test step."""
        x, targets, asset_ids = batch
        
        # Forward pass
        predictions = self.forward(x, asset_ids)
        
        # Generate Monte Carlo simulations
        price_simulations = self._generate_monte_carlo_simulations(predictions, x[:, -1, :])
        
        # Calculate comprehensive metrics
        crps_metrics = calculate_crps_metrics(price_simulations, x[:, -1:, :])
        dist_metrics = calculate_distribution_metrics(predictions, targets)
        
        # Log test metrics
        for name, metric in crps_metrics.items():
            self.log(f'test_{name}', metric, on_epoch=True)
            
        for name, metric in dist_metrics.items():
            self.log(f'test_{name}', metric, on_epoch=True)
        
        return torch.tensor(0.0)  # No loss needed for test
    
    def _calculate_training_losses(
        self, 
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        price_simulations: torch.Tensor,
        current_prices: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """Calculate all training losses including CRPS."""
        losses = {}
        
        # Distribution parameter losses
        dist_losses = self.distribution_loss(predictions, targets, price_simulations, current_prices)
        losses.update(dist_losses)
        
        # CRPS loss
        if price_simulations is not None and current_prices is not None:
            crps_loss = self.crps_loss(price_simulations, current_prices)
            losses['crps'] = crps_loss
        
        return losses
    
    def _generate_monte_carlo_simulations(
        self, 
        predictions: Dict[str, torch.Tensor], 
        current_prices: torch.Tensor
    ) -> torch.Tensor:
        """
        Generate Monte Carlo price simulations using predicted distribution parameters.
        
        Args:
            predictions: Model predictions containing distribution parameters
            current_prices: Current price levels [batch_size, 1]
            
        Returns:
            Price simulations [batch_size, num_simulations, simulation_steps]
        """
        batch_size = current_prices.shape[0]
        device = current_prices.device
        
        # Extract distribution parameters
        volatility = predictions['volatility']  # [batch_size, forecast_horizon]
        skewness = predictions['skewness']      # [batch_size, forecast_horizon]
        kurtosis = predictions['kurtosis']      # [batch_size, forecast_horizon]
        conditional_mean = predictions['conditional_mean']  # [batch_size, forecast_horizon]
        autocorrelation = predictions['autocorrelation']    # [batch_size, forecast_horizon]
        jump_intensity = predictions['jump_intensity']      # [batch_size, forecast_horizon]
        
        # Initialize price simulations
        simulations = torch.zeros(
            batch_size, self.num_simulations, self.simulation_steps, 
            device=device
        )
        
        # Set initial prices
        simulations[:, :, 0] = current_prices.unsqueeze(1).expand(-1, self.num_simulations)
        
        # Generate simulations step by step
        for t in range(1, self.simulation_steps):
            # Get parameters for current step
            vol_t = volatility[:, t-1].unsqueeze(1)  # [batch_size, 1]
            skew_t = skewness[:, t-1].unsqueeze(1)
            kurt_t = kurtosis[:, t-1].unsqueeze(1)
            mean_t = conditional_mean[:, t-1].unsqueeze(1)
            autocorr_t = autocorrelation[:, t-1].unsqueeze(1)
            jump_t = jump_intensity[:, t-1].unsqueeze(1)
            
            # Generate random innovations
            innovations = torch.randn(
                batch_size, self.num_simulations, device=device
            )
            
            # Apply autocorrelation
            if t > 1:
                prev_returns = (simulations[:, :, t-1] - simulations[:, :, t-2]) / simulations[:, :, t-2]
                innovations = autocorr_t * prev_returns + torch.sqrt(1 - autocorr_t**2) * innovations
            
            # Apply skewness and kurtosis adjustments (Cornish-Fisher expansion)
            innovations = self._apply_skewness_kurtosis(innovations, skew_t, kurt_t)
            
            # Apply volatility scaling
            innovations = innovations * vol_t / 10000  # Convert to percentage
            
            # Add conditional mean
            returns = mean_t + innovations
            
            # Apply jump process
            jump_mask = torch.rand(batch_size, self.num_simulations, device=device) < jump_t
            jump_size = torch.randn(batch_size, self.num_simulations, device=device) * vol_t * 2
            returns = returns + jump_mask * jump_size / 10000
            
            # Update prices
            simulations[:, :, t] = simulations[:, :, t-1] * (1 + returns)
        
        return simulations
    
    def _apply_skewness_kurtosis(
        self, 
        innovations: torch.Tensor, 
        skewness: torch.Tensor, 
        kurtosis: torch.Tensor
    ) -> torch.Tensor:
        """Apply skewness and kurtosis adjustments using Cornish-Fisher expansion."""
        # Standardize innovations
        z = (innovations - innovations.mean(dim=1, keepdim=True)) / (innovations.std(dim=1, keepdim=True) + 1e-8)
        
        # Cornish-Fisher expansion
        gamma1 = skewness
        gamma2 = kurtosis - 3  # Excess kurtosis
        
        # Apply transformation
        transformed = z + (gamma1 * (z**2 - 1)) / 6 + (gamma2 * (z**3 - 3*z)) / 24
        
        return transformed
    
    def configure_optimizers(self):
        """Configure optimizer and learning rate scheduler."""
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.config.get('learning_rate', 0.001),
            weight_decay=self.config.get('weight_decay', 0.01)
        )
        
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=self.config.get('lr_factor', 0.5),
            patience=self.config.get('lr_patience', 5),
            verbose=True
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val_total_loss'
            }
        }
    
    def train_dataloader(self):
        """Return training data loader."""
        return self.train_loader
    
    def val_dataloader(self):
        """Return validation data loader."""
        return self.val_loader
    
    def test_dataloader(self):
        """Return test data loader."""
        return self.test_loader
    
    def setup_callbacks(self) -> List[pl.Callback]:
        """Setup training callbacks."""
        callbacks = []
        
        # Early stopping
        early_stopping = EarlyStopping(
            monitor='val_total_loss',
            patience=self.config.get('early_stopping_patience', 10),
            mode='min',
            verbose=True
        )
        callbacks.append(early_stopping)
        
        # Model checkpointing
        checkpoint_callback = ModelCheckpoint(
            dirpath=self.config.get('checkpoint_dir', 'models_saved'),
            filename='model-{epoch:02d}-{val_total_loss:.4f}',
            monitor='val_total_loss',
            mode='min',
            save_top_k=3,
            save_last=True
        )
        callbacks.append(checkpoint_callback)
        
        # Learning rate monitoring
        lr_monitor = LearningRateMonitor(logging_interval='step')
        callbacks.append(lr_monitor)
        
        return callbacks
    
    def setup_loggers(self) -> List[pl.loggers.Logger]:
        """Setup logging."""
        loggers = []
        
        # TensorBoard logger
        tb_logger = TensorBoardLogger(
            save_dir='logs',
            name='tensorboard_logs',
            version=datetime.now().strftime("%Y%m%d_%H%M%S")
        )
        loggers.append(tb_logger)
        
        # WandB logger (if configured)
        if self.config.get('use_wandb', False):
            wandb_logger = WandbLogger(
                project=self.config.get('wandb_project', 'crypto-prediction'),
                name=self.config.get('experiment_name', 'distribution-predictor')
            )
            loggers.append(wandb_logger)
        
        return loggers
    
    def fit(self, max_epochs: int = 100):
        """Train the model."""
        trainer = pl.Trainer(
            max_epochs=max_epochs,
            callbacks=self.setup_callbacks(),
            logger=self.setup_loggers(),
            accelerator=self.config.get('accelerator', 'auto'),
            devices=self.config.get('devices', 'auto'),
            precision=self.config.get('precision', 32),
            gradient_clip_val=self.config.get('gradient_clip_val', 1.0),
            accumulate_grad_batches=self.config.get('accumulate_grad_batches', 1),
            log_every_n_steps=self.config.get('log_every_n_steps', 50)
        )
        
        trainer.fit(self)
        return trainer
    
    def test(self):
        """Test the model."""
        trainer = pl.Trainer(
            accelerator=self.config.get('accelerator', 'auto'),
            devices=self.config.get('devices', 'auto')
        )
        
        results = trainer.test(self)
        return results 