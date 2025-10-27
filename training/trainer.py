"""
Advanced Training Strategy for Webly Supervised Fine-Grained Image Recognition
Implements state-of-the-art training techniques for handling noisy web data
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import wandb
from typing import Dict, List, Tuple, Optional, Callable
import logging
from pathlib import Path
import json
import time
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

from data.noise_handling import (
    NoiseRobustLoss,
    NoiseDetector,
    CurriculumLearning,
    NoiseRobustAugmentation,
    WeblySupervisedTrainer
)
from models.attention_models import create_model

logger = logging.getLogger(__name__)


class AdvancedWeblySupervisedTrainer:
    """
    Advanced trainer for webly supervised learning with multiple strategies
    """
    
    def __init__(
        self,
        model: nn.Module,
        num_classes: int,
        device: str = 'cuda',
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
        noise_ratio: float = 0.3,
        use_wandb: bool = True,
        project_name: str = 'webly-supervised-fine-grained'
    ):
        self.model = model.to(device)
        self.num_classes = num_classes
        self.device = device
        self.use_wandb = use_wandb
        
        # Initialize training components
        self.noise_detector = NoiseDetector()
        self.curriculum_learning = CurriculumLearning()
        self.noise_robust_loss = NoiseRobustLoss(num_classes, noise_ratio)
        self.noise_robust_aug = NoiseRobustAugmentation()
        
        # Optimizer with different learning rates for different parts
        self.optimizer = self._create_optimizer(learning_rate, weight_decay)
        
        # Scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=10,
            T_mult=2,
            eta_min=1e-6
        )
        
        # Initialize wandb
        if use_wandb:
            wandb.init(
                project=project_name,
                config={
                    'learning_rate': learning_rate,
                    'weight_decay': weight_decay,
                    'noise_ratio': noise_ratio,
                    'num_classes': num_classes
                }
            )
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'noise_ratio': [],
            'learning_rate': []
        }
    
    def _create_optimizer(self, learning_rate: float, weight_decay: float) -> optim.Optimizer:
        """Create optimizer with different learning rates for different parts"""
        # Separate parameters for backbone and classifier
        backbone_params = []
        classifier_params = []
        
        for name, param in self.model.named_parameters():
            if 'classifier' in name or 'attention' in name:
                classifier_params.append(param)
            else:
                backbone_params.append(param)
        
        # Different learning rates for backbone and classifier
        optimizer = optim.AdamW([
            {'params': backbone_params, 'lr': learning_rate * 0.1},
            {'params': classifier_params, 'lr': learning_rate}
        ], weight_decay=weight_decay)
        
        return optimizer
    
    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int,
        total_epochs: int
    ) -> Dict[str, float]:
        """
        Train for one epoch with advanced strategies
        
        Args:
            train_loader: Training data loader
            epoch: Current epoch
            total_epochs: Total number of epochs
            
        Returns:
            Training metrics
        """
        self.model.train()
        
        total_loss = 0.0
        total_acc = 0.0
        total_noise_ratio = 0.0
        num_batches = 0
        
        # Progress bar
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{total_epochs}')
        
        for batch_idx, (images, labels, metadata) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            predictions = self.model(images)
            
            # Detect noisy samples
            noise_flags = self.noise_detector.detect_noisy_samples(
                images, labels, predictions, metadata
            )
            
            # Apply curriculum learning
            confidences = torch.softmax(predictions, dim=1).max(dim=1)[0]
            quality_scores = torch.tensor([
                meta.get('quality_score', 1.0) for meta in metadata
            ]).to(self.device)
            
            curriculum_weights = self.curriculum_learning.get_curriculum_weights(
                confidences, quality_scores, epoch
            )
            
            # Apply noise-robust augmentation to noisy samples
            if any(noise_flags):
                images, labels = self.noise_robust_aug.augment_noisy_samples(
                    images, labels, noise_flags
                )
                predictions = self.model(images)
            
            # Compute loss
            loss = self.noise_robust_loss(predictions, labels)
            
            # Apply curriculum weights
            weighted_loss = (loss * curriculum_weights).mean()
            
            # Backward pass
            self.optimizer.zero_grad()
            weighted_loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Compute metrics
            accuracy = (predictions.argmax(dim=1) == labels).float().mean()
            noise_ratio = sum(noise_flags) / len(noise_flags)
            
            # Update totals
            total_loss += weighted_loss.item()
            total_acc += accuracy.item()
            total_noise_ratio += noise_ratio
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{weighted_loss.item():.4f}',
                'Acc': f'{accuracy.item():.4f}',
                'Noise': f'{noise_ratio:.4f}'
            })
            
            # Log to wandb
            if self.use_wandb and batch_idx % 10 == 0:
                wandb.log({
                    'batch_loss': weighted_loss.item(),
                    'batch_accuracy': accuracy.item(),
                    'batch_noise_ratio': noise_ratio,
                    'learning_rate': self.optimizer.param_groups[0]['lr']
                })
        
        # Compute epoch metrics
        epoch_loss = total_loss / num_batches
        epoch_acc = total_acc / num_batches
        epoch_noise_ratio = total_noise_ratio / num_batches
        
        return {
            'loss': epoch_loss,
            'accuracy': epoch_acc,
            'noise_ratio': epoch_noise_ratio,
            'learning_rate': self.optimizer.param_groups[0]['lr']
        }
    
    def validate(
        self,
        val_loader: DataLoader,
        epoch: int
    ) -> Dict[str, float]:
        """
        Validate the model
        
        Args:
            val_loader: Validation data loader
            epoch: Current epoch
            
        Returns:
            Validation metrics
        """
        self.model.eval()
        
        total_loss = 0.0
        total_acc = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for images, labels, metadata in tqdm(val_loader, desc='Validation'):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                predictions = self.model(images)
                
                # Compute loss
                loss = F.cross_entropy(predictions, labels)
                
                # Compute accuracy
                accuracy = (predictions.argmax(dim=1) == labels).float().mean()
                
                total_loss += loss.item()
                total_acc += accuracy.item()
                num_batches += 1
        
        val_loss = total_loss / num_batches
        val_acc = total_acc / num_batches
        
        return {
            'loss': val_loss,
            'accuracy': val_acc
        }
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int,
        save_path: str = None
    ) -> Dict[str, List[float]]:
        """
        Main training loop
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of training epochs
            save_path: Path to save the best model
            
        Returns:
            Training history
        """
        best_val_acc = 0.0
        best_model_state = None
        
        logger.info(f"Starting training for {num_epochs} epochs")
        
        for epoch in range(num_epochs):
            start_time = time.time()
            
            # Training
            train_metrics = self.train_epoch(train_loader, epoch, num_epochs)
            
            # Validation
            val_metrics = self.validate(val_loader, epoch)
            
            # Update scheduler
            self.scheduler.step()
            
            # Update history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_acc'].append(train_metrics['accuracy'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_acc'].append(val_metrics['accuracy'])
            self.history['noise_ratio'].append(train_metrics['noise_ratio'])
            self.history['learning_rate'].append(train_metrics['learning_rate'])
            
            # Log epoch metrics
            epoch_time = time.time() - start_time
            logger.info(
                f"Epoch {epoch+1}/{num_epochs} - "
                f"Train Loss: {train_metrics['loss']:.4f}, "
                f"Train Acc: {train_metrics['accuracy']:.4f}, "
                f"Val Loss: {val_metrics['loss']:.4f}, "
                f"Val Acc: {val_metrics['accuracy']:.4f}, "
                f"Time: {epoch_time:.2f}s"
            )
            
            # Log to wandb
            if self.use_wandb:
                wandb.log({
                    'epoch': epoch,
                    'train_loss': train_metrics['loss'],
                    'train_accuracy': train_metrics['accuracy'],
                    'val_loss': val_metrics['loss'],
                    'val_accuracy': val_metrics['accuracy'],
                    'noise_ratio': train_metrics['noise_ratio'],
                    'learning_rate': train_metrics['learning_rate'],
                    'epoch_time': epoch_time
                })
            
            # Save best model
            if val_metrics['accuracy'] > best_val_acc:
                best_val_acc = val_metrics['accuracy']
                best_model_state = self.model.state_dict().copy()
                
                if save_path:
                    torch.save({
                        'model_state_dict': best_model_state,
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'scheduler_state_dict': self.scheduler.state_dict(),
                        'epoch': epoch,
                        'val_accuracy': best_val_acc,
                        'history': self.history
                    }, save_path)
                
                logger.info(f"New best model saved with validation accuracy: {best_val_acc:.4f}")
        
        # Load best model
        if best_model_state:
            self.model.load_state_dict(best_model_state)
        
        logger.info(f"Training completed. Best validation accuracy: {best_val_acc:.4f}")
        
        return self.history
    
    def plot_training_history(self, save_path: str = None):
        """Plot training history"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss plot
        axes[0, 0].plot(self.history['train_loss'], label='Train Loss')
        axes[0, 0].plot(self.history['val_loss'], label='Val Loss')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Accuracy plot
        axes[0, 1].plot(self.history['train_acc'], label='Train Acc')
        axes[0, 1].plot(self.history['val_acc'], label='Val Acc')
        axes[0, 1].set_title('Training and Validation Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Noise ratio plot
        axes[1, 0].plot(self.history['noise_ratio'])
        axes[1, 0].set_title('Detected Noise Ratio')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Noise Ratio')
        axes[1, 0].grid(True)
        
        # Learning rate plot
        axes[1, 1].plot(self.history['learning_rate'])
        axes[1, 1].set_title('Learning Rate Schedule')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def save_model(self, path: str):
        """Save the complete model"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'history': self.history,
            'num_classes': self.num_classes
        }, path)
        
        logger.info(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load a saved model"""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.history = checkpoint['history']
        
        logger.info(f"Model loaded from {path}")


def train_model(
    model_type: str,
    num_classes: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_epochs: int = 100,
    device: str = 'cuda',
    save_path: str = None,
    **kwargs
) -> AdvancedWeblySupervisedTrainer:
    """
    Train a model with webly supervised learning
    
    Args:
        model_type: Type of model to train
        num_classes: Number of output classes
        train_loader: Training data loader
        val_loader: Validation data loader
        num_epochs: Number of training epochs
        device: Device to use for training
        save_path: Path to save the model
        **kwargs: Additional training parameters
        
    Returns:
        Trained trainer instance
    """
    # Create model
    model = create_model(model_type, num_classes, **kwargs)
    
    # Create trainer
    trainer = AdvancedWeblySupervisedTrainer(
        model=model,
        num_classes=num_classes,
        device=device,
        **kwargs
    )
    
    # Train model
    trainer.train(train_loader, val_loader, num_epochs, save_path)
    
    return trainer


if __name__ == "__main__":
    # Test training components
    print("Testing training components...")
    
    # Create dummy model
    model = nn.Sequential(
        nn.Conv2d(3, 64, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(64, 100)
    )
    
    # Create trainer
    trainer = AdvancedWeblySupervisedTrainer(
        model=model,
        num_classes=100,
        device='cpu',
        use_wandb=False
    )
    
    print("Training components tested successfully!")

