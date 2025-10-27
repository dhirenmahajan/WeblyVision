#!/usr/bin/env python3
"""
Main Training Script for Webly Supervised Fine-Grained Image Recognition
Demonstrates advanced machine learning techniques for handling noisy web data
"""

# Crafted with Dhiren Mahajan's project goals in mind, so the flow stays readable for future teammates.

import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import wandb
from pathlib import Path
import logging
import json
from typing import Dict, List, Tuple, Optional
import time
from tqdm import tqdm

# Import project modules
from data.data_loader import WeblySupervisedDataLoader, create_sample_data
from models.attention_models import create_model
from training.trainer import AdvancedWeblySupervisedTrainer
from evaluation.metrics import FineGrainedMetrics, evaluate_model

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Train Webly Supervised Fine-Grained Image Recognition Model"
    )
    
    # Model arguments
    parser.add_argument(
        '--model_type',
        type=str,
        default='efficientnet_attention',
        choices=['efficientnet_attention', 'vit_attention', 'hybrid_attention'],
        help='Model architecture to use'
    )
    parser.add_argument(
        '--num_classes',
        type=int,
        default=100,
        help='Number of output classes'
    )
    parser.add_argument(
        '--pretrained',
        action='store_true',
        default=True,
        help='Use pretrained weights'
    )
    
    # Dataset arguments
    parser.add_argument(
        '--dataset',
        type=str,
        default='webinat',
        choices=['webinat', 'webfg'],
        help='Dataset to use'
    )
    parser.add_argument(
        '--data_dir',
        type=str,
        default='./data',
        help='Path to dataset directory'
    )
    parser.add_argument(
        '--image_size',
        type=int,
        default=224,
        help='Input image size'
    )
    
    # Training arguments
    parser.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=32,
        help='Batch size for training'
    )
    parser.add_argument(
        '--learning_rate',
        type=float,
        default=1e-4,
        help='Learning rate'
    )
    parser.add_argument(
        '--weight_decay',
        type=float,
        default=1e-4,
        help='Weight decay'
    )
    parser.add_argument(
        '--num_workers',
        type=int,
        default=4,
        help='Number of data loader workers'
    )
    
    # Noise handling arguments
    parser.add_argument(
        '--noise_ratio',
        type=float,
        default=0.3,
        help='Expected noise ratio in dataset'
    )
    parser.add_argument(
        '--noise_handling',
        action='store_true',
        default=True,
        help='Enable noise handling techniques'
    )
    parser.add_argument(
        '--confidence_threshold',
        type=float,
        default=0.7,
        help='Confidence threshold for noise detection'
    )
    
    # System arguments
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device to use for training'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed'
    )
    
    # Logging arguments
    parser.add_argument(
        '--use_wandb',
        action='store_true',
        default=True,
        help='Use Weights & Biases for logging'
    )
    parser.add_argument(
        '--project_name',
        type=str,
        default='webly-supervised-fine-grained',
        help='W&B project name'
    )
    parser.add_argument(
        '--save_path',
        type=str,
        default='./checkpoints',
        help='Path to save model checkpoints'
    )
    parser.add_argument(
        '--log_interval',
        type=int,
        default=10,
        help='Logging interval'
    )
    
    return parser.parse_args()


def setup_environment(args):
    """Setup training environment"""
    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Set device
    device = torch.device(args.device)
    logger.info(f"Using device: {device}")
    
    # Create directories
    Path(args.save_path).mkdir(parents=True, exist_ok=True)
    Path(args.data_dir).mkdir(parents=True, exist_ok=True)
    
    # Initialize wandb
    if args.use_wandb:
        wandb.init(
            project=args.project_name,
            config=vars(args),
            name=f"{args.model_type}_{args.dataset}_{args.epochs}epochs"
        )
    
    return device


def prepare_data(args):
    """Prepare data loaders"""
    logger.info("Preparing data loaders...")
    
    # Create sample data if it doesn't exist
    create_sample_data(args.data_dir, num_samples=1000)
    
    # Create data loader
    data_loader = WeblySupervisedDataLoader(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    # Get data loaders
    train_loader, val_loader, test_loader = data_loader.get_dataloaders(
        dataset_name=args.dataset,
        image_size=args.image_size,
        noise_handling=args.noise_handling
    )
    
    logger.info(f"Train samples: {len(train_loader.dataset)}")
    logger.info(f"Validation samples: {len(val_loader.dataset)}")
    logger.info(f"Test samples: {len(test_loader.dataset)}")
    
    return train_loader, val_loader, test_loader


def create_model_and_trainer(args, device):
    """Create model and trainer"""
    logger.info(f"Creating {args.model_type} model...")
    
    # Create model
    model = create_model(
        model_type=args.model_type,
        num_classes=args.num_classes,
        pretrained=args.pretrained
    )
    
    # Create trainer
    trainer = AdvancedWeblySupervisedTrainer(
        model=model,
        num_classes=args.num_classes,
        device=device,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        noise_ratio=args.noise_ratio,
        use_wandb=args.use_wandb,
        project_name=args.project_name
    )
    
    return trainer


def train_model(trainer, train_loader, val_loader, args):
    """Train the model"""
    logger.info("Starting training...")
    
    # Save path
    save_path = Path(args.save_path) / f"{args.model_type}_{args.dataset}_best.pth"
    
    # Train model
    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs,
        save_path=str(save_path)
    )
    
    # Plot training history
    plot_path = Path(args.save_path) / f"{args.model_type}_{args.dataset}_history.png"
    trainer.plot_training_history(save_path=str(plot_path))
    
    return history


def evaluate_model_comprehensive(trainer, test_loader, args):
    """Comprehensive model evaluation"""
    logger.info("Evaluating model...")
    
    # Evaluate model
    metrics = evaluate_model(
        model=trainer.model,
        test_loader=test_loader,
        device=args.device,
        class_names=[f"Class_{i}" for i in range(args.num_classes)]
    )
    
    # Log metrics
    logger.info("Evaluation Results:")
    for metric, value in metrics.items():
        if isinstance(value, (int, float)):
            logger.info(f"  {metric}: {value:.4f}")
    
    # Save metrics
    metrics_path = Path(args.save_path) / f"{args.model_type}_{args.dataset}_metrics.json"
    with open(metrics_path, 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        serializable_metrics = {}
        for key, value in metrics.items():
            if isinstance(value, np.ndarray):
                serializable_metrics[key] = value.tolist()
            else:
                serializable_metrics[key] = value
        json.dump(serializable_metrics, f, indent=2)
    
    return metrics


def main():
    """Main training function"""
    # Parse arguments
    args = parse_args()
    
    # Setup environment
    device = setup_environment(args)
    
    # Prepare data
    train_loader, val_loader, test_loader = prepare_data(args)
    
    # Create model and trainer
    trainer = create_model_and_trainer(args, device)
    
    # Train model
    history = train_model(trainer, train_loader, val_loader, args)
    
    # Evaluate model
    metrics = evaluate_model_comprehensive(trainer, test_loader, args)
    
    # Save final model
    final_model_path = Path(args.save_path) / f"{args.model_type}_{args.dataset}_final.pth"
    trainer.save_model(str(final_model_path))
    
    # Log final results
    logger.info("Training completed successfully!")
    logger.info(f"Best validation accuracy: {max(history['val_acc']):.4f}")
    logger.info(f"Final test accuracy: {metrics.get('accuracy', 0):.4f}")
    
    # Close wandb
    if args.use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()

