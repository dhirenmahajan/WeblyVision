"""
Advanced Evaluation Metrics for Fine-Grained Image Recognition
Implements comprehensive metrics for webly supervised learning evaluation
"""

import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
    classification_report, roc_auc_score, average_precision_score
)
from typing import Dict, List, Tuple, Optional, Union
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path
import json
import logging

logger = logging.getLogger(__name__)


class FineGrainedMetrics:
    """
    Comprehensive metrics for fine-grained image recognition evaluation
    """
    
    def __init__(self, num_classes: int, class_names: List[str] = None):
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class_{i}" for i in range(num_classes)]
        
        # Initialize metrics storage
        self.reset()
    
    def reset(self):
        """Reset all metrics"""
        self.predictions = []
        self.targets = []
        self.probabilities = []
        self.confidences = []
        self.metadata = []
    
    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        probabilities: torch.Tensor = None,
        metadata: List[Dict] = None
    ):
        """
        Update metrics with new batch
        
        Args:
            predictions: Model predictions [batch_size]
            targets: Ground truth labels [batch_size]
            probabilities: Prediction probabilities [batch_size, num_classes]
            metadata: Sample metadata
        """
        # Convert to numpy
        preds = predictions.cpu().numpy()
        targs = targets.cpu().numpy()
        
        self.predictions.extend(preds)
        self.targets.extend(targs)
        
        if probabilities is not None:
            probs = probabilities.cpu().numpy()
            self.probabilities.extend(probs)
            # Compute confidence scores
            confidences = np.max(probs, axis=1)
            self.confidences.extend(confidences)
        
        if metadata is not None:
            self.metadata.extend(metadata)
    
    def compute_metrics(self) -> Dict[str, float]:
        """
        Compute comprehensive evaluation metrics
        
        Returns:
            Dictionary of metrics
        """
        if not self.predictions:
            return {}
        
        # Convert to numpy arrays
        predictions = np.array(self.predictions)
        targets = np.array(self.targets)
        
        # Basic metrics
        accuracy = accuracy_score(targets, predictions)
        precision, recall, f1, support = precision_recall_fscore_support(
            targets, predictions, average='weighted'
        )
        
        # Per-class metrics
        precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
            targets, predictions, average='macro'
        )
        
        # Confusion matrix
        cm = confusion_matrix(targets, predictions)
        
        # Top-k accuracy
        top_k_metrics = {}
        if self.probabilities:
            probabilities = np.array(self.probabilities)
            for k in [2, 3, 5]:
                top_k_metrics[f'top_{k}_accuracy'] = self._compute_top_k_accuracy(
                    targets, probabilities, k
                )
        
        # Confidence-based metrics
        confidence_metrics = {}
        if self.confidences:
            confidences = np.array(self.confidences)
            confidence_metrics = self._compute_confidence_metrics(
                targets, predictions, confidences
            )
        
        # Noise robustness metrics
        noise_metrics = {}
        if self.metadata:
            noise_metrics = self._compute_noise_robustness_metrics()
        
        # Combine all metrics
        metrics = {
            'accuracy': accuracy,
            'precision_weighted': precision,
            'recall_weighted': recall,
            'f1_weighted': f1,
            'precision_macro': precision_macro,
            'recall_macro': recall_macro,
            'f1_macro': f1_macro,
            'confusion_matrix': cm,
            **top_k_metrics,
            **confidence_metrics,
            **noise_metrics
        }
        
        return metrics
    
    def _compute_top_k_accuracy(
        self,
        targets: np.ndarray,
        probabilities: np.ndarray,
        k: int
    ) -> float:
        """Compute top-k accuracy"""
        top_k_indices = np.argsort(probabilities, axis=1)[:, -k:]
        correct = np.array([target in top_k_indices[i] for i, target in enumerate(targets)])
        return correct.mean()
    
    def _compute_confidence_metrics(
        self,
        targets: np.ndarray,
        predictions: np.ndarray,
        confidences: np.ndarray
    ) -> Dict[str, float]:
        """Compute confidence-based metrics"""
        # Correct predictions
        correct = (targets == predictions)
        
        # Confidence for correct predictions
        correct_confidences = confidences[correct]
        incorrect_confidences = confidences[~correct]
        
        metrics = {
            'mean_confidence_correct': correct_confidences.mean() if len(correct_confidences) > 0 else 0,
            'mean_confidence_incorrect': incorrect_confidences.mean() if len(incorrect_confidences) > 0 else 0,
            'confidence_std': confidences.std(),
            'confidence_range': confidences.max() - confidences.min()
        }
        
        # Calibration metrics
        if len(correct_confidences) > 0 and len(incorrect_confidences) > 0:
            metrics['confidence_separation'] = correct_confidences.mean() - incorrect_confidences.mean()
        
        return metrics
    
    def _compute_noise_robustness_metrics(self) -> Dict[str, float]:
        """Compute noise robustness metrics"""
        if not self.metadata:
            return {}
        
        # Extract quality scores and confidences
        quality_scores = [meta.get('quality_score', 1.0) for meta in self.metadata]
        source_confidences = [meta.get('confidence', 1.0) for meta in self.metadata]
        
        # Performance on high vs low quality samples
        high_quality_mask = np.array(quality_scores) > 0.7
        low_quality_mask = np.array(quality_scores) <= 0.7
        
        if high_quality_mask.sum() > 0 and low_quality_mask.sum() > 0:
            high_quality_acc = accuracy_score(
                np.array(self.targets)[high_quality_mask],
                np.array(self.predictions)[high_quality_mask]
            )
            low_quality_acc = accuracy_score(
                np.array(self.targets)[low_quality_mask],
                np.array(self.predictions)[low_quality_mask]
            )
            
            return {
                'high_quality_accuracy': high_quality_acc,
                'low_quality_accuracy': low_quality_acc,
                'quality_robustness': high_quality_acc - low_quality_acc
            }
        
        return {}


class ModelComparator:
    """
    Compare multiple models on the same dataset
    """
    
    def __init__(self, models: Dict[str, nn.Module], device: str = 'cuda'):
        self.models = models
        self.device = device
        self.results = {}
    
    def evaluate_models(
        self,
        test_loader,
        model_names: List[str] = None
    ) -> Dict[str, Dict[str, float]]:
        """
        Evaluate multiple models on the same dataset
        
        Args:
            test_loader: Test data loader
            model_names: Names of models to evaluate
            
        Returns:
            Dictionary of results for each model
        """
        if model_names is None:
            model_names = list(self.models.keys())
        
        results = {}
        
        for model_name in model_names:
            if model_name not in self.models:
                logger.warning(f"Model {model_name} not found")
                continue
            
            logger.info(f"Evaluating model: {model_name}")
            
            # Create metrics evaluator
            metrics_evaluator = FineGrainedMetrics(
                num_classes=100,  # Assuming 100 classes
                class_names=[f"Class_{i}" for i in range(100)]
            )
            
            # Evaluate model
            model = self.models[model_name].to(self.device)
            model.eval()
            
            with torch.no_grad():
                for images, labels, metadata in test_loader:
                    images = images.to(self.device)
                    labels = labels.to(self.device)
                    
                    # Forward pass
                    outputs = model(images)
                    probabilities = torch.softmax(outputs, dim=1)
                    predictions = torch.argmax(outputs, dim=1)
                    
                    # Update metrics
                    metrics_evaluator.update(
                        predictions, labels, probabilities, metadata
                    )
            
            # Compute metrics
            model_metrics = metrics_evaluator.compute_metrics()
            results[model_name] = model_metrics
            
            logger.info(f"Model {model_name} - Accuracy: {model_metrics.get('accuracy', 0):.4f}")
        
        self.results = results
        return results
    
    def create_comparison_report(
        self,
        save_path: str = None
    ) -> pd.DataFrame:
        """
        Create a comparison report of all models
        
        Args:
            save_path: Path to save the report
            
        Returns:
            DataFrame with comparison results
        """
        if not self.results:
            logger.warning("No results to compare")
            return pd.DataFrame()
        
        # Create comparison DataFrame
        comparison_data = []
        
        for model_name, metrics in self.results.items():
            row = {'Model': model_name}
            row.update(metrics)
            comparison_data.append(row)
        
        df = pd.DataFrame(comparison_data)
        
        # Sort by accuracy
        df = df.sort_values('accuracy', ascending=False)
        
        if save_path:
            df.to_csv(save_path, index=False)
            logger.info(f"Comparison report saved to {save_path}")
        
        return df
    
    def plot_comparison(
        self,
        metrics: List[str] = None,
        save_path: str = None
    ):
        """
        Plot comparison of models
        
        Args:
            metrics: List of metrics to plot
            save_path: Path to save the plot
        """
        if not self.results:
            logger.warning("No results to plot")
            return
        
        if metrics is None:
            metrics = ['accuracy', 'f1_weighted', 'precision_macro', 'recall_macro']
        
        # Create comparison DataFrame
        df = self.create_comparison_report()
        
        # Plot metrics
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, metric in enumerate(metrics[:4]):
            if metric in df.columns:
                df.plot(x='Model', y=metric, kind='bar', ax=axes[i])
                axes[i].set_title(f'{metric.replace("_", " ").title()}')
                axes[i].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()


class AttentionVisualizer:
    """
    Visualize attention mechanisms in the model
    """
    
    def __init__(self, model: nn.Module, device: str = 'cuda'):
        self.model = model.to(device)
        self.device = device
        self.attention_maps = []
    
    def extract_attention_maps(
        self,
        images: torch.Tensor,
        layer_name: str = 'attention'
    ) -> torch.Tensor:
        """
        Extract attention maps from the model
        
        Args:
            images: Input images
            layer_name: Name of the attention layer
            
        Returns:
            Attention maps
        """
        self.model.eval()
        
        # Hook to extract attention maps
        attention_maps = []
        
        def hook_fn(module, input, output):
            attention_maps.append(output)
        
        # Register hook
        for name, module in self.model.named_modules():
            if layer_name in name.lower():
                module.register_forward_hook(hook_fn)
                break
        
        # Forward pass
        with torch.no_grad():
            _ = self.model(images)
        
        return attention_maps[0] if attention_maps else None
    
    def visualize_attention(
        self,
        images: torch.Tensor,
        attention_maps: torch.Tensor,
        save_path: str = None
    ):
        """
        Visualize attention maps
        
        Args:
            images: Original images
            attention_maps: Attention maps
            save_path: Path to save visualization
        """
        if attention_maps is None:
            logger.warning("No attention maps to visualize")
            return
        
        # Convert to numpy
        images_np = images.cpu().numpy()
        attention_np = attention_maps.cpu().numpy()
        
        # Create visualization
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        
        for i in range(min(4, images_np.shape[0])):
            # Original image
            img = images_np[i].transpose(1, 2, 0)
            img = (img - img.min()) / (img.max() - img.min())
            
            axes[0, i].imshow(img)
            axes[0, i].set_title(f'Original Image {i+1}')
            axes[0, i].axis('off')
            
            # Attention map
            attn = attention_np[i].mean(axis=0)  # Average across channels
            axes[1, i].imshow(attn, cmap='hot')
            axes[1, i].set_title(f'Attention Map {i+1}')
            axes[1, i].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()


def evaluate_model(
    model: nn.Module,
    test_loader,
    device: str = 'cuda',
    class_names: List[str] = None
) -> Dict[str, float]:
    """
    Evaluate a single model
    
    Args:
        model: Model to evaluate
        test_loader: Test data loader
        device: Device to use
        class_names: Names of classes
        
    Returns:
        Evaluation metrics
    """
    model = model.to(device)
    model.eval()
    
    # Create metrics evaluator
    num_classes = 100  # Assuming 100 classes
    metrics_evaluator = FineGrainedMetrics(
        num_classes=num_classes,
        class_names=class_names
    )
    
    with torch.no_grad():
        for images, labels, metadata in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            predictions = torch.argmax(outputs, dim=1)
            
            # Update metrics
            metrics_evaluator.update(
                predictions, labels, probabilities, metadata
            )
    
    # Compute final metrics
    metrics = metrics_evaluator.compute_metrics()
    
    return metrics


if __name__ == "__main__":
    # Test evaluation components
    print("Testing evaluation components...")
    
    # Create dummy data
    predictions = torch.randint(0, 10, (100,))
    targets = torch.randint(0, 10, (100,))
    probabilities = torch.randn(100, 10)
    probabilities = torch.softmax(probabilities, dim=1)
    
    # Test metrics
    metrics_evaluator = FineGrainedMetrics(num_classes=10)
    metrics_evaluator.update(predictions, targets, probabilities)
    
    results = metrics_evaluator.compute_metrics()
    print(f"Accuracy: {results.get('accuracy', 0):.4f}")
    print(f"F1 Score: {results.get('f1_weighted', 0):.4f}")
    
    print("Evaluation components tested successfully!")

