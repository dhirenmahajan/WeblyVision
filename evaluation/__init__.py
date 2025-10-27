"""
Evaluation package for Webly Supervised Fine-Grained Image Recognition
"""

from .metrics import (
    FineGrainedMetrics,
    ModelComparator,
    AttentionVisualizer,
    evaluate_model
)

__all__ = [
    'FineGrainedMetrics',
    'ModelComparator',
    'AttentionVisualizer',
    'evaluate_model'
]

