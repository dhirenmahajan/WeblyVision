"""
Models package for Webly Supervised Fine-Grained Image Recognition
"""

from .attention_models import (
    EfficientNetWithAttention,
    VisionTransformerWithAttention,
    HybridAttentionModel,
    MultiHeadSelfAttention,
    ChannelAttention,
    SpatialAttention,
    CBAM,
    SEBlock,
    FineGrainedAttention,
    create_model
)

__all__ = [
    'EfficientNetWithAttention',
    'VisionTransformerWithAttention', 
    'HybridAttentionModel',
    'MultiHeadSelfAttention',
    'ChannelAttention',
    'SpatialAttention',
    'CBAM',
    'SEBlock',
    'FineGrainedAttention',
    'create_model'
]

