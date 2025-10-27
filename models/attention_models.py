"""
Advanced CNN Architectures with Attention Mechanisms for Fine-Grained Recognition
Implements state-of-the-art attention mechanisms for webly supervised learning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Dict, List, Tuple, Optional
import timm
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
import logging

logger = logging.getLogger(__name__)


class MultiHeadSelfAttention(nn.Module):
    """
    Multi-head self-attention mechanism for fine-grained feature learning
    """
    
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        
        # Generate Q, K, V
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Compute attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        # Apply attention to values
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        
        return x


class ChannelAttention(nn.Module):
    """
    Channel attention mechanism for feature refinement
    """
    
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        
        attention = self.sigmoid(avg_out + max_out)
        return x * attention


class SpatialAttention(nn.Module):
    """
    Spatial attention mechanism for spatial feature refinement
    """
    
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        
        attention = self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x * attention


class CBAM(nn.Module):
    """
    Convolutional Block Attention Module (CBAM)
    Combines channel and spatial attention
    """
    
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation block for channel attention
    """
    
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class FineGrainedAttention(nn.Module):
    """
    Fine-grained attention mechanism for distinguishing subtle differences
    """
    
    def __init__(self, in_channels: int, num_parts: int = 4):
        super().__init__()
        self.num_parts = num_parts
        self.in_channels = in_channels
        
        # Part attention modules
        self.part_attentions = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(in_channels, in_channels // 4, 1),
                nn.ReLU(),
                nn.Conv2d(in_channels // 4, 1, 1),
                nn.Sigmoid()
            ) for _ in range(num_parts)
        ])
        
        # Global attention
        self.global_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // 4, 1),
            nn.ReLU(),
            nn.Conv2d(in_channels // 4, 1, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        B, C, H, W = x.size()
        
        # Part-based attention
        part_attentions = []
        for i, part_attn in enumerate(self.part_attentions):
            attn = part_attn(x)
            part_attentions.append(attn)
        
        # Global attention
        global_attn = self.global_attention(x)
        
        # Combine attentions
        combined_attn = global_attn
        for part_attn in part_attentions:
            combined_attn = combined_attn + part_attn
        
        # Apply attention
        attended_x = x * combined_attn
        
        return attended_x, part_attentions


class EfficientNetWithAttention(nn.Module):
    """
    EfficientNet backbone with attention mechanisms for fine-grained recognition
    """
    
    def __init__(
        self,
        num_classes: int,
        model_name: str = 'efficientnet_b4',
        pretrained: bool = True,
        attention_type: str = 'cbam',
        dropout_rate: float = 0.3
    ):
        super().__init__()
        self.num_classes = num_classes
        self.attention_type = attention_type
        
        # Load pretrained backbone
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,  # Remove classifier
            global_pool=''
        )
        
        # Get feature dimensions
        self.feature_dim = self.backbone.num_features
        
        # Attention mechanisms
        if attention_type == 'cbam':
            self.attention = CBAM(self.feature_dim)
        elif attention_type == 'se':
            self.attention = SEBlock(self.feature_dim)
        elif attention_type == 'fine_grained':
            self.attention = FineGrainedAttention(self.feature_dim)
        else:
            self.attention = None
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Extract features
        features = self.backbone.forward_features(x)
        
        # Apply attention
        if self.attention is not None:
            if self.attention_type == 'fine_grained':
                features, _ = self.attention(features)
            else:
                features = self.attention(features)
        
        # Classify
        output = self.classifier(features)
        
        return output
    
    def _initialize_weights(self):
        """Initialize classifier weights"""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


class VisionTransformerWithAttention(nn.Module):
    """
    Vision Transformer with attention mechanisms for fine-grained recognition
    """
    
    def __init__(
        self,
        num_classes: int,
        model_name: str = 'vit_base_patch16_224',
        pretrained: bool = True,
        patch_size: int = 16,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        dropout_rate: float = 0.1
    ):
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        
        # Load pretrained ViT
        self.vit = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,  # Remove classifier
            global_pool=''
        )
        
        # Fine-grained attention
        self.fine_grained_attention = FineGrainedAttention(
            embed_dim, num_parts=4
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout_rate),
            nn.Linear(embed_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Extract features
        features = self.vit.forward_features(x)
        
        # Apply fine-grained attention
        attended_features, _ = self.fine_grained_attention(features)
        
        # Global average pooling
        pooled_features = attended_features.mean(dim=1)
        
        # Classify
        output = self.classifier(pooled_features)
        
        return output
    
    def _initialize_weights(self):
        """Initialize classifier weights"""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


class HybridAttentionModel(nn.Module):
    """
    Hybrid model combining CNN and Transformer with attention mechanisms
    """
    
    def __init__(
        self,
        num_classes: int,
        cnn_backbone: str = 'efficientnet_b4',
        vit_backbone: str = 'vit_base_patch16_224',
        pretrained: bool = True,
        fusion_method: str = 'concat'
    ):
        super().__init__()
        self.num_classes = num_classes
        self.fusion_method = fusion_method
        
        # CNN backbone
        self.cnn_backbone = timm.create_model(
            cnn_backbone,
            pretrained=pretrained,
            num_classes=0,
            global_pool=''
        )
        cnn_dim = self.cnn_backbone.num_features
        
        # ViT backbone
        self.vit_backbone = timm.create_model(
            vit_backbone,
            pretrained=pretrained,
            num_classes=0,
            global_pool=''
        )
        vit_dim = self.vit_backbone.num_features
        
        # Fusion layer
        if fusion_method == 'concat':
            fusion_dim = cnn_dim + vit_dim
        elif fusion_method == 'add':
            fusion_dim = cnn_dim
        else:
            fusion_dim = cnn_dim
        
        self.fusion_layer = nn.Sequential(
            nn.Linear(fusion_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # Attention mechanism
        self.attention = CBAM(512)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # CNN features
        cnn_features = self.cnn_backbone.forward_features(x)
        
        # ViT features
        vit_features = self.vit_backbone.forward_features(x)
        vit_features = vit_features.mean(dim=1).unsqueeze(-1).unsqueeze(-1)
        vit_features = vit_features.expand(-1, -1, cnn_features.size(2), cnn_features.size(3))
        
        # Fuse features
        if self.fusion_method == 'concat':
            fused_features = torch.cat([cnn_features, vit_features], dim=1)
        elif self.fusion_method == 'add':
            fused_features = cnn_features + vit_features
        else:
            fused_features = cnn_features
        
        # Apply fusion layer
        fused_features = self.fusion_layer(fused_features.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        
        # Apply attention
        attended_features = self.attention(fused_features)
        
        # Classify
        output = self.classifier(attended_features)
        
        return output


def create_model(
    model_type: str,
    num_classes: int,
    **kwargs
) -> nn.Module:
    """
    Factory function to create different model architectures
    
    Args:
        model_type: Type of model to create
        num_classes: Number of output classes
        **kwargs: Additional model parameters
        
    Returns:
        Initialized model
    """
    if model_type == 'efficientnet_attention':
        return EfficientNetWithAttention(num_classes, **kwargs)
    elif model_type == 'vit_attention':
        return VisionTransformerWithAttention(num_classes, **kwargs)
    elif model_type == 'hybrid_attention':
        return HybridAttentionModel(num_classes, **kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


if __name__ == "__main__":
    # Test model architectures
    print("Testing attention-based models...")
    
    # Test EfficientNet with attention
    model = EfficientNetWithAttention(
        num_classes=100,
        attention_type='cbam'
    )
    
    x = torch.randn(2, 3, 224, 224)
    output = model(x)
    print(f"EfficientNet with CBAM: {output.shape}")
    
    # Test ViT with attention
    model = VisionTransformerWithAttention(
        num_classes=100
    )
    
    output = model(x)
    print(f"ViT with attention: {output.shape}")
    
    # Test hybrid model
    model = HybridAttentionModel(
        num_classes=100,
        fusion_method='concat'
    )
    
    output = model(x)
    print(f"Hybrid model: {output.shape}")
    
    print("All models tested successfully!")

