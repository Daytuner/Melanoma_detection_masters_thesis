"""
model.py - Attention-Guided MobileNetV3 for Melanoma Classification
====================================================================

Master's Thesis: "Lightweight and Interpretable: An Attention-Guided Deep Learning 
                  Framework for Melanoma Detection"

This module implements:
- ChannelAttention: Squeeze-and-Excitation style channel attention
- SpatialAttention: Spatial attention using pooling and convolution
- CBAM: Convolutional Block Attention Module (Channel + Spatial)
- AttentionMobileNet: MobileNetV3-Small backbone with CBAM integration

References:
- CBAM: Woo et al., "CBAM: Convolutional Block Attention Module", ECCV 2018
- MobileNetV3: Howard et al., "Searching for MobileNetV3", ICCV 2019
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import MobileNet_V3_Small_Weights
from typing import Optional, Tuple


# =============================================================================
# CHANNEL ATTENTION MODULE
# =============================================================================

class ChannelAttention(nn.Module):
    """
    Channel Attention Module from CBAM.
    
    Computes channel-wise attention weights by:
    1. Global Average Pooling + Global Max Pooling
    2. Shared MLP (FC -> ReLU -> FC)
    3. Element-wise summation + Sigmoid
    
    Args:
        in_channels: Number of input channels
        reduction_ratio: Reduction ratio for the MLP hidden layer (default: 16)
    
    Shape:
        - Input: (B, C, H, W)
        - Output: (B, C, 1, 1)
    """
    
    def __init__(self, in_channels: int, reduction_ratio: int = 16):
        super(ChannelAttention, self).__init__()
        
        self.in_channels = in_channels
        self.reduction_ratio = reduction_ratio
        
        # Ensure reduced channels is at least 1
        reduced_channels = max(1, in_channels // reduction_ratio)
        
        # Shared MLP
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, reduced_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_channels, in_channels, bias=False)
        )
        
        # Global pooling layers
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        # Final activation
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for Channel Attention.
        
        Args:
            x: Input tensor of shape (B, C, H, W)
            
        Returns:
            Channel attention weights of shape (B, C, 1, 1)
        """
        batch_size, channels, _, _ = x.size()
        
        # Global Average Pooling: (B, C, H, W) -> (B, C, 1, 1) -> (B, C)
        avg_out = self.avg_pool(x).view(batch_size, channels)
        avg_out = self.mlp(avg_out)
        
        # Global Max Pooling: (B, C, H, W) -> (B, C, 1, 1) -> (B, C)
        max_out = self.max_pool(x).view(batch_size, channels)
        max_out = self.mlp(max_out)
        
        # Combine and apply sigmoid: (B, C) -> (B, C, 1, 1)
        attention = self.sigmoid(avg_out + max_out)
        attention = attention.view(batch_size, channels, 1, 1)
        
        return attention


# =============================================================================
# SPATIAL ATTENTION MODULE
# =============================================================================

class SpatialAttention(nn.Module):
    """
    Spatial Attention Module from CBAM.
    
    Computes spatial attention weights by:
    1. Channel-wise Average Pooling + Channel-wise Max Pooling
    2. Concatenation along channel dimension
    3. 7x7 Convolution + Sigmoid
    
    Args:
        kernel_size: Kernel size for the convolution (default: 7)
    
    Shape:
        - Input: (B, C, H, W)
        - Output: (B, 1, H, W)
    """
    
    def __init__(self, kernel_size: int = 7):
        super(SpatialAttention, self).__init__()
        
        self.kernel_size = kernel_size
        
        # Ensure kernel size is odd
        assert kernel_size % 2 == 1, "Kernel size must be odd"
        padding = kernel_size // 2
        
        # Convolution: 2 channels (avg + max) -> 1 channel
        self.conv = nn.Conv2d(
            in_channels=2,
            out_channels=1,
            kernel_size=kernel_size,
            padding=padding,
            bias=False
        )
        
        # Batch normalization for stability
        self.bn = nn.BatchNorm2d(1)
        
        # Final activation
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for Spatial Attention.
        
        Args:
            x: Input tensor of shape (B, C, H, W)
            
        Returns:
            Spatial attention weights of shape (B, 1, H, W)
        """
        # Channel-wise Average Pooling: (B, C, H, W) -> (B, 1, H, W)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        
        # Channel-wise Max Pooling: (B, C, H, W) -> (B, 1, H, W)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        
        # Concatenate: (B, 2, H, W)
        concat = torch.cat([avg_out, max_out], dim=1)
        
        # Convolution + BN + Sigmoid: (B, 2, H, W) -> (B, 1, H, W)
        attention = self.conv(concat)
        attention = self.bn(attention)
        attention = self.sigmoid(attention)
        
        return attention


# =============================================================================
# CONVOLUTIONAL BLOCK ATTENTION MODULE (CBAM)
# =============================================================================

class CBAM(nn.Module):
    """
    Convolutional Block Attention Module (CBAM).
    
    Sequentially applies Channel Attention and Spatial Attention:
    1. x' = x * ChannelAttention(x)
    2. x'' = x' * SpatialAttention(x')
    
    Args:
        in_channels: Number of input channels
        reduction_ratio: Reduction ratio for channel attention (default: 16)
        spatial_kernel_size: Kernel size for spatial attention (default: 7)
    
    Shape:
        - Input: (B, C, H, W)
        - Output: (B, C, H, W)
    
    Reference:
        Woo, S., Park, J., Lee, J.Y., & Kweon, I.S. (2018). 
        CBAM: Convolutional Block Attention Module. In ECCV.
    """
    
    def __init__(
        self, 
        in_channels: int, 
        reduction_ratio: int = 16,
        spatial_kernel_size: int = 7
    ):
        super(CBAM, self).__init__()
        
        self.in_channels = in_channels
        
        # Channel Attention
        self.channel_attention = ChannelAttention(
            in_channels=in_channels,
            reduction_ratio=reduction_ratio
        )
        
        # Spatial Attention
        self.spatial_attention = SpatialAttention(
            kernel_size=spatial_kernel_size
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for CBAM.
        
        Args:
            x: Input tensor of shape (B, C, H, W)
            
        Returns:
            Attention-refined features of shape (B, C, H, W)
        """
        # Apply Channel Attention
        ca_weights = self.channel_attention(x)
        x = x * ca_weights
        
        # Apply Spatial Attention
        sa_weights = self.spatial_attention(x)
        x = x * sa_weights
        
        return x


# =============================================================================
# ATTENTION-GUIDED MOBILENET V3
# =============================================================================

class AttentionMobileNet(nn.Module):
    """
    Attention-Guided MobileNetV3-Small for Melanoma Classification.
    
    Architecture:
    - Backbone: MobileNetV3-Small (pretrained on ImageNet)
    - Attention: CBAM module injected after feature extraction
    - Head: Custom classifier for 7-class skin lesion classification
    
    The CBAM module is inserted between the last convolutional layer
    and the global average pooling, allowing the model to focus on
    discriminative regions of the skin lesion images.
    
    Args:
        num_classes: Number of output classes (default: 7 for HAM10000)
        pretrained: Whether to use pretrained weights (default: True)
        freeze_backbone: Fraction of backbone layers to freeze (default: 0.5)
        dropout_rate: Dropout rate for classifier (default: 0.3)
        cbam_reduction: CBAM channel reduction ratio (default: 16)
    
    HAM10000 Classes:
        0: akiec - Actinic Keratoses
        1: bcc   - Basal Cell Carcinoma
        2: bkl   - Benign Keratosis
        3: df    - Dermatofibroma
        4: mel   - Melanoma
        5: nv    - Melanocytic Nevi
        6: vasc  - Vascular Lesions
    """
    
    # Class name mapping for HAM10000
    CLASS_NAMES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
    CLASS_DESCRIPTIONS = {
        'akiec': 'Actinic Keratoses',
        'bcc': 'Basal Cell Carcinoma',
        'bkl': 'Benign Keratosis',
        'df': 'Dermatofibroma',
        'mel': 'Melanoma',
        'nv': 'Melanocytic Nevi',
        'vasc': 'Vascular Lesions'
    }
    
    def __init__(
        self,
        num_classes: int = 7,
        pretrained: bool = True,
        freeze_backbone: float = 0.5,
        dropout_rate: float = 0.3,
        cbam_reduction: int = 16
    ):
        super(AttentionMobileNet, self).__init__()
        
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        
        # =====================================================================
        # 1. LOAD PRETRAINED MOBILENETV3-SMALL BACKBONE
        # =====================================================================
        if pretrained:
            weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
            backbone = models.mobilenet_v3_small(weights=weights)
            print("✅ Loaded MobileNetV3-Small with ImageNet pretrained weights")
        else:
            backbone = models.mobilenet_v3_small(weights=None)
            print("⚠️  Initialized MobileNetV3-Small without pretrained weights")
        
        # =====================================================================
        # 2. EXTRACT FEATURE LAYERS
        # =====================================================================
        # MobileNetV3 structure: features -> avgpool -> classifier
        # We keep only the feature extraction layers
        self.features = backbone.features
        
        # Get the number of output channels from the last conv layer
        # MobileNetV3-Small: 576 channels before pooling
        self.feature_channels = 576
        
        # =====================================================================
        # 3. INJECT CBAM ATTENTION MODULE
        # =====================================================================
        self.cbam = CBAM(
            in_channels=self.feature_channels,
            reduction_ratio=cbam_reduction,
            spatial_kernel_size=7
        )
        print(f"✅ CBAM module injected (channels={self.feature_channels}, reduction={cbam_reduction})")
        
        # =====================================================================
        # 4. GLOBAL AVERAGE POOLING
        # =====================================================================
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        
        # =====================================================================
        # 5. CUSTOM CLASSIFIER HEAD
        # =====================================================================
        self.classifier = nn.Sequential(
            nn.Linear(self.feature_channels, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, num_classes)
        )
        print(f"✅ Custom classifier head created ({self.feature_channels} -> 256 -> 128 -> {num_classes})")
        
        # =====================================================================
        # 6. FREEZE BACKBONE LAYERS (PARTIAL)
        # =====================================================================
        if freeze_backbone > 0:
            self._freeze_backbone(freeze_backbone)
        
        # Initialize classifier weights
        self._initialize_classifier()
    
    def _freeze_backbone(self, fraction: float = 0.5):
        """
        Freeze a fraction of the backbone layers.
        
        Args:
            fraction: Fraction of layers to freeze (0.0 to 1.0)
        """
        # Get all feature layers
        feature_modules = list(self.features.children())
        num_layers = len(feature_modules)
        freeze_until = int(num_layers * fraction)
        
        # Freeze layers
        frozen_count = 0
        for i, module in enumerate(feature_modules):
            if i < freeze_until:
                for param in module.parameters():
                    param.requires_grad = False
                frozen_count += 1
        
        print(f"✅ Frozen {frozen_count}/{num_layers} backbone layers ({fraction*100:.0f}%)")
    
    def _initialize_classifier(self):
        """Initialize classifier weights using Kaiming initialization."""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (B, 3, H, W)
            
        Returns:
            Class logits of shape (B, num_classes)
        """
        # Feature extraction: (B, 3, H, W) -> (B, 576, H', W')
        x = self.features(x)
        
        # CBAM attention: (B, 576, H', W') -> (B, 576, H', W')
        x = self.cbam(x)
        
        # Global average pooling: (B, 576, H', W') -> (B, 576, 1, 1)
        x = self.avgpool(x)
        
        # Flatten: (B, 576, 1, 1) -> (B, 576)
        x = torch.flatten(x, 1)
        
        # Classifier: (B, 576) -> (B, num_classes)
        x = self.classifier(x)
        
        return x
    
    def get_attention_maps(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get intermediate feature maps and attention weights.
        
        Useful for visualization and interpretability analysis.
        
        Args:
            x: Input tensor of shape (B, 3, H, W)
            
        Returns:
            Tuple of (features, channel_attention, spatial_attention)
        """
        # Feature extraction
        features = self.features(x)
        
        # Get channel attention weights
        ca_weights = self.cbam.channel_attention(features)
        
        # Apply channel attention
        features_ca = features * ca_weights
        
        # Get spatial attention weights
        sa_weights = self.cbam.spatial_attention(features_ca)
        
        return features, ca_weights, sa_weights
    
    def count_parameters(self) -> dict:
        """
        Count trainable and total parameters.
        
        Returns:
            Dictionary with parameter counts
        """
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = total - trainable
        
        return {
            'total': total,
            'trainable': trainable,
            'frozen': frozen,
            'trainable_pct': 100 * trainable / total
        }


# =============================================================================
# FACTORY FUNCTION
# =============================================================================

def create_model(
    num_classes: int = 7,
    pretrained: bool = True,
    freeze_backbone: float = 0.5,
    device: Optional[torch.device] = None
) -> AttentionMobileNet:
    """
    Factory function to create AttentionMobileNet model.
    
    Args:
        num_classes: Number of output classes
        pretrained: Use pretrained weights
        freeze_backbone: Fraction of backbone to freeze
        device: Device to move model to
        
    Returns:
        Initialized AttentionMobileNet model
    """
    model = AttentionMobileNet(
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone
    )
    
    if device is not None:
        model = model.to(device)
        print(f"✅ Model moved to {device}")
    
    # Print parameter summary
    params = model.count_parameters()
    print(f"\n📊 Model Parameters:")
    print(f"   Total:     {params['total']:,}")
    print(f"   Trainable: {params['trainable']:,} ({params['trainable_pct']:.1f}%)")
    print(f"   Frozen:    {params['frozen']:,}")
    
    return model


# =============================================================================
# TEST
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Testing AttentionMobileNet")
    print("=" * 70)
    
    # Create model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(num_classes=7, pretrained=True, device=device)
    
    # Test forward pass
    print("\n🧪 Testing forward pass...")
    dummy_input = torch.randn(4, 3, 224, 224).to(device)
    output = model(dummy_input)
    print(f"   Input shape:  {dummy_input.shape}")
    print(f"   Output shape: {output.shape}")
    
    # Test attention maps
    print("\n🧪 Testing attention map extraction...")
    features, ca, sa = model.get_attention_maps(dummy_input)
    print(f"   Features shape:          {features.shape}")
    print(f"   Channel attention shape: {ca.shape}")
    print(f"   Spatial attention shape: {sa.shape}")
    
    print("\n✅ All tests passed!")
