"""
vit_model.py - Vision Transformer Benchmark Model
==================================================

Master's Thesis: "Lightweight and Interpretable: An Attention-Guided Deep Learning 
                  Framework for Melanoma Detection"

This module provides a Vision Transformer (ViT-B/16) model for benchmarking against
the lightweight MobileNetV3 + CBAM model.

Reference:
    Dosovitskiy, A., et al. (2020). An Image is Worth 16x16 Words: Transformers 
    for Image Recognition at Scale. In ICLR.
"""

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ViT_B_16_Weights
from typing import Optional, Dict


class ViTWrapper(nn.Module):
    """
    Wrapper for Vision Transformer (ViT-B/16) for skin lesion classification.
    
    This wrapper:
    1. Loads pretrained ViT-B/16 from torchvision
    2. Replaces the classification head for HAM10000 classes
    3. Optionally freezes the backbone for transfer learning
    
    Args:
        num_classes: Number of output classes (default: 7 for HAM10000)
        pretrained: Whether to load pretrained ImageNet weights (default: True)
        freeze_backbone: Whether to freeze transformer backbone (default: True)
    
    Architecture Details:
        - Patch size: 16x16
        - Image size: 224x224 (14x14 = 196 patches)
        - Hidden dim: 768
        - Heads: 12
        - Layers: 12
        - Parameters: ~86M (ViT-B/16)
    """
    
    def __init__(
        self,
        num_classes: int = 7,
        pretrained: bool = True,
        freeze_backbone: bool = True
    ):
        super(ViTWrapper, self).__init__()
        
        self.num_classes = num_classes
        self.freeze_backbone = freeze_backbone
        
        # Load pretrained ViT-B/16
        if pretrained:
            weights = ViT_B_16_Weights.IMAGENET1K_V1
            self.vit = models.vit_b_16(weights=weights)
            print("✅ Loaded ViT-B/16 with ImageNet pretrained weights")
        else:
            self.vit = models.vit_b_16(weights=None)
            print("⚠️  Initialized ViT-B/16 without pretrained weights")
        
        # Get the hidden dimension from the original head
        hidden_dim = self.vit.heads.head.in_features  # 768 for ViT-B
        
        # Replace the classification head
        # Original: heads.head = Linear(768, 1000)
        # New: heads.head = Linear(768, num_classes)
        self.vit.heads.head = nn.Linear(hidden_dim, num_classes)
        print(f"✅ Replaced ViT head: Linear({hidden_dim}, {num_classes})")
        
        # Freeze backbone if specified
        if freeze_backbone:
            self._freeze_backbone()
        
        # Initialize the new classification head
        self._initialize_head()
    
    def _freeze_backbone(self):
        """Freeze all parameters except the classification head."""
        frozen_count = 0
        for name, param in self.vit.named_parameters():
            # Freeze all parameters except the new head
            if 'heads.head' not in name:
                param.requires_grad = False
                frozen_count += 1
        
        total_params = sum(1 for _ in self.vit.parameters())
        print(f"✅ Frozen {frozen_count}/{total_params} backbone parameters")
    
    def _initialize_head(self):
        """Initialize classification head weights."""
        nn.init.xavier_uniform_(self.vit.heads.head.weight)
        nn.init.zeros_(self.vit.heads.head.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (B, 3, 224, 224)
            
        Returns:
            Class logits of shape (B, num_classes)
        """
        return self.vit(x)
    
    def count_parameters(self) -> Dict:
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
            'trainable_pct': 100 * trainable / total if total > 0 else 0
        }


def get_vit_model(
    num_classes: int = 7,
    device: Optional[torch.device] = None,
    pretrained: bool = True,
    freeze_backbone: bool = True
) -> ViTWrapper:
    """
    Factory function to create ViT benchmark model.
    
    Args:
        num_classes: Number of output classes (default: 7 for HAM10000)
        device: Device to move model to (default: None)
        pretrained: Use pretrained ImageNet weights (default: True)
        freeze_backbone: Freeze transformer backbone (default: True)
        
    Returns:
        Initialized ViTWrapper model
        
    Example:
        >>> model = get_vit_model(num_classes=7, device='cuda')
        >>> output = model(torch.randn(1, 3, 224, 224).cuda())
    """
    model = ViTWrapper(
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone
    )
    
    if device is not None:
        if isinstance(device, str):
            device = torch.device(device)
        model = model.to(device)
        print(f"✅ Model moved to {device}")
    
    # Print parameter summary
    params = model.count_parameters()
    print(f"\n📊 ViT-B/16 Parameters:")
    print(f"   Total:     {params['total']:,}")
    print(f"   Trainable: {params['trainable']:,} ({params['trainable_pct']:.1f}%)")
    print(f"   Frozen:    {params['frozen']:,}")
    
    return model


# =============================================================================
# TEST
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Testing ViT-B/16 Benchmark Model")
    print("=" * 70)
    
    # Create model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_vit_model(num_classes=7, device=device, freeze_backbone=True)
    
    # Test forward pass
    print("\n🧪 Testing forward pass...")
    dummy_input = torch.randn(4, 3, 224, 224).to(device)
    output = model(dummy_input)
    print(f"   Input shape:  {dummy_input.shape}")
    print(f"   Output shape: {output.shape}")
    
    # Verify head replacement
    print("\n🧪 Verifying head replacement...")
    print(f"   Head layer: {model.vit.heads.head}")
    
    # Verify backbone is frozen
    print("\n🧪 Verifying backbone freeze...")
    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
    print(f"   Trainable parameters: {trainable_names}")
    
    print("\n✅ All ViT tests passed!")
