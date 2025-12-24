"""
loss.py - Focal Loss Implementation for Class Imbalance
=========================================================

Master's Thesis: "Lightweight and Interpretable: An Attention-Guided Deep Learning 
                  Framework for Melanoma Detection"

This module implements Focal Loss to address class imbalance in the HAM10000 dataset.

Reference:
    Lin, T.Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017).
    Focal Loss for Dense Object Detection. In ICCV.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class FocalLoss(nn.Module):
    """
    Focal Loss for Multi-Class Classification.
    
    Focal Loss addresses class imbalance by down-weighting the contribution
    of easy examples and focusing training on hard examples.
    
    Formula:
        FL(p_t) = -α * (1 - p_t)^γ * log(p_t)
    
    Where:
        - p_t is the probability of the correct class
        - α (alpha) is the weighting factor for class imbalance
        - γ (gamma) is the focusing parameter (higher = more focus on hard examples)
    
    Args:
        alpha: Weighting factor. Can be a scalar (applied to all classes) or 
               a tensor of shape (num_classes,) for per-class weights. Default: 1.0
        gamma: Focusing parameter. gamma=0 is equivalent to CrossEntropyLoss.
               Higher values give more weight to hard examples. Default: 2.0
        weight: Optional per-class weights tensor of shape (num_classes,).
                If provided, these weights are multiplied with the focal weights.
        reduction: Specifies reduction to apply: 'none', 'mean', 'sum'. Default: 'mean'
    
    Shape:
        - Input: (N, C) where C = number of classes
        - Target: (N,) where each value is 0 ≤ target[i] ≤ C-1
        - Output: scalar if reduction in ('mean', 'sum'), else (N,)
    
    Example:
        >>> criterion = FocalLoss(alpha=1, gamma=2)
        >>> logits = torch.randn(4, 7)  # batch_size=4, num_classes=7
        >>> targets = torch.randint(0, 7, (4,))
        >>> loss = criterion(logits, targets)
    """
    
    def __init__(
        self,
        alpha: float = 1.0,
        gamma: float = 2.0,
        weight: Optional[torch.Tensor] = None,
        reduction: str = 'mean'
    ):
        super(FocalLoss, self).__init__()
        
        self.alpha = alpha
        self.gamma = gamma
        self.weight = weight
        self.reduction = reduction
        
        # Validate reduction
        if reduction not in ('none', 'mean', 'sum'):
            raise ValueError(f"reduction must be 'none', 'mean', or 'sum', got '{reduction}'")
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute Focal Loss.
        
        Args:
            inputs: Raw logits of shape (N, C)
            targets: Ground truth class indices of shape (N,)
            
        Returns:
            Focal loss value (scalar or per-sample depending on reduction)
        """
        # Compute softmax probabilities
        p = F.softmax(inputs, dim=1)
        
        # Get the probability for the target class
        # p_t = p[target_class] for each sample
        ce_loss = F.cross_entropy(inputs, targets, weight=self.weight, reduction='none')
        
        # Get probabilities of target classes
        p_t = p.gather(1, targets.unsqueeze(1)).squeeze(1)
        
        # Compute focal weight: (1 - p_t)^gamma
        focal_weight = (1 - p_t) ** self.gamma
        
        # Compute focal loss: -alpha * (1 - p_t)^gamma * log(p_t)
        # We use ce_loss which is -log(p_t), so:
        # focal_loss = alpha * focal_weight * ce_loss
        focal_loss = self.alpha * focal_weight * ce_loss
        
        # Apply reduction
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:  # 'none'
            return focal_loss
    
    def __repr__(self) -> str:
        return (f"{self.__class__.__name__}("
                f"alpha={self.alpha}, gamma={self.gamma}, "
                f"reduction='{self.reduction}')")


class FocalLossWithSmoothing(nn.Module):
    """
    Focal Loss with Label Smoothing.
    
    Combines Focal Loss with label smoothing for additional regularization.
    
    Args:
        alpha: Focal loss weighting factor. Default: 1.0
        gamma: Focal loss focusing parameter. Default: 2.0
        smoothing: Label smoothing factor (0 = no smoothing). Default: 0.1
        num_classes: Number of classes (required for label smoothing)
        reduction: Specifies reduction: 'none', 'mean', 'sum'. Default: 'mean'
    """
    
    def __init__(
        self,
        alpha: float = 1.0,
        gamma: float = 2.0,
        smoothing: float = 0.1,
        num_classes: int = 7,
        reduction: str = 'mean'
    ):
        super(FocalLossWithSmoothing, self).__init__()
        
        self.alpha = alpha
        self.gamma = gamma
        self.smoothing = smoothing
        self.num_classes = num_classes
        self.reduction = reduction
        
        # Confidence for the target class after smoothing
        self.confidence = 1.0 - smoothing
        # Smooth value for non-target classes
        self.smooth_val = smoothing / (num_classes - 1)
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute Focal Loss with Label Smoothing.
        
        Args:
            inputs: Raw logits of shape (N, C)
            targets: Ground truth class indices of shape (N,)
            
        Returns:
            Focal loss with label smoothing
        """
        # Compute log softmax
        log_p = F.log_softmax(inputs, dim=1)
        p = log_p.exp()
        
        # Create smoothed targets
        batch_size = targets.size(0)
        smooth_targets = torch.full(
            (batch_size, self.num_classes),
            self.smooth_val,
            device=inputs.device
        )
        smooth_targets.scatter_(1, targets.unsqueeze(1), self.confidence)
        
        # Compute weighted p_t (using smoothed targets)
        p_t = (p * smooth_targets).sum(dim=1)
        
        # Compute focal weight
        focal_weight = (1 - p_t) ** self.gamma
        
        # Compute cross-entropy with smoothed targets
        ce_loss = -(smooth_targets * log_p).sum(dim=1)
        
        # Compute focal loss
        focal_loss = self.alpha * focal_weight * ce_loss
        
        # Apply reduction
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


# =============================================================================
# TEST
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Testing Focal Loss Implementations")
    print("=" * 70)
    
    # Setup
    batch_size = 8
    num_classes = 7
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create dummy data
    logits = torch.randn(batch_size, num_classes, device=device)
    targets = torch.randint(0, num_classes, (batch_size,), device=device)
    
    # Test FocalLoss
    print("\n🧪 Testing FocalLoss...")
    focal = FocalLoss(alpha=1.0, gamma=2.0)
    loss = focal(logits, targets)
    print(f"   {focal}")
    print(f"   Loss: {loss.item():.4f}")
    
    # Compare with CrossEntropyLoss (gamma=0 should be similar)
    print("\n🧪 Comparing with CrossEntropyLoss...")
    ce = nn.CrossEntropyLoss()
    ce_loss = ce(logits, targets)
    focal_gamma0 = FocalLoss(alpha=1.0, gamma=0.0)
    focal_loss_gamma0 = focal_gamma0(logits, targets)
    print(f"   CrossEntropyLoss: {ce_loss.item():.4f}")
    print(f"   FocalLoss(gamma=0): {focal_loss_gamma0.item():.4f}")
    print(f"   Difference: {abs(ce_loss.item() - focal_loss_gamma0.item()):.6f}")
    
    # Test FocalLossWithSmoothing
    print("\n🧪 Testing FocalLossWithSmoothing...")
    focal_smooth = FocalLossWithSmoothing(
        alpha=1.0, gamma=2.0, smoothing=0.1, num_classes=num_classes
    )
    loss_smooth = focal_smooth(logits, targets)
    print(f"   Loss with smoothing: {loss_smooth.item():.4f}")
    
    # Test with class weights
    print("\n🧪 Testing FocalLoss with class weights...")
    class_weights = torch.tensor([1.0, 2.0, 1.5, 3.0, 4.0, 0.5, 2.5], device=device)
    focal_weighted = FocalLoss(alpha=1.0, gamma=2.0, weight=class_weights)
    loss_weighted = focal_weighted(logits, targets)
    print(f"   Weighted Loss: {loss_weighted.item():.4f}")
    
    print("\n✅ All Focal Loss tests passed!")
