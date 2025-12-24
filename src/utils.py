"""
utils.py - Grad-CAM and Visualization Utilities
================================================
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pathlib import Path
from typing import Optional, Tuple, Union
import matplotlib.pyplot as plt


class GradCAM:
    """
    Grad-CAM: Gradient-weighted Class Activation Mapping.
    
    Generates visual explanations for CNN predictions by highlighting
    important regions in the input image.
    """
    
    def __init__(self, model, target_layer):
        """
        Args:
            model: PyTorch model
            target_layer: Target layer for Grad-CAM (usually last conv layer)
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward and backward hooks on target layer."""
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)
    
    def generate(self, input_tensor: torch.Tensor, target_class: Optional[int] = None) -> np.ndarray:
        """
        Generate Grad-CAM heatmap.
        
        Args:
            input_tensor: Input image tensor (1, C, H, W)
            target_class: Target class index (None = use predicted class)
            
        Returns:
            Heatmap as numpy array (H, W) with values in [0, 1]
        """
        self.model.eval()
        
        # Forward pass
        output = self.model(input_tensor)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1
        output.backward(gradient=one_hot, retain_graph=True)
        
        # Compute weights (global average pooling of gradients)
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        
        # Weighted combination of activation maps
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        
        # Normalize
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam


def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """
    Overlay Grad-CAM heatmap on original image.
    
    Args:
        image: Original image (H, W, 3) in RGB, values [0, 255]
        heatmap: Grad-CAM heatmap (H', W'), values [0, 1]
        alpha: Overlay transparency
        
    Returns:
        Overlaid image (H, W, 3)
    """
    # Resize heatmap to match image
    heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    
    # Convert to colormap
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    # Overlay
    overlaid = np.uint8(alpha * heatmap_colored + (1 - alpha) * image)
    
    return overlaid


def visualize_gradcam(
    model,
    image_tensor: torch.Tensor,
    original_image: np.ndarray,
    target_layer,
    class_names: list,
    save_path: Optional[str] = None,
    target_class: Optional[int] = None
) -> Tuple[np.ndarray, int, float]:
    """
    Generate and visualize Grad-CAM for a single image.
    
    Args:
        model: PyTorch model
        image_tensor: Preprocessed image tensor (1, C, H, W)
        original_image: Original image as numpy array (H, W, 3)
        target_layer: Target layer for Grad-CAM
        class_names: List of class names
        save_path: Optional path to save visualization
        target_class: Optional target class (None = predicted)
        
    Returns:
        (overlaid_image, predicted_class, confidence)
    """
    device = next(model.parameters()).device
    image_tensor = image_tensor.to(device)
    
    # Get prediction
    model.eval()
    with torch.no_grad():
        output = model(image_tensor)
        probs = F.softmax(output, dim=1)
        pred_class = output.argmax(dim=1).item()
        confidence = probs[0, pred_class].item()
    
    # Generate Grad-CAM
    gradcam = GradCAM(model, target_layer)
    heatmap = gradcam.generate(image_tensor, target_class or pred_class)
    
    # Overlay
    if original_image.max() <= 1.0:
        original_image = (original_image * 255).astype(np.uint8)
    overlaid = overlay_heatmap(original_image, heatmap)
    
    # Save if path provided
    if save_path:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(original_image)
        axes[0].set_title("Original Image")
        axes[0].axis('off')
        
        axes[1].imshow(heatmap, cmap='jet')
        axes[1].set_title("Grad-CAM Heatmap")
        axes[1].axis('off')
        
        axes[2].imshow(overlaid)
        axes[2].set_title(f"Pred: {class_names[pred_class]} ({confidence*100:.1f}%)")
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"   Saved: {save_path}")
    
    return overlaid, pred_class, confidence


class EarlyStopping:
    """Early stopping to stop training when validation loss doesn't improve."""
    
    def __init__(self, patience: int = 7, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, val_score: float) -> bool:
        if self.best_score is None:
            self.best_score = val_score
        elif val_score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = val_score
            self.counter = 0
        return self.early_stop
