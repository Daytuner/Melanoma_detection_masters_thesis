# src/__init__.py
# Melanoma Detection Framework
# Master's Thesis: "Lightweight and Interpretable: An Attention-Guided Deep Learning Framework for Melanoma Detection"

from .model import ChannelAttention, SpatialAttention, CBAM, AttentionMobileNet
from .dataset import HAM10000Dataset, get_data_splits, get_transforms
from .utils import GradCAM, overlay_heatmap, visualize_gradcam

__version__ = "1.0.0"
__author__ = "Ayush"

__all__ = [
    # Model components
    "ChannelAttention",
    "SpatialAttention", 
    "CBAM",
    "AttentionMobileNet",
    # Dataset
    "HAM10000Dataset",
    "get_data_splits",
    "get_transforms",
    # Utils
    "GradCAM",
    "overlay_heatmap",
    "visualize_gradcam",
]
