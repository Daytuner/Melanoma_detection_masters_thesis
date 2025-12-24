"""
main.py - Entry Point for Melanoma Classification Project
==========================================================

Master's Thesis: "Lightweight and Interpretable: An Attention-Guided Deep Learning 
                  Framework for Melanoma Detection"

Usage:
    python main.py

This script:
1. Loads and prepares data
2. Initializes the AttentionMobileNet model
3. Trains for 15 epochs
4. Loads best model and runs Grad-CAM on test images
5. Saves visualizations to outputs/
"""

import os
import sys
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.model import AttentionMobileNet, create_model
from src.dataset import get_data_splits, denormalize, CLASS_NAMES
from src.utils import GradCAM, visualize_gradcam
from train import train_model, plot_training_history


# =============================================================================
# CONFIGURATION
# =============================================================================

CONFIG = {
    # Paths
    'data_dir': './data/ham10000',
    'csv_file': 'HAM10000_metadata.csv',
    'image_dirs': ['HAM10000_images_part_1', 'HAM10000_images_part_2'],
    'output_dir': './outputs',
    'model_dir': './models',
    
    # Data
    'batch_size': 32,
    'num_workers': 4,
    'image_size': 224,
    'val_split': 0.15,
    'test_split': 0.15,
    
    # Model
    'num_classes': 7,
    'freeze_backbone': 0.5,
    'dropout_rate': 0.3,
    
    # Training
    'num_epochs': 15,
    'learning_rate': 0.0001,
    'weight_decay': 1e-5,
    
    # Reproducibility
    'seed': 42,
    
    # Grad-CAM
    'num_gradcam_samples': 5,
}


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    """Main entry point."""
    
    print("=" * 70)
    print("🔬 MELANOMA CLASSIFICATION WITH ATTENTION-GUIDED MOBILENET")
    print("=" * 70)
    print("Master's Thesis: Lightweight and Interpretable Deep Learning")
    print("=" * 70)
    
    # Set seed
    set_seed(CONFIG['seed'])
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n📱 Device: {device}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
    
    # ==========================================================================
    # STEP 1: SETUP PATHS
    # ==========================================================================
    print("\n" + "=" * 70)
    print("📁 STEP 1: Setting up paths")
    print("=" * 70)
    
    data_dir = Path(CONFIG['data_dir'])
    csv_path = data_dir / CONFIG['csv_file']
    image_dirs = [data_dir / d for d in CONFIG['image_dirs']]
    output_dir = Path(CONFIG['output_dir'])
    model_dir = Path(CONFIG['model_dir'])
    
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"   Data dir:   {data_dir}")
    print(f"   CSV file:   {csv_path}")
    print(f"   Output dir: {output_dir}")
    print(f"   Model dir:  {model_dir}")
    
    # Validate paths
    if not csv_path.exists():
        print(f"\n❌ ERROR: Dataset not found at {csv_path}")
        print("   Please download HAM10000 dataset and place it in ./data/")
        return
    
    # ==========================================================================
    # STEP 2: LOAD DATA
    # ==========================================================================
    print("\n" + "=" * 70)
    print("📊 STEP 2: Loading data")
    print("=" * 70)
    
    train_loader, val_loader, test_loader = get_data_splits(
        csv_path=csv_path,
        image_dirs=image_dirs,
        val_split=CONFIG['val_split'],
        test_split=CONFIG['test_split'],
        batch_size=CONFIG['batch_size'],
        num_workers=CONFIG['num_workers'],
        image_size=CONFIG['image_size'],
        random_seed=CONFIG['seed']
    )
    
    # ==========================================================================
    # STEP 3: INITIALIZE MODEL
    # ==========================================================================
    print("\n" + "=" * 70)
    print("🧠 STEP 3: Initializing model")
    print("=" * 70)
    
    model = create_model(
        num_classes=CONFIG['num_classes'],
        pretrained=True,
        freeze_backbone=CONFIG['freeze_backbone'],
        device=device
    )
    
    # ==========================================================================
    # STEP 4: SETUP LOSS & OPTIMIZER
    # ==========================================================================
    print("\n" + "=" * 70)
    print("⚙️ STEP 4: Setting up loss & optimizer")
    print("=" * 70)
    
    # Get class weights for imbalanced learning
    criterion = nn.CrossEntropyLoss()
    
    optimizer = optim.Adam(
        model.parameters(),
        lr=CONFIG['learning_rate'],
        weight_decay=CONFIG['weight_decay']
    )
    
    print(f"   Loss: CrossEntropyLoss")
    print(f"   Optimizer: Adam (lr={CONFIG['learning_rate']})")
    
    # ==========================================================================
    # STEP 5: TRAIN
    # ==========================================================================
    print("\n" + "=" * 70)
    print("🚀 STEP 5: Training")
    print("=" * 70)
    
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        num_epochs=CONFIG['num_epochs'],
        device=device,
        save_dir=str(model_dir),
        model_name='best_model.pth'
    )
    
    # Plot training curves
    plot_training_history(history, save_path=str(output_dir / 'training_curves.png'))
    
    # ==========================================================================
    # STEP 6: LOAD BEST MODEL
    # ==========================================================================
    print("\n" + "=" * 70)
    print("📦 STEP 6: Loading best model")
    print("=" * 70)
    
    checkpoint = torch.load(model_dir / 'best_model.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"   Loaded best model from epoch {checkpoint['epoch']}")
    print(f"   Validation Accuracy: {checkpoint['val_accuracy']:.2f}%")
    
    # ==========================================================================
    # STEP 7: GRAD-CAM VISUALIZATION
    # ==========================================================================
    print("\n" + "=" * 70)
    print("🔍 STEP 7: Generating Grad-CAM visualizations")
    print("=" * 70)
    
    # Get target layer (last conv layer before pooling)
    target_layer = model.features[-1]
    
    # Get random test samples
    test_dataset = test_loader.dataset
    indices = random.sample(range(len(test_dataset)), CONFIG['num_gradcam_samples'])
    
    gradcam_dir = output_dir / 'gradcam'
    gradcam_dir.mkdir(exist_ok=True)
    
    print(f"   Generating {CONFIG['num_gradcam_samples']} Grad-CAM visualizations...")
    
    for i, idx in enumerate(indices):
        # Get sample
        image_tensor, true_label = test_dataset[idx]
        image_tensor = image_tensor.unsqueeze(0)
        
        # Get original image (denormalized)
        original = denormalize(image_tensor.squeeze()).permute(1, 2, 0).numpy()
        original = (original * 255).astype(np.uint8)
        
        # Generate Grad-CAM
        save_path = gradcam_dir / f'gradcam_sample_{i+1}.png'
        
        overlaid, pred_class, conf = visualize_gradcam(
            model=model,
            image_tensor=image_tensor,
            original_image=original,
            target_layer=target_layer,
            class_names=CLASS_NAMES,
            save_path=str(save_path)
        )
        
        true_name = CLASS_NAMES[true_label]
        pred_name = CLASS_NAMES[pred_class]
        status = "✅" if true_label == pred_class else "❌"
        print(f"   {status} Sample {i+1}: True={true_name}, Pred={pred_name} ({conf*100:.1f}%)")
    
    # ==========================================================================
    # DONE
    # ==========================================================================
    print("\n" + "=" * 70)
    print("✅ ALL DONE!")
    print("=" * 70)
    print(f"\n📁 Outputs saved to: {output_dir.absolute()}")
    print(f"   - training_curves.png")
    print(f"   - gradcam/gradcam_sample_*.png")
    print(f"\n📦 Model saved to: {model_dir.absolute()}")
    print(f"   - best_model.pth")


if __name__ == "__main__":
    main()
