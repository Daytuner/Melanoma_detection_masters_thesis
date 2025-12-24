"""
train_advanced.py - Advanced Training with Focal Loss + TTA
============================================================

Master's Thesis: "Lightweight and Interpretable: An Attention-Guided Deep Learning 
                  Framework for Melanoma Detection"

This is the upgraded training script featuring:
1. Focal Loss for handling class imbalance
2. Test-Time Augmentation (TTA) for improved validation accuracy
3. Learning rate scheduling with warmup
4. Comprehensive logging and visualization

Usage:
    python train_advanced.py
"""

import os
import time
import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR
from tqdm import tqdm
import matplotlib.pyplot as plt

# Local imports
from src.model import AttentionMobileNet, create_model
from src.dataset import get_data_splits, CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD
from src.loss import FocalLoss
from src.utils import EarlyStopping


# =============================================================================
# TEST-TIME AUGMENTATION (TTA)
# =============================================================================

class TTAPredictor:
    """
    Test-Time Augmentation for improved predictions.
    
    Applies multiple augmentations at test time and averages the predictions:
    1. Original image
    2. Horizontal flip
    3. Vertical flip
    
    This typically improves accuracy by 1-3%.
    """
    
    def __init__(self, model: nn.Module, device: torch.device):
        self.model = model
        self.device = device
    
    def predict(self, images: torch.Tensor) -> torch.Tensor:
        """
        Apply TTA and return averaged probabilities.
        
        Args:
            images: Batch of images (B, C, H, W)
            
        Returns:
            Averaged probabilities (B, num_classes)
        """
        self.model.eval()
        
        with torch.no_grad():
            # Original prediction
            logits_original = self.model(images)
            probs_original = F.softmax(logits_original, dim=1)
            
            # Horizontal flip prediction
            images_hflip = torch.flip(images, dims=[3])  # Flip width dimension
            logits_hflip = self.model(images_hflip)
            probs_hflip = F.softmax(logits_hflip, dim=1)
            
            # Vertical flip prediction
            images_vflip = torch.flip(images, dims=[2])  # Flip height dimension
            logits_vflip = self.model(images_vflip)
            probs_vflip = F.softmax(logits_vflip, dim=1)
            
            # Average probabilities
            avg_probs = (probs_original + probs_hflip + probs_vflip) / 3.0
        
        return avg_probs


# =============================================================================
# TRAINING FUNCTIONS
# =============================================================================

def train_one_epoch(
    model: nn.Module,
    train_loader,
    criterion: nn.Module,
    optimizer,
    device: torch.device,
    epoch: int,
    num_epochs: int,
    scheduler=None
) -> Tuple[float, float]:
    """
    Train for one epoch with progress bar.
    
    Args:
        model: PyTorch model
        train_loader: Training DataLoader
        criterion: Loss function (FocalLoss)
        optimizer: Optimizer
        device: Training device
        epoch: Current epoch (0-indexed)
        num_epochs: Total epochs
        scheduler: Optional learning rate scheduler
        
    Returns:
        (average_loss, accuracy)
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]", ncols=110)
    
    for batch_idx, (images, labels) in enumerate(pbar):
        images, labels = images.to(device), labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Step scheduler if using OneCycleLR
        if scheduler is not None and isinstance(scheduler, OneCycleLR):
            scheduler.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        # Update progress bar
        current_lr = optimizer.param_groups[0]['lr']
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100*correct/total:.2f}%',
            'lr': f'{current_lr:.2e}'
        })
    
    avg_loss = running_loss / len(train_loader)
    accuracy = 100 * correct / total
    
    return avg_loss, accuracy


def validate_with_tta(
    model: nn.Module,
    val_loader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    num_epochs: int,
    use_tta: bool = True
) -> Tuple[float, float, float]:
    """
    Validate with optional Test-Time Augmentation.
    
    Args:
        model: PyTorch model
        val_loader: Validation DataLoader
        criterion: Loss function
        device: Device
        epoch: Current epoch
        num_epochs: Total epochs
        use_tta: Whether to use TTA
        
    Returns:
        (average_loss, accuracy_no_tta, accuracy_with_tta)
    """
    model.eval()
    running_loss = 0.0
    correct_no_tta = 0
    correct_tta = 0
    total = 0
    
    tta_predictor = TTAPredictor(model, device) if use_tta else None
    
    pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]  ", ncols=110)
    
    with torch.no_grad():
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            # Standard prediction (for loss calculation)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            
            # Accuracy without TTA
            _, predicted_no_tta = outputs.max(1)
            correct_no_tta += predicted_no_tta.eq(labels).sum().item()
            
            # Accuracy with TTA
            if use_tta:
                avg_probs = tta_predictor.predict(images)
                _, predicted_tta = avg_probs.max(1)
                correct_tta += predicted_tta.eq(labels).sum().item()
            else:
                correct_tta = correct_no_tta
            
            total += labels.size(0)
            
            # Update progress bar
            acc_display = 100 * correct_tta / total if use_tta else 100 * correct_no_tta / total
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{acc_display:.2f}%',
                'tta': 'ON' if use_tta else 'OFF'
            })
    
    avg_loss = running_loss / len(val_loader)
    acc_no_tta = 100 * correct_no_tta / total
    acc_tta = 100 * correct_tta / total if use_tta else acc_no_tta
    
    return avg_loss, acc_no_tta, acc_tta


def train_model_advanced(
    model: nn.Module,
    train_loader,
    val_loader,
    criterion: nn.Module,
    optimizer,
    num_epochs: int = 30,
    device: Optional[torch.device] = None,
    save_dir: str = 'models',
    model_name: str = 'best_model_focal.pth',
    use_tta: bool = True,
    patience: int = 10
) -> Dict:
    """
    Advanced training loop with Focal Loss and TTA.
    
    Args:
        model: PyTorch model
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
        criterion: Focal Loss criterion
        optimizer: Optimizer
        num_epochs: Number of epochs
        device: Training device
        save_dir: Directory to save checkpoints
        model_name: Checkpoint filename
        use_tta: Whether to use Test-Time Augmentation
        patience: Early stopping patience
        
    Returns:
        Training history dictionary
    """
    if device is None:
        device = next(model.parameters()).device
    
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    checkpoint_path = save_path / model_name
    
    # Learning rate scheduler (Cosine Annealing)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)
    
    # Early stopping
    early_stopping = EarlyStopping(patience=patience, min_delta=0.001)
    
    # History tracking
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc_no_tta': [], 'val_acc_tta': [],
        'learning_rate': []
    }
    
    best_val_acc = 0.0
    
    # Print training configuration
    print("\n" + "=" * 80)
    print("🚀 ADVANCED TRAINING WITH FOCAL LOSS + TTA")
    print("=" * 80)
    print(f"   Device: {device}")
    print(f"   Epochs: {num_epochs}")
    print(f"   Train batches: {len(train_loader)}")
    print(f"   Val batches: {len(val_loader)}")
    print(f"   Loss: {criterion}")
    print(f"   TTA: {'Enabled' if use_tta else 'Disabled'}")
    print(f"   Early Stopping: patience={patience}")
    print(f"   Save path: {checkpoint_path}")
    print("-" * 80)
    
    for epoch in range(num_epochs):
        start_time = time.time()
        current_lr = optimizer.param_groups[0]['lr']
        
        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, num_epochs
        )
        
        # Validate with TTA
        val_loss, val_acc_no_tta, val_acc_tta = validate_with_tta(
            model, val_loader, criterion, device, epoch, num_epochs, use_tta=use_tta
        )
        
        # Step scheduler
        scheduler.step()
        
        # Record history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc_no_tta'].append(val_acc_no_tta)
        history['val_acc_tta'].append(val_acc_tta)
        history['learning_rate'].append(current_lr)
        
        epoch_time = time.time() - start_time
        
        # Print epoch summary
        print(f"\n📊 Epoch {epoch+1}/{num_epochs} Summary:")
        print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"   Val Loss:   {val_loss:.4f} | Val Acc (no TTA): {val_acc_no_tta:.2f}%")
        if use_tta:
            print(f"   Val Acc (TTA): {val_acc_tta:.2f}% (+{val_acc_tta - val_acc_no_tta:.2f}%)")
        print(f"   LR: {current_lr:.2e} | Time: {epoch_time:.1f}s")
        
        # Use TTA accuracy for best model selection
        val_acc_for_comparison = val_acc_tta if use_tta else val_acc_no_tta
        
        # Save best model
        if val_acc_for_comparison > best_val_acc:
            best_val_acc = val_acc_for_comparison
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_accuracy': val_acc_for_comparison,
                'val_accuracy_no_tta': val_acc_no_tta,
                'val_loss': val_loss,
                'history': history,
            }, checkpoint_path)
            print(f"   ✅ Best model saved! (Val Acc: {val_acc_for_comparison:.2f}%)")
        
        # Early stopping check
        if early_stopping(val_acc_for_comparison):
            print(f"\n⚠️  Early stopping triggered at epoch {epoch+1}")
            break
        
        print("-" * 80)
    
    # Training complete
    print("\n" + "=" * 80)
    print("✅ TRAINING COMPLETE!")
    print("=" * 80)
    print(f"   Best Val Accuracy: {best_val_acc:.2f}%")
    print(f"   Model saved: {checkpoint_path}")
    
    return history


def plot_advanced_training_history(history: Dict, save_path: str = 'outputs/training_curves_focal.png'):
    """Plot training curves including TTA comparison."""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss
    axes[0, 0].plot(epochs, history['train_loss'], 'b-o', label='Train Loss', markersize=4)
    axes[0, 0].plot(epochs, history['val_loss'], 'r-s', label='Val Loss', markersize=4)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training & Validation Loss (Focal Loss)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Accuracy
    axes[0, 1].plot(epochs, history['train_acc'], 'b-o', label='Train Acc', markersize=4)
    axes[0, 1].plot(epochs, history['val_acc_no_tta'], 'r-s', label='Val Acc (no TTA)', markersize=4)
    axes[0, 1].plot(epochs, history['val_acc_tta'], 'g-^', label='Val Acc (TTA)', markersize=4)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].set_title('Training & Validation Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # TTA Improvement
    tta_improvement = [tta - no_tta for tta, no_tta in 
                       zip(history['val_acc_tta'], history['val_acc_no_tta'])]
    axes[1, 0].bar(epochs, tta_improvement, color='green', alpha=0.7)
    axes[1, 0].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('TTA Improvement (%)')
    axes[1, 0].set_title('Test-Time Augmentation Improvement')
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # Learning Rate
    axes[1, 1].plot(epochs, history['learning_rate'], 'purple', marker='o', markersize=4)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Learning Rate')
    axes[1, 1].set_title('Learning Rate Schedule (Cosine Annealing)')
    axes[1, 1].set_yscale('log')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📊 Training curves saved to {save_path}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Advanced Training with Focal Loss + TTA')
    parser.add_argument('--epochs', type=int, default=30, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--gamma', type=float, default=2.0, help='Focal Loss gamma')
    parser.add_argument('--alpha', type=float, default=1.0, help='Focal Loss alpha')
    parser.add_argument('--no-tta', action='store_true', help='Disable TTA')
    parser.add_argument('--patience', type=int, default=10, help='Early stopping patience')
    parser.add_argument('--freeze', type=float, default=0.5, help='Fraction of backbone to freeze')
    args = parser.parse_args()
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n📱 Device: {device}")
    if device.type == 'cuda':
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
    
    # Data
    print("\n📁 Loading HAM10000 dataset...")
    csv_path = 'data/ham10000/HAM10000_metadata.csv'
    image_dirs = ['data/ham10000/HAM10000_images_part_1', 'data/ham10000/HAM10000_images_part_2']
    
    train_loader, val_loader, test_loader = get_data_splits(
        csv_path=csv_path,
        image_dirs=image_dirs,
        batch_size=args.batch_size,
        num_workers=4,
        image_size=224
    )
    
    # Model
    print("\n🏗️  Creating AttentionMobileNet model...")
    model = create_model(
        num_classes=7,
        pretrained=True,
        freeze_backbone=args.freeze,
        device=device
    )
    
    # Loss function - Focal Loss
    print(f"\n📉 Using Focal Loss (alpha={args.alpha}, gamma={args.gamma})")
    criterion = FocalLoss(alpha=args.alpha, gamma=args.gamma)
    
    # Optimizer
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=0.01
    )
    
    # Train
    history = train_model_advanced(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        num_epochs=args.epochs,
        device=device,
        save_dir='models',
        model_name='best_model_focal.pth',
        use_tta=not args.no_tta,
        patience=args.patience
    )
    
    # Plot training curves
    plot_advanced_training_history(history, 'outputs/training_curves_focal.png')
    
    print("\n✅ Advanced training complete!")


if __name__ == "__main__":
    main()
