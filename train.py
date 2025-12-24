"""
train.py - Training Loop for Melanoma Classification
=====================================================
"""

import os
import time
import torch
import torch.nn as nn
from pathlib import Path
from tqdm import tqdm
from typing import Dict, Optional


def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, num_epochs):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    correct, total = 0, 0
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]", ncols=100)
    
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100*correct/total:.2f}%'})
    
    return running_loss / len(train_loader), 100 * correct / total


def validate(model, val_loader, criterion, device, epoch, num_epochs):
    """Validate the model."""
    model.eval()
    running_loss = 0.0
    correct, total = 0, 0
    
    pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]  ", ncols=100)
    
    with torch.no_grad():
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100*correct/total:.2f}%'})
    
    return running_loss / len(val_loader), 100 * correct / total


def train_model(
    model: nn.Module,
    train_loader,
    val_loader,
    criterion: nn.Module,
    optimizer,
    num_epochs: int = 15,
    device: Optional[torch.device] = None,
    save_dir: str = 'models',
    model_name: str = 'best_model.pth'
) -> Dict:
    """
    Complete training loop with validation and checkpointing.
    
    Args:
        model: PyTorch model
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
        criterion: Loss function
        optimizer: Optimizer
        num_epochs: Number of epochs
        device: Training device
        save_dir: Directory to save checkpoints
        model_name: Checkpoint filename
        
    Returns:
        Training history dictionary
    """
    if device is None:
        device = next(model.parameters()).device
    
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    checkpoint_path = save_path / model_name
    
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val_acc = 0.0
    
    print("=" * 70)
    print("🚀 STARTING TRAINING")
    print("=" * 70)
    print(f"   Device: {device}")
    print(f"   Epochs: {num_epochs}")
    print(f"   Train batches: {len(train_loader)}")
    print(f"   Val batches: {len(val_loader)}")
    print(f"   Save path: {checkpoint_path}")
    print()
    
    for epoch in range(num_epochs):
        start_time = time.time()
        
        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, num_epochs
        )
        
        # Validate
        val_loss, val_acc = validate(
            model, val_loader, criterion, device, epoch, num_epochs
        )
        
        # Record history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        epoch_time = time.time() - start_time
        
        # Print summary
        print(f"\n📊 Epoch {epoch+1}/{num_epochs} Summary:")
        print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"   Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
        print(f"   Time: {epoch_time:.1f}s")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_accuracy': val_acc,
                'val_loss': val_loss,
            }, checkpoint_path)
            print(f"   ✅ Best model saved! (Val Acc: {val_acc:.2f}%)")
        
        print("-" * 70)
    
    print("\n" + "=" * 70)
    print("✅ TRAINING COMPLETE!")
    print("=" * 70)
    print(f"   Best Val Accuracy: {best_val_acc:.2f}%")
    print(f"   Model saved: {checkpoint_path}")
    
    return history


def plot_training_history(history: Dict, save_path: str = 'outputs/training_curves.png'):
    """Plot training curves."""
    import matplotlib.pyplot as plt
    
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss
    axes[0].plot(epochs, history['train_loss'], 'b-o', label='Train Loss')
    axes[0].plot(epochs, history['val_loss'], 'r-s', label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training & Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy
    axes[1].plot(epochs, history['train_acc'], 'b-o', label='Train Acc')
    axes[1].plot(epochs, history['val_acc'], 'r-s', label='Val Acc')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Training & Validation Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📊 Training curves saved to {save_path}")
