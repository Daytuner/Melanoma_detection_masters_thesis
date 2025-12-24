"""Check saved model accuracy and training history."""
import torch

# Load checkpoint
ckpt = torch.load('models/best_model_focal.pth', map_location='cpu', weights_only=False)

print("=" * 60)
print("📊 TRAINING RESULTS - Focal Loss + TTA")
print("=" * 60)
print(f"  Best Epoch: {ckpt.get('epoch', 'N/A')}")
print(f"  Val Accuracy (TTA): {ckpt.get('val_accuracy', 'N/A'):.2f}%")
print(f"  Val Accuracy (no TTA): {ckpt.get('val_accuracy_no_tta', 'N/A'):.2f}%")
print(f"  Val Loss: {ckpt.get('val_loss', 'N/A'):.4f}")

# Print history if available
if 'history' in ckpt:
    h = ckpt['history']
    print("\n📈 Training History:")
    print(f"  Final Train Acc: {h['train_acc'][-1]:.2f}%")
    print(f"  Final Val Acc (TTA): {h['val_acc_tta'][-1]:.2f}%")
    print(f"  Max Val Acc (TTA): {max(h['val_acc_tta']):.2f}%")
    print(f"  Epochs trained: {len(h['train_acc'])}")
