"""
generate_gradcam.py - Flexible Grad-CAM Visualization Script
=============================================================

Generate Grad-CAM visualizations for any saved model.

Usage:
    python generate_gradcam.py --model models/MobileNetV3_CBAM_FocalLoss_TTA_82pct.pth
    python generate_gradcam.py --model models/MobileNetV3_CBAM_FocalLoss_TTA_82pct.pth --class-filter mel
    python generate_gradcam.py --model models/best_model.pth --samples 10 --correct-only
"""

import os
import argparse
import random
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from src.model import AttentionMobileNet
from src.dataset import get_transforms, HAM10000Dataset, CLASS_NAMES, LABEL_ENCODING
from src.utils import GradCAM, overlay_heatmap


def load_model(model_path: str, device: torch.device, num_classes: int = 7):
    """Load a saved model checkpoint."""
    print(f"📂 Loading model from: {model_path}")
    
    # Create model
    model = AttentionMobileNet(
        num_classes=num_classes,
        pretrained=False,  # We'll load weights from checkpoint
        freeze_backbone=0.0
    )
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    # Handle different checkpoint formats
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        accuracy = checkpoint.get('val_accuracy', 'Unknown')
        epoch = checkpoint.get('epoch', 'Unknown')
        print(f"   Epoch: {epoch}, Val Accuracy: {accuracy:.2f}%" if isinstance(accuracy, float) else f"   Epoch: {epoch}")
    else:
        model.load_state_dict(checkpoint)
        print("   Loaded raw state dict")
    
    model = model.to(device)
    model.eval()
    print("✅ Model loaded successfully!")
    
    return model


def get_sample_images(csv_path: str, image_dirs: list, num_samples: int = 5, seed: int = 42, class_filter: str = None):
    """Get random sample images from the dataset, optionally filtered by class."""
    random.seed(seed)
    
    # Load dataset
    transforms = get_transforms(224)
    dataset = HAM10000Dataset(csv_path, image_dirs, transform=transforms['val'])
    
    # Filter by class if specified
    if class_filter:
        class_filter = class_filter.lower()
        if class_filter not in LABEL_ENCODING:
            print(f"⚠️  Unknown class '{class_filter}'. Available: {list(LABEL_ENCODING.keys())}")
            return []
        target_label = LABEL_ENCODING[class_filter]
        valid_indices = [i for i in range(len(dataset)) if dataset.metadata.iloc[i]['dx'] == class_filter]
        print(f"📌 Filtering for class '{class_filter}' ({len(valid_indices)} samples available)")
    else:
        valid_indices = list(range(len(dataset)))
    
    # Get random indices from valid samples
    indices = random.sample(valid_indices, min(num_samples, len(valid_indices)))
    
    samples = []
    for idx in indices:
        image_tensor, label = dataset[idx]
        
        # Get original image for visualization
        row = dataset.metadata.iloc[idx]
        image_id = row['image_id']
        image_path = dataset.image_paths.get(image_id)
        original_image = np.array(Image.open(image_path).convert('RGB').resize((224, 224)))
        
        samples.append({
            'tensor': image_tensor,
            'label': label,
            'label_name': CLASS_NAMES[label],
            'image_id': image_id,
            'original': original_image
        })
    
    return samples


def generate_gradcam_visualization(
    model,
    sample: dict,
    device: torch.device,
    save_path: str
):
    """Generate and save Grad-CAM visualization for a single sample."""
    
    # Get target layer (last conv layer before CBAM)
    target_layer = model.features[-1]
    
    # Initialize Grad-CAM
    gradcam = GradCAM(model, target_layer)
    
    # Prepare input
    image_tensor = sample['tensor'].unsqueeze(0).to(device)
    
    # Get prediction
    model.eval()
    with torch.no_grad():
        output = model(image_tensor)
        probs = F.softmax(output, dim=1)
        pred_class = output.argmax(dim=1).item()
        confidence = probs[0, pred_class].item()
    
    pred_name = CLASS_NAMES[pred_class]
    true_name = sample['label_name']
    
    # Generate heatmap
    heatmap = gradcam.generate(image_tensor, pred_class)
    
    # Overlay on original image
    overlaid = overlay_heatmap(sample['original'], heatmap, alpha=0.5)
    
    # Create visualization
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    axes[0].imshow(sample['original'])
    axes[0].set_title(f"Original\nTrue: {true_name}", fontsize=12)
    axes[0].axis('off')
    
    # Heatmap
    axes[1].imshow(heatmap, cmap='jet')
    axes[1].set_title("Grad-CAM Heatmap", fontsize=12)
    axes[1].axis('off')
    
    # Overlay
    correct = "✓" if pred_class == sample['label'] else "✗"
    axes[2].imshow(overlaid)
    axes[2].set_title(f"Prediction: {pred_name} ({confidence*100:.1f}%) {correct}", fontsize=12)
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return pred_class, confidence


def main():
    parser = argparse.ArgumentParser(description='Generate Grad-CAM visualizations for any model')
    parser.add_argument('--model', type=str, required=True, 
                        help='Path to model checkpoint (e.g., models/best_model.pth)')
    parser.add_argument('--samples', type=int, default=5,
                        help='Number of sample images to visualize (default: 5)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output directory (default: outputs/gradcam_<model_name>)')
    parser.add_argument('--data-csv', type=str, default='data/ham10000/HAM10000_metadata.csv',
                        help='Path to metadata CSV')
    parser.add_argument('--image-dirs', type=str, nargs='+', 
                        default=['data/ham10000/HAM10000_images_part_1', 'data/ham10000/HAM10000_images_part_2'],
                        help='Paths to image directories')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for sample selection')
    parser.add_argument('--class-filter', type=str, default=None,
                        help='Filter samples by class (e.g., mel, nv, bcc, akiec, bkl, df, vasc)')
    parser.add_argument('--correct-only', action='store_true',
                        help='Only save images where model prediction is correct')
    args = parser.parse_args()
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n📱 Device: {device}")
    
    # Determine output directory based on model name
    model_name = Path(args.model).stem
    if args.output is None:
        output_dir = Path('outputs') / f'gradcam_{model_name}'
    else:
        output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"📁 Output directory: {output_dir}")
    
    # Load model
    model = load_model(args.model, device)
    
    # Get sample images (get more if filtering for correct only)
    num_to_fetch = args.samples * 3 if args.correct_only else args.samples
    print(f"\n🖼️  Getting {num_to_fetch} random samples...")
    samples = get_sample_images(args.data_csv, args.image_dirs, num_to_fetch, args.seed, args.class_filter)
    
    # Generate Grad-CAM for each sample
    print(f"\n🔬 Generating Grad-CAM visualizations...")
    correct_count = 0
    saved_count = 0
    
    for i, sample in enumerate(samples):
        # Pre-check prediction if correct-only mode
        if args.correct_only:
            model.eval()
            with torch.no_grad():
                image_tensor = sample['tensor'].unsqueeze(0).to(device)
                output = model(image_tensor)
                pred_class = output.argmax(dim=1).item()
            
            if pred_class != sample['label']:
                print(f"   ⏭️  Skipping sample (incorrect prediction)")
                continue
        
        if saved_count >= args.samples:
            break
            
        saved_count += 1
        save_path = output_dir / f"gradcam_{model_name}_sample_{saved_count}.png"
        pred_class, confidence = generate_gradcam_visualization(model, sample, device, str(save_path))
        
        is_correct = pred_class == sample['label']
        correct_count += int(is_correct)
        status = "✅" if is_correct else "❌"
        
        print(f"   {status} Sample {saved_count}: True={sample['label_name']}, Pred={CLASS_NAMES[pred_class]} ({confidence*100:.1f}%)")
        print(f"      Saved: {save_path}")
    
    # Summary
    print(f"\n" + "=" * 60)
    print(f"📊 SUMMARY")
    print(f"=" * 60)
    print(f"   Model: {model_name}")
    if args.class_filter:
        print(f"   Class Filter: {args.class_filter}")
    print(f"   Samples saved: {saved_count}")
    print(f"   Correct: {correct_count}/{saved_count} ({100*correct_count/saved_count:.1f}%)" if saved_count > 0 else "   No samples saved")
    print(f"   Output: {output_dir}")
    print(f"\n✅ Grad-CAM generation complete!")


if __name__ == "__main__":
    main()
