"""
compare_models.py - Model Efficiency Comparison for Research Paper
===================================================================

Master's Thesis: "Lightweight and Interpretable: An Attention-Guided Deep Learning 
                  Framework for Melanoma Detection"

This script generates an efficiency comparison table between:
1. AttentionMobileNet (MobileNetV3-Small + CBAM) - Our proposed model
2. ViT-B/16 - Vision Transformer benchmark

Metrics compared:
- Total Parameters (M)
- Trainable Parameters
- Inference Time (ms)
- FLOPs/MACs (if thop is available)

Output:
- Formatted comparison table for thesis
- Can be easily formatted for LaTeX tables
"""

import time
import sys
import argparse
from pathlib import Path

import torch
import torch.nn as nn

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from src.model import AttentionMobileNet, create_model
from src.vit_model import get_vit_model, ViTWrapper

# Try to import thop for FLOPs calculation
try:
    from thop import profile, clever_format
    THOP_AVAILABLE = True
except ImportError:
    THOP_AVAILABLE = False
    print("⚠️  thop not installed. Install with: pip install thop")
    print("   FLOPs comparison will be skipped.\n")


def count_parameters(model: nn.Module) -> dict:
    """Count model parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        'total': total,
        'trainable': trainable,
        'frozen': total - trainable
    }


def measure_inference_time(
    model: nn.Module,
    input_size: tuple = (1, 3, 224, 224),
    num_runs: int = 100,
    warmup_runs: int = 10,
    device: torch.device = None
) -> float:
    """
    Measure average inference time.
    
    Args:
        model: PyTorch model
        input_size: Input tensor shape
        num_runs: Number of inference runs to average
        warmup_runs: Number of warmup runs before timing
        device: Device to run on
        
    Returns:
        Average inference time in milliseconds
    """
    if device is None:
        device = next(model.parameters()).device
    
    model.eval()
    dummy_input = torch.randn(*input_size).to(device)
    
    # Warmup runs (important for GPU)
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(dummy_input)
    
    # Synchronize GPU if using CUDA
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    # Timed runs
    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            if device.type == 'cuda':
                torch.cuda.synchronize()
            
            start = time.perf_counter()
            _ = model(dummy_input)
            
            if device.type == 'cuda':
                torch.cuda.synchronize()
            
            end = time.perf_counter()
            times.append((end - start) * 1000)  # Convert to ms
    
    return sum(times) / len(times)


def calculate_flops(model: nn.Module, input_size: tuple = (1, 3, 224, 224), device: torch.device = None):
    """Calculate FLOPs/MACs using thop."""
    if not THOP_AVAILABLE:
        return None, None
    
    if device is None:
        device = next(model.parameters()).device
    
    dummy_input = torch.randn(*input_size).to(device)
    
    try:
        macs, params = profile(model, inputs=(dummy_input,), verbose=False)
        macs_formatted, _ = clever_format([macs, params], "%.2f")
        return macs, macs_formatted
    except Exception as e:
        print(f"   ⚠️  FLOPs calculation failed: {e}")
        return None, None


def print_comparison_table(results: list):
    """Print formatted comparison table."""
    print("\n" + "=" * 80)
    print("📊 MODEL EFFICIENCY COMPARISON")
    print("=" * 80)
    
    # Header
    header = f"{'Model Name':<30} | {'Parameters':>15} | {'Trainable':>12} | {'Inference':>12}"
    if THOP_AVAILABLE:
        header += f" | {'FLOPs':>12}"
    print(header)
    print("-" * len(header))
    
    # Data rows
    for r in results:
        row = f"{r['name']:<30} | {r['params_str']:>15} | {r['trainable_str']:>12} | {r['time_str']:>12}"
        if THOP_AVAILABLE and r.get('flops_str'):
            row += f" | {r['flops_str']:>12}"
        print(row)
    
    print("-" * len(header))
    
    # Efficiency ratio
    if len(results) >= 2:
        mobile_params = results[0]['params']
        vit_params = results[1]['params']
        mobile_time = results[0]['time']
        vit_time = results[1]['time']
        
        print(f"\n📈 Efficiency Analysis:")
        print(f"   Parameter Ratio: ViT is {vit_params/mobile_params:.1f}x larger than MobileNet+CBAM")
        print(f"   Speed Ratio: MobileNet+CBAM is {vit_time/mobile_time:.1f}x faster than ViT")


def print_latex_table(results: list):
    """Print LaTeX-formatted table for thesis."""
    print("\n" + "=" * 80)
    print("📝 LATEX TABLE (copy for thesis)")
    print("=" * 80)
    
    print(r"\begin{table}[h]")
    print(r"\centering")
    print(r"\caption{Model Efficiency Comparison}")
    print(r"\label{tab:model_comparison}")
    if THOP_AVAILABLE:
        print(r"\begin{tabular}{lccccc}")
        print(r"\hline")
        print(r"Model & Parameters & Trainable & Frozen & Inference (ms) & FLOPs \\")
    else:
        print(r"\begin{tabular}{lcccc}")
        print(r"\hline")
        print(r"Model & Parameters & Trainable & Frozen & Inference (ms) \\")
    print(r"\hline")
    
    for r in results:
        frozen_str = f"{r['frozen']/1e6:.2f}M"
        if THOP_AVAILABLE and r.get('flops_str'):
            print(f"{r['name']} & {r['params_str']} & {r['trainable_str']} & {frozen_str} & {r['time']:.2f} & {r['flops_str']} \\\\")
        else:
            print(f"{r['name']} & {r['params_str']} & {r['trainable_str']} & {frozen_str} & {r['time']:.2f} \\\\")
    
    print(r"\hline")
    print(r"\end{tabular}")
    print(r"\end{table}")


def main():
    """Main comparison function."""
    parser = argparse.ArgumentParser(description='Compare model efficiency')
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda'],
                        help='Device to run comparison on (default: auto)')
    args = parser.parse_args()
    
    print("=" * 80)
    print("🔬 Model Efficiency Comparison for Melanoma Detection")
    print("=" * 80)
    
    # Setup device
    if args.device == 'auto':
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    
    print(f"\n📱 Device: {device}")
    if device.type == 'cuda':
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
    
    results = []
    
    # =========================================================================
    # 1. AttentionMobileNet (Our Model)
    # =========================================================================
    print("\n" + "-" * 80)
    print("🏗️  Loading AttentionMobileNet (MobileNetV3-Small + CBAM)...")
    print("-" * 80)
    
    mobile_model = AttentionMobileNet(
        num_classes=7,
        pretrained=True,
        freeze_backbone=0.5
    ).to(device)
    mobile_model.eval()
    
    # Count parameters
    mobile_params = count_parameters(mobile_model)
    
    # Measure inference time
    print("\n⏱️  Measuring inference time (100 runs)...")
    mobile_time = measure_inference_time(mobile_model, device=device)
    print(f"   Average: {mobile_time:.2f} ms")
    
    # Calculate FLOPs
    mobile_flops, mobile_flops_str = calculate_flops(mobile_model, device=device)
    
    results.append({
        'name': 'MobileNetV3-Small + CBAM',
        'params': mobile_params['total'],
        'params_str': f"{mobile_params['total']/1e6:.2f}M",
        'trainable': mobile_params['trainable'],
        'trainable_str': f"{mobile_params['trainable']/1e6:.2f}M",
        'frozen': mobile_params['frozen'],
        'time': mobile_time,
        'time_str': f"{mobile_time:.2f} ms",
        'flops': mobile_flops,
        'flops_str': mobile_flops_str
    })
    
    # =========================================================================
    # 2. ViT-B/16 (Benchmark)
    # =========================================================================
    print("\n" + "-" * 80)
    print("🏗️  Loading ViT-B/16 (Vision Transformer Benchmark)...")
    print("-" * 80)
    
    vit_model = ViTWrapper(
        num_classes=7,
        pretrained=True,
        freeze_backbone=True
    ).to(device)
    vit_model.eval()
    
    # Count parameters
    vit_params = count_parameters(vit_model)
    
    # Measure inference time
    print("\n⏱️  Measuring inference time (100 runs)...")
    vit_time = measure_inference_time(vit_model, device=device)
    print(f"   Average: {vit_time:.2f} ms")
    
    # Calculate FLOPs
    vit_flops, vit_flops_str = calculate_flops(vit_model, device=device)
    
    results.append({
        'name': 'ViT-B/16',
        'params': vit_params['total'],
        'params_str': f"{vit_params['total']/1e6:.2f}M",
        'trainable': vit_params['trainable'],
        'trainable_str': f"{vit_params['trainable']/1e6:.2f}M",
        'frozen': vit_params['frozen'],
        'time': vit_time,
        'time_str': f"{vit_time:.2f} ms",
        'flops': vit_flops,
        'flops_str': vit_flops_str
    })
    
    # =========================================================================
    # Print Results
    # =========================================================================
    print_comparison_table(results)
    print_latex_table(results)
    
    print("\n" + "=" * 80)
    print("✅ Comparison complete!")
    print("=" * 80)
    
    return results


if __name__ == "__main__":
    main()
