import torch
import sys

try:
    ckpt = torch.load('artifacts/checkpoints/v14_margin_simple/best_model.pt', map_location='cpu')

    print("=" * 70)
    print("v14 Margin Ranking - Training Results")
    print("=" * 70)

    for k, v in sorted(ckpt.items()):
        if k != 'model_state_dict':
            print(f"{k}: {v}")

    print("\n" + "=" * 70)
    print("Comparison:")
    print("=" * 70)
    print("v12 MSE Baseline:     Capture=13.11%  Spearman=0.0661")

    if 'val_spearman' in ckpt:
        spearman = ckpt['val_spearman']
        print(f"v14 Margin Ranking:   Capture=N/A     Spearman={spearman:.4f}")
        print("\n" + "=" * 70)

        if spearman > 0.08:
            print("✓ SUCCESS: v14 Spearman > 0.08 target!")
        elif spearman > 0.0661:
            print("✓ IMPROVEMENT: v14 Spearman > v12!")
        else:
            print("✗ FAILED: v14 Spearman <= v12")

    print("=" * 70)

except Exception as e:
    print(f"Error loading checkpoint: {e}")
    sys.exit(1)
