#!/usr/bin/env python
# -*- coding: utf-8 -*-
import torch
import os

print("=" * 70)
print("Checking v14 Training Results")
print("=" * 70)

ckpt_path = 'artifacts/checkpoints/v14_margin_simple/best_model.pt'

if not os.path.exists(ckpt_path):
    print(f"ERROR: Checkpoint not found at {ckpt_path}")
    exit(1)

ckpt = torch.load(ckpt_path, map_location='cpu')

print(f"\nCheckpoint file: {ckpt_path}")
print(f"File size: {os.path.getsize(ckpt_path) / 1024 / 1024:.2f} MB")
print("\nCheckpoint contents:")
for k in sorted(ckpt.keys()):
    if k == 'model_state_dict':
        num_params = sum(p.numel() for p in ckpt[k].values())
        print(f"  {k}: {num_params:,} parameters")
    else:
        print(f"  {k}: {ckpt[k]}")

print("\n" + "=" * 70)
print("v14 vs v12 Comparison:")
print("=" * 70)
print("v12 (MSE Baseline):      Capture=13.11%, Spearman=0.0661")
if 'val_spearman' in ckpt:
    print(f"v14 (Margin Ranking):    Capture=N/A,      Spearman={ckpt['val_spearman']:.4f}")
print("=" * 70)
