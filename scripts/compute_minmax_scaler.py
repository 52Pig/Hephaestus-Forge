"""Compute global min/max scaler from training data for inference normalization.

Reads training JSONL files, computes per-feature min and max,
and saves as a scaler file compatible with the inference pipeline.
"""
import json, glob, os, pickle, sys
import numpy as np

TRAIN_DATA_DIR = r"D:\tool\dataset\source_data\train_data"
OUTPUT_PATH = r"D:\tool\dataset\source_data\feature_minmax_scaler.pkl"
META_PATH = r"D:\tool\dataset\source_data\train_data_binary_cache\meta.pkl"
SAMPLE_EVERY_N = 5       # Process every Nth file
SAMPLE_PER_FILE = 2000    # Max stocks per file

# Load feature names from meta
with open(META_PATH, 'rb') as f:
    meta = pickle.load(f)
feature_names = meta['numerical_features']
n_features = len(feature_names)
print(f"Feature count: {n_features}")

# Initialize accumulators
global_min = np.full(n_features, np.inf, dtype=np.float64)
global_max = np.full(n_features, -np.inf, dtype=np.float64)

files = sorted(glob.glob(os.path.join(TRAIN_DATA_DIR, "train_targets_*.jsonl")))
sampled_files = files[::SAMPLE_EVERY_N]
print(f"Processing {len(sampled_files)} of {len(files)} files...")

processed = 0
total_samples = 0

for fpath in sampled_files:
    processed += 1
    count = 0
    try:
        with open(fpath, 'r', encoding='utf-8') as f:
            for line in f:
                if count >= SAMPLE_PER_FILE:
                    break
                try:
                    item = json.loads(line)
                    feats = item.get('features', {})

                    arr = np.zeros(n_features, dtype=np.float64)
                    for i, name in enumerate(feature_names):
                        val = feats.get(name, 0)
                        if isinstance(val, (list, np.ndarray)):
                            val = float(val[0]) if len(val) > 0 else 0.0
                        else:
                            val = float(val) if val is not None else 0.0
                        arr[i] = val

                    global_min = np.minimum(global_min, arr)
                    global_max = np.maximum(global_max, arr)
                    count += 1

                except Exception:
                    continue
    except Exception as e:
        print(f"  Error reading {os.path.basename(fpath)}: {e}")
        continue

    total_samples += count
    if processed % 20 == 0:
        print(f"  [{processed}/{len(sampled_files)}] samples={total_samples}")

print(f"Done. Total samples: {total_samples}")

# Verify no inf values remain
valid = np.isfinite(global_min) & np.isfinite(global_max)
print(f"Features with valid min/max: {valid.sum()}/{n_features}")

# For features with inf values (no data), set safe defaults
for i in range(n_features):
    if not np.isfinite(global_min[i]):
        global_min[i] = -1.0
    if not np.isfinite(global_max[i]):
        global_max[i] = 1.0

# Ensure min < max for all features
range_mask = (global_max - global_min) < 1e-12
global_max[range_mask] = global_min[range_mask] + 1.0

# Save
scaler = {
    'feature_names': feature_names,
    'min': global_min.tolist(),
    'max': global_max.tolist(),
    'scaler_type': 'minmax',
    'n_samples': total_samples,
}

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
with open(OUTPUT_PATH, 'wb') as f:
    pickle.dump(scaler, f)

print(f"\nScaler saved to: {OUTPUT_PATH}")
print(f"Min range: [{global_min.min():.4f}, {global_min.max():.4f}]")
print(f"Max range: [{global_max.min():.4f}, {global_max.max():.4f}]")

# Print a few example features
for i in [0, 1, 2, 8, 119]:
    if i < n_features:
        print(f"  {feature_names[i]}: min={global_min[i]:.4f}, max={global_max[i]:.4f}")
