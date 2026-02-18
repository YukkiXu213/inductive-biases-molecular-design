# scripts/data_split.py
import pickle
import numpy as np
import json
from pathlib import Path

output_dir = Path('./processed_geom_100k')

np.random.seed(42)

print("=== Creating Data Splits ===\n")

# Load processed data
print("Loading processed data...")
with open(output_dir / 'processed_data.pkl', 'rb') as f:
    processed_data = pickle.load(f)
print(f"✓ Loaded {len(processed_data)} molecules\n")

# Create indices
indices = np.arange(len(processed_data))

# Shuffle indices
np.random.shuffle(indices)

# Split: 80% train, 10% val, 10% test
n_total = len(indices)
n_train = int(0.8 * n_total)
n_val = int(0.1 * n_total)

train_idx = indices[:n_train]
val_idx = indices[n_train:n_train + n_val]
test_idx = indices[n_train + n_val:]

print(f"Train: {len(train_idx)} ({100*len(train_idx)/n_total:.1f}%)")
print(f"Val:   {len(val_idx)} ({100*len(val_idx)/n_total:.1f}%)")
print(f"Test:  {len(test_idx)} ({100*len(test_idx)/n_total:.1f}%)")
print(f"Total: {n_total}\n")

# Save splits
splits = {
    'train': train_idx.tolist(),
    'val': val_idx.tolist(),
    'test': test_idx.tolist()
}

with open(output_dir / 'data_splits.json', 'w') as f:
    json.dump(splits, f)

print(f"✓ Splits saved to {output_dir / 'data_splits.json'}")