import pickle
from pathlib import Path
from tqdm import tqdm
import json
import warnings
warnings.filterwarnings('ignore')

# Test imports first
print("Testing imports...")
try:
    import safe
    print("✓ safe imported")
except ImportError as e:
    print(f"✗ safe import failed: {e}")
    exit(1)

output_dir = Path('./processed_geom_100k')

print("\n=== SAFE Fragment Conversion ===\n")

# Load processed data
print("Loading processed data...")
with open(output_dir / 'processed_data.pkl', 'rb') as f:
    processed_data = pickle.load(f)
print(f"✓ Loaded {len(processed_data)} molecules\n")

# Test SAFE on one molecule first
print("Testing SAFE encoding on sample molecule...")
try:
    test_smiles = processed_data[0]['smiles']
    test_safe = safe.encode(test_smiles)
    test_decoded = safe.decode(test_safe)
    print(f"✓ SAFE test successful")
    print(f"  Original: {test_smiles[:50]}")
    print(f"  SAFE: {test_safe[:50]}")
    print(f"  Decoded: {test_decoded[:50]}\n")
except Exception as e:
    print(f"✗ SAFE test failed: {e}")
    exit(1)

# Convert all molecules
print("Converting all SMILES to SAFE fragments...")
safe_data = []
failed_count = 0

for item in tqdm(processed_data, desc="Converting"):
    try:
        safe_string = safe.encode(item['smiles'])
        
        safe_data.append({
            'mol_id': item['mol_id'],
            'smiles': item['smiles'],
            'safe': safe_string,
            'qed': item['qed'],
            'logp': item['logp']
        })
    except Exception as e:
        failed_count += 1
        if failed_count <= 3:
            print(f"\nError {failed_count}: {str(e)[:100]}")
        continue

print(f"\n✓ Successfully converted {len(safe_data)}/{len(processed_data)} molecules")
print(f"  Success rate: {100*len(safe_data)/len(processed_data):.1f}%")

# Save
print("\nSaving SAFE data...")
with open(output_dir / 'safe_fragments.json', 'w') as f:
    json.dump(safe_data, f)
print(f"✓ Saved to {output_dir / 'safe_fragments.json'}")

print("\n" + "="*60)
print("SAFE CONVERSION COMPLETE!")
print("="*60)