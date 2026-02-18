
import pickle
from pathlib import Path
from tqdm import tqdm
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# Define output directory
output_dir = Path('./processed_geom_100k')

print("=== Selecting Diverse Scaffolds ===\n")

# Load processed data
print("Loading processed data...")
with open(output_dir / 'processed_data.pkl', 'rb') as f:
    processed_data = pickle.load(f)
print(f"✓ Loaded {len(processed_data)} molecules\n")

# Extract scaffolds
print("Extracting scaffolds...")
scaffold_dict = defaultdict(list)

for item in tqdm(processed_data, desc="Processing"):
    try:
        # Reconstruct mol from SMILES since we don't have rdkit_mol in simple version
        mol = Chem.MolFromSmiles(item['smiles'])
        if mol is None:
            continue
            
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        scaffold_smiles = Chem.MolToSmiles(scaffold)
        scaffold_dict[scaffold_smiles].append(item)
    except:
        continue

# Sort by frequency
sorted_scaffolds = sorted(scaffold_dict.items(), 
                         key=lambda x: len(x[1]), 
                         reverse=True)

print(f"✓ Found {len(scaffold_dict)} unique scaffolds\n")

# Select 5 diverse scaffolds with different characteristics
print("Selecting 5 diverse scaffolds...")
diverse_scaffolds = []
selected_sizes = set()

for scaffold_smiles, members in sorted_scaffolds:
    try:
        scaffold_mol = Chem.MolFromSmiles(scaffold_smiles)
        if scaffold_mol is None:
            continue
            
        num_atoms = scaffold_mol.GetNumAtoms()
        
        # Ensure diversity in scaffold size
        if num_atoms not in selected_sizes and len(members) >= 10:
            diverse_scaffolds.append({
                'scaffold_smiles': scaffold_smiles,
                'num_atoms': num_atoms,
                'num_rings': scaffold_mol.GetRingInfo().NumRings(),
                'num_examples': len(members),
                'example_molecules': [m['mol_id'] for m in members[:10]]  # Save only IDs
            })
            selected_sizes.add(num_atoms)
            
            if len(diverse_scaffolds) >= 5:
                break
    except:
        continue

# Save scaffolds
with open(output_dir / 'diverse_scaffolds.pkl', 'wb') as f:
    pickle.dump(diverse_scaffolds, f)

print("\n✓ Selected scaffolds:")
for i, scaf in enumerate(diverse_scaffolds, 1):
    print(f"  {i}. Atoms: {scaf['num_atoms']}, Rings: {scaf['num_rings']}, "
          f"Examples: {scaf['num_examples']}")

print(f"\n✓ Saved to {output_dir / 'diverse_scaffolds.pkl'}")