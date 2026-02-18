import tarfile
import pickle
import random
from rdkit import Chem
from rdkit.Chem import Descriptors, QED
from tqdm import tqdm
import numpy as np

random.seed(42)

# External hard drive path
tar_path = '/Volumes/SSK SSD/rdkit_folder.tar.gz'

def stream_sample_molecules(tar_path, target_count=100000):
    """
    Stream and sample directly from tar, stop when target count is reached
    """
    sampled_data = []
    valid_count = 0
    scanned_count = 0
    
    print("Starting streaming extraction...")
    
    # Open tar file
    try:
        tar = tarfile.open(tar_path, 'r:gz')
        print("Opened as gzipped tar")
    except:
        tar = tarfile.open(tar_path, 'r:')
        print("Opened as uncompressed tar")
    
    with tar:
        for member in tqdm(tar.getmembers(), desc="Streaming"):
            # Only process .pickle files
            if not member.name.endswith('.pickle'):
                continue
            
            scanned_count += 1
            
            try:
                # Extract file from tar
                f = tar.extractfile(member)
                if f is None:
                    continue
                
                # Load the dictionary
                data = pickle.load(f)
                
                # Get SMILES
                smiles = data.get('smiles', None)
                if smiles is None:
                    continue
                
                # Get conformers
                conformers = data.get('conformers', [])
                if len(conformers) == 0:
                    continue
                
                # Use the first conformer (or you could select based on energy)
                first_conf = conformers[0]
                mol = first_conf.get('rd_mol', None)
                
                if mol is None:
                    continue
                
                # Validate molecule
                try:
                    Chem.SanitizeMol(mol)
                    
                    # Store the molecule data
                    sampled_data.append({
                        'mol': mol,
                        'smiles': smiles,
                        'num_conformers': len(conformers),
                        'energy': first_conf.get('totalenergy', None)
                    })
                    
                    valid_count += 1
                    
                    # Print progress every 1000 molecules
                    if valid_count % 1000 == 0:
                        print(f"Progress: {valid_count}/{target_count} valid molecules")
                    
                    # Stop when target is reached
                    if valid_count >= target_count:
                        print(f"\n✓ Reached target: {target_count} molecules")
                        print(f"Total files scanned: {scanned_count}")
                        break
                        
                except Exception as e:
                    continue
                    
            except Exception as e:
                continue
    
    print(f"\nTotal valid molecules: {valid_count}")
    return sampled_data

# Execute sampling
print("Sampling 100,000 molecules from tar file...")
sampled_data = stream_sample_molecules(tar_path, target_count=100000)

print(f"\nFinal count: {len(sampled_data)} molecules")

# Process the sampled molecules
print("\nProcessing molecules into different formats...")
from selfies import encoder as selfies_encoder
from pathlib import Path
import json

processed_data = []

for idx, item in enumerate(tqdm(sampled_data, desc="Processing")):
    try:
        mol = item['mol']
        smiles = item['smiles']
        
        # Extract 3D coordinates
        conf = mol.GetConformer()
        coords = conf.GetPositions()
        atom_types = [atom.GetAtomicNum() for atom in mol.GetAtoms()]
        
        # Generate SELFIES
        selfies = selfies_encoder(smiles)
        
        # Calculate properties
        qed_score = QED.qed(mol)
        logp = Descriptors.MolLogP(mol)
        mw = Descriptors.MolWt(mol)
        
        processed_data.append({
            'mol_id': idx,
            'smiles': smiles,
            'selfies': selfies,
            'coords': coords,
            'atom_types': atom_types,
            'qed': qed_score,
            'logp': logp,
            'molecular_weight': mw,
            'num_atoms': mol.GetNumAtoms(),
            'num_conformers_available': item['num_conformers'],
            'rdkit_mol': mol
        })
        
    except Exception as e:
        print(f"Error processing molecule {idx}: {e}")
        continue

print(f"Successfully processed {len(processed_data)} molecules")

# Save processed data
output_dir = Path('./processed_geom_100k')
output_dir.mkdir(exist_ok=True)

# Save complete dataset
print("Saving processed data...")
with open(output_dir / 'processed_data.pkl', 'wb') as f:
    pickle.dump(processed_data, f)

# Save 3D point clouds for 3D-EDiffMG
point_cloud_data = {
    'coords': np.array([d['coords'] for d in processed_data], dtype=object),
    'atom_types': np.array([d['atom_types'] for d in processed_data], dtype=object),
    'qed': np.array([d['qed'] for d in processed_data]),
    'logp': np.array([d['logp'] for d in processed_data])
}
np.savez(output_dir / '3d_point_clouds.npz', **point_cloud_data)

# Save SELFIES data for DrugDiff
selfies_data = {
    'selfies': [d['selfies'] for d in processed_data],
    'smiles': [d['smiles'] for d in processed_data],
    'qed': [d['qed'] for d in processed_data],
    'logp': [d['logp'] for d in processed_data]
}
with open(output_dir / 'selfies_data.json', 'w') as f:
    json.dump(selfies_data, f)

# Save metadata
metadata = {
    'total_molecules': len(processed_data),
    'source': 'GEOM-Drugs streaming sample',
    'property_statistics': {
        'qed': {
            'mean': float(np.mean([d['qed'] for d in processed_data])),
            'std': float(np.std([d['qed'] for d in processed_data])),
            'min': float(np.min([d['qed'] for d in processed_data])),
            'max': float(np.max([d['qed'] for d in processed_data]))
        },
        'logp': {
            'mean': float(np.mean([d['logp'] for d in processed_data])),
            'std': float(np.std([d['logp'] for d in processed_data])),
            'min': float(np.min([d['logp'] for d in processed_data])),
            'max': float(np.max([d['logp'] for d in processed_data]))
        }
    }
}
with open(output_dir / 'metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)

print(f"\n✓ All data saved to {output_dir}")
print(f"✓ Total molecules: {len(processed_data)}")