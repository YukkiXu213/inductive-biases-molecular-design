import tarfile
import pickle

tar_path = '/Volumes/SSK SSD/rdkit_folder.tar.gz'

print("Checking conformer structure...")

with tarfile.open(tar_path, 'r:') as tar:
    for member in tar.getmembers():
        if member.name.endswith('.pickle'):
            f = tar.extractfile(member)
            data = pickle.load(f)
            
            print(f"SMILES: {data['smiles']}")
            print(f"Total conformers: {len(data['conformers'])}")
            
            # Check first conformer structure
            if len(data['conformers']) > 0:
                conf = data['conformers'][0]
                print(f"\nFirst conformer keys: {conf.keys()}")
                for key, value in conf.items():
                    print(f"  {key}: {type(value)}")
                    if hasattr(value, 'shape'):
                        print(f"    -> shape: {value.shape}")
            
            break