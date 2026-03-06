import torch
import pickle
import json
import numpy as np
import selfies as sf
import pytorch_lightning as pl
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import sys

# ── paths ──────────────────────────────────────────────────────────────────────
# go up one level from scripts/ to get repo root
REPO_PATH = str(Path(__file__).parent.parent.resolve())
sys.path.insert(0, REPO_PATH)
from src.models.components.vae import VAE

DATA_PATH      = REPO_PATH + "/selfies_data.json"
SPLITS_PATH    = REPO_PATH + "/data_splits.json"
CKPT_DIR       = REPO_PATH + "/checkpoints/vae"
Path(CKPT_DIR).mkdir(parents=True, exist_ok=True)

# ── hyperparameters ────────────────────────────────────────────────────────────
BATCH_SIZE  = 256
MAX_EPOCHS  = 100
LATENT_DIM  = 1024
EMBED_DIM   = 64

# ── 1. build vocabulary from GEOM-Drugs SELFIES ────────────────────────────────
print("Building vocabulary...")
with open(DATA_PATH) as f:
    data = json.load(f)

all_selfies = data["selfies"]

# collect every unique SELFIES token
vocab = set()
for s in all_selfies:
    for token in sf.split_selfies(s):
        vocab.add(token)
vocab.add("[nop]")   # padding token
vocab = sorted(vocab)

symbol_to_idx = {s: i for i, s in enumerate(vocab)}
idx_to_symbol = {i: s for i, s in enumerate(vocab)}
max_len = max(len(list(sf.split_selfies(s))) for s in all_selfies)

print(f"Vocab size: {len(vocab)}")
print(f"Max SELFIES length: {max_len}")

# save vocab files to checkpoints/vae/ (same location the model expects)
with open(CKPT_DIR + "/symbol_to_idx.pickle", "wb") as f:
    pickle.dump(symbol_to_idx, f)
with open(CKPT_DIR + "/idx_to_symbol.pickle", "wb") as f:
    pickle.dump(idx_to_symbol, f)
with open(CKPT_DIR + "/dataset_max_len.pickle", "wb") as f:
    pickle.dump(max_len, f)

print("Vocabulary saved.")

# ── 2. dataset ─────────────────────────────────────────────────────────────────
class SELFIESDataset(Dataset):
    def __init__(self, selfies_list, symbol_to_idx, max_len):
        self.data = selfies_list
        self.symbol_to_idx = symbol_to_idx
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        tokens = list(sf.split_selfies(self.data[idx]))
        indices = [self.symbol_to_idx[t] for t in tokens]
        # pad with [nop] index
        pad_idx = self.symbol_to_idx["[nop]"]
        indices += [pad_idx] * (self.max_len - len(indices))
        return torch.tensor(indices[:self.max_len], dtype=torch.long)

# ── 3. load splits ─────────────────────────────────────────────────────────────
with open(SPLITS_PATH) as f:
    splits = json.load(f)

train_selfies = [all_selfies[i] for i in splits["train"]]
val_selfies   = [all_selfies[i] for i in splits["val"]]

train_dataset = SELFIESDataset(train_selfies, symbol_to_idx, max_len)
val_dataset   = SELFIESDataset(val_selfies,   symbol_to_idx, max_len)

train_loader  = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=4, pin_memory=True)
val_loader    = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)}")

# ── 4. train ───────────────────────────────────────────────────────────────────
vae = VAE(max_len=max_len, vocab_len=len(vocab), latent_dim=LATENT_DIM, embedding_dim=EMBED_DIM)

checkpoint_cb = pl.callbacks.ModelCheckpoint(
    dirpath=CKPT_DIR,
    filename="vae_geom_best",
    monitor="val_loss",
    save_top_k=1,
    mode="min"
)

trainer = pl.Trainer(
    max_epochs=MAX_EPOCHS,
    accelerator="gpu",
    devices=1,
    callbacks=[checkpoint_cb],
    log_every_n_steps=50
)

trainer.fit(vae, train_loader, val_loader)

# also save raw state dict for easy loading later
torch.save(vae.state_dict(), CKPT_DIR + "/vae_geom.pt")
print(f"VAE training complete. Checkpoint saved to {CKPT_DIR}")