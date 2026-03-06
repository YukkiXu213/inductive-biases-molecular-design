import torch
import pickle
import json
import pytorch_lightning as pl
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import selfies as sf
import sys

# ── paths ──────────────────────────────────────────────────────────────────────
REPO_PATH = str(Path(__file__).parent.parent.resolve())
sys.path.insert(0, REPO_PATH)
from src.models.ddpm import LatentDiffusion

DATA_PATH   = REPO_PATH + "/selfies_data.json"
SPLITS_PATH = REPO_PATH + "/data_splits.json"
CKPT_DIR    = REPO_PATH + "/checkpoints/vae"
OUT_DIR     = REPO_PATH + "/model"
Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

# path to the VAE weights trained in train_vae.py
VAE_CKPT = "/checkpoints/vae/vae_geom.pt"  # relative to REPO_PATH (as ddpm.py expects)

# ── hyperparameters ────────────────────────────────────────────────────────────
BATCH_SIZE = 256
MAX_EPOCHS = 256
INPUT_DIM  = 1024
MLP_DIMS   = 2048

# ── dataset ────────────────────────────────────────────────────────────────────
with open(CKPT_DIR + "/symbol_to_idx.pickle", "rb") as f:
    symbol_to_idx = pickle.load(f)
with open(CKPT_DIR + "/dataset_max_len.pickle", "rb") as f:
    max_len = pickle.load(f)

with open(DATA_PATH) as f:
    data = json.load(f)
with open(SPLITS_PATH) as f:
    splits = json.load(f)

all_selfies = data["selfies"]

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
        pad_idx = self.symbol_to_idx["[nop]"]
        indices += [pad_idx] * (self.max_len - len(indices))
        return torch.tensor(indices[:self.max_len], dtype=torch.long)

train_selfies = [all_selfies[i] for i in splits["train"]]
val_selfies   = [all_selfies[i] for i in splits["val"]]

train_loader = DataLoader(SELFIESDataset(train_selfies, symbol_to_idx, max_len),
                          batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
val_loader   = DataLoader(SELFIESDataset(val_selfies, symbol_to_idx, max_len),
                          batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

print(f"Train: {len(train_selfies)} | Val: {len(val_selfies)}")

# ── model ──────────────────────────────────────────────────────────────────────
# vae_ckpt=VAE_CKPT tells ddpm.py to load the VAE weights instead of a full DDPM checkpoint
model = LatentDiffusion(
    input_dim=INPUT_DIM,
    output_dim=INPUT_DIM,
    mlp_dims=MLP_DIMS,
    vae_ckpt=VAE_CKPT,
    uncond_dm_ckpt=None   # None = training mode
)

# ── train ──────────────────────────────────────────────────────────────────────
checkpoint_cb = pl.callbacks.ModelCheckpoint(
    dirpath=OUT_DIR,
    filename="drugdiff_geom_best",
    monitor="val/loss",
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

trainer.fit(model, train_loader, val_loader)
print(f"Diffusion model training complete. Checkpoint saved to {OUT_DIR}")