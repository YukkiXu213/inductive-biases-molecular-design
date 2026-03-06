import torch
import pickle
import json
import selfies as sf
import pytorch_lightning as pl
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import sys

# ── paths ──────────────────────────────────────────────────────────────────────
REPO_PATH = str(Path(__file__).parent.parent.resolve())
sys.path.insert(0, REPO_PATH)
from src.models.components.vae import VAE, PropertyPredictor

DATA_PATH   = REPO_PATH + "/selfies_data.json"
SPLITS_PATH = REPO_PATH + "/data_splits.json"
CKPT_DIR    = REPO_PATH + "/checkpoints/vae"
OUT_DIR     = REPO_PATH + "/model"

# ── hyperparameters ────────────────────────────────────────────────────────────
BATCH_SIZE = 256
MAX_EPOCHS = 50
LATENT_DIM = 1024
EMBED_DIM  = 64

# ── load vocab ─────────────────────────────────────────────────────────────────
with open(CKPT_DIR + "/symbol_to_idx.pickle", "rb") as f:
    symbol_to_idx = pickle.load(f)
with open(CKPT_DIR + "/idx_to_symbol.pickle", "rb") as f:
    idx_to_symbol = pickle.load(f)
with open(CKPT_DIR + "/dataset_max_len.pickle", "rb") as f:
    max_len = pickle.load(f)

vocab_len = len(symbol_to_idx)
in_dim    = max_len * vocab_len   # flattened one-hot size (what PropertyPredictor expects)

# ── load VAE (for encoding SELFIES → one-hot) ──────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
vae = VAE(max_len=max_len, vocab_len=vocab_len, latent_dim=LATENT_DIM, embedding_dim=EMBED_DIM)
vae.load_state_dict(torch.load(CKPT_DIR + "/vae_geom.pt", map_location=device))
vae.to(device)
vae.eval()

# ── dataset ────────────────────────────────────────────────────────────────────
with open(DATA_PATH) as f:
    data = json.load(f)
with open(SPLITS_PATH) as f:
    splits = json.load(f)

all_selfies = data["selfies"]
all_qed     = data["qed"]
all_logp    = data["logp"]

class PropertyDataset(Dataset):
    """Returns (one_hot_flat, property_value) pairs."""
    def __init__(self, indices, all_selfies, all_qed, all_logp, symbol_to_idx, max_len, prop="qed"):
        self.selfies = [all_selfies[i] for i in indices]
        self.labels  = [all_qed[i] if prop == "qed" else all_logp[i] for i in indices]
        self.symbol_to_idx = symbol_to_idx
        self.max_len = max_len
        self.vocab_len = len(symbol_to_idx)

    def __len__(self):
        return len(self.selfies)

    def __getitem__(self, idx):
        tokens  = list(sf.split_selfies(self.selfies[idx]))
        indices = [self.symbol_to_idx[t] for t in tokens]
        pad_idx = self.symbol_to_idx["[nop]"]
        indices += [pad_idx] * (self.max_len - len(indices))
        indices = indices[:self.max_len]

        # one-hot encode → flatten
        one_hot = torch.zeros(self.max_len, self.vocab_len)
        for i, ind in enumerate(indices):
            one_hot[i][ind] = 1.0
        one_hot_flat = one_hot.view(-1)  # shape: (max_len * vocab_len,)

        label = torch.tensor([self.labels[idx]], dtype=torch.float32)
        return one_hot_flat, label

def train_predictor(prop_name):
    print(f"\n{'='*50}")
    print(f"Training {prop_name.upper()} predictor...")
    print(f"{'='*50}")

    train_ds = PropertyDataset(splits["train"], all_selfies, all_qed, all_logp, symbol_to_idx, max_len, prop=prop_name)
    val_ds   = PropertyDataset(splits["val"],   all_selfies, all_qed, all_logp, symbol_to_idx, max_len, prop=prop_name)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    predictor = PropertyPredictor(in_dim=in_dim)

    checkpoint_cb = pl.callbacks.ModelCheckpoint(
        dirpath=OUT_DIR,
        filename=f"{prop_name}_geom_best",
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

    trainer.fit(predictor, train_loader, val_loader)

    # also save as .ckpt with the name the generation scripts expect
    trainer.save_checkpoint(OUT_DIR + f"/{prop_name}.ckpt")
    print(f"{prop_name.upper()} predictor saved to {OUT_DIR}/{prop_name}.ckpt")

# ── train both predictors ──────────────────────────────────────────────────────
train_predictor("qed")
train_predictor("logp")

print("\nAll predictors trained successfully!")