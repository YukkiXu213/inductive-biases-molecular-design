import modal
from pathlib import Path

# ── Modal app setup ────────────────────────────────────────────────────────────
app = modal.App("drugdiff-training")

# ── Docker image with all dependencies ────────────────────────────────────────
image = (
    modal.Image.debian_slim(python_version="3.9")
    .pip_install([
        "numpy<2",
        "torch==2.0.1",
        "torchvision==0.15.2",
        "torchaudio==2.0.2",
        "pytorch-lightning==2.0.9",
        "selfies==2.1.1",
        "rdkit",
        "pandas",
        "scikit-learn",
        "tqdm",
        "matplotlib",
        "seaborn",
    ])
    .add_local_dir(".", remote_path="/root/DrugDiff", ignore=[
        "model/*.ckpt",
        "model/*.pt",
        "outputs/",
        ".git/",
        "__pycache__/",
        "*.pyc",
    ])
)

# ── Persistent volume to save checkpoints between runs ────────────────────────
volume = modal.Volume.from_name("drugdiff-checkpoints", create_if_missing=True)
VOLUME_PATH = "/root/checkpoints"

# ── Step 1: Train VAE ──────────────────────────────────────────────────────────
@app.function(
    image=image,
    gpu="A10G",
    timeout=3600,
    volumes={VOLUME_PATH: volume}
)
def train_vae():
    import subprocess, sys, os, shutil
    os.chdir("/root/DrugDiff")
    sys.path.insert(0, "/root/DrugDiff")

    result = subprocess.run(
        ["python", "scripts/train_vae.py"],
        capture_output=True, text=True
    )
    print("STDOUT:", result.stdout)
    print("STDERR:", result.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"train_vae.py failed:\n{result.stderr}")

    # save to persistent volume
    shutil.copytree("/root/DrugDiff/checkpoints", VOLUME_PATH + "/vae_checkpoints", dirs_exist_ok=True)
    volume.commit()
    print("VAE training done. Checkpoints saved to volume.")

# ── Step 2: Train Diffusion Model ──────────────────────────────────────────────
@app.function(
    image=image,
    gpu="A10G",
    timeout=7200,
    volumes={VOLUME_PATH: volume}
)
def train_diffusion():
    import subprocess, sys, os, shutil
    os.chdir("/root/DrugDiff")
    sys.path.insert(0, "/root/DrugDiff")

    # restore VAE checkpoints from volume
    shutil.copytree(VOLUME_PATH + "/vae_checkpoints", "/root/DrugDiff/checkpoints", dirs_exist_ok=True)

    subprocess.run(["python", "scripts/train_diffusion.py"], check=True)

    shutil.copytree("/root/DrugDiff/model", VOLUME_PATH + "/model", dirs_exist_ok=True)
    volume.commit()
    print("Diffusion model training done. Checkpoints saved to volume.")

# ── Step 3: Train Property Predictors ─────────────────────────────────────────
@app.function(
    image=image,
    gpu="A10G",
    timeout=3600,
    volumes={VOLUME_PATH: volume}
)
def train_predictors():
    import subprocess, sys, os, shutil
    os.chdir("/root/DrugDiff")
    sys.path.insert(0, "/root/DrugDiff")

    # restore checkpoints from volume
    shutil.copytree(VOLUME_PATH + "/vae_checkpoints", "/root/DrugDiff/checkpoints", dirs_exist_ok=True)

    subprocess.run(["python", "scripts/train_predictors.py"], check=True)

    shutil.copytree("/root/DrugDiff/model", VOLUME_PATH + "/model", dirs_exist_ok=True)
    volume.commit()
    print("Predictor training done. Checkpoints saved to volume.")

# ── Local entrypoint: run all three in order ───────────────────────────────────
@app.local_entrypoint()
def main():
    print("Starting Step 1: VAE Training...")
    train_vae.remote()

    print("Starting Step 2: Diffusion Model Training...")
    train_diffusion.remote()

    print("Starting Step 3: Property Predictor Training...")
    train_predictors.remote()

    print("\nAll training complete!")