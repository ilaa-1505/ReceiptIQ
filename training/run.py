import sys
sys.path.insert(0, "/kaggle/working")

import os
import torch
import shutil

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from model_setup import load_base_model, get_processor, apply_qlora
from trainer import train_loop
from data.cord_loader import load_cord_dataset

# ── Config ────────────────────────────────────────────────────────────────────

CONFIG = {
    "batch_size"         : 2,
    "grad_accum_steps"   : 8,
    "epochs"             : 2,
    "lr"                 : 5e-5,
    "checkpoint_dir"     : "/kaggle/working/checkpoints",
    "eval_every_n_steps" : 5,
    "wandb_project"      : "paligemma-cord",
    "wandb_run_name"     : "qlora-stage2",
}

DATA_DIR      = "/content"
WANDB_API_KEY = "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"   # 🔁 replace
HF_TOKEN      = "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"        # 🔁 replace
DRIVE_SAVE    = "/drive/MyDrive/paligemma_checkpoints"

os.environ["WANDB_API_KEY"] = WANDB_API_KEY


# ── Main ──────────────────────────────────────────────────────────────────────

def main():

    torch.cuda.empty_cache()
    
    print("\n[1/4] Loading CORD dataset...")

    splits = load_cord_dataset()

    for split in ["train", "validation", "test"]:
        print(f"      {split:<12} — {len(splits[split])} samples")

    print("\n[2/4] Loading PaliGemma-3B in 4-bit NF4...")
    model = load_base_model()
    print("      Base model loaded.")

    print("\n[3/4] Applying QLoRA adapters...")
    model = apply_qlora(model)
    print("      QLoRA applied.")

    print("\n[4/4] Loading PaliGemmaProcessor...")
    processor = get_processor()
    print("      Processor loaded.")

    print("\nStarting training...\n")
    train_loop(
        model     = model,
        processor = processor,
        splits    = splits,
        config    = CONFIG,
    )

    ckpt_dir = CONFIG["checkpoint_dir"]
    log_lines = []

    print("\n" + "="*50)
    print("CHECKPOINT SUMMARY")
    print("="*50)

    ckpt_folders = sorted(
        [f for f in os.listdir(ckpt_dir) if f.startswith("step_")],
        key=lambda x: int(x.split("_")[1])
    )

    for folder in ckpt_folders:
        line = f"  {folder}"
        print(line)
        log_lines.append(line)

    print("="*50)


if __name__ == "__main__":
    main()