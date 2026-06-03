import os
import json
import torch
import wandb
import shutil
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import PaliGemmaProcessor
from peft import PeftModel
from tqdm import tqdm

from data.augmentations import augment_image
from data.preprocessor import format_instruction


class CORDDataset(Dataset):
    def __init__(self, samples, is_train: bool = False):
        self.samples  = samples
        self.is_train = is_train

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        processed = format_instruction(sample)

        img = processed["image"]

        if self.is_train:
            img = augment_image(img)

        return {
            "image" : img,
            "prompt": processed["prompt"],
            "target": processed["target"],
        }



def build_collate_fn(processor: PaliGemmaProcessor, device: torch.device):

    def collate_fn(batch):
        images  = [s["image"]  for s in batch]   
        prompts = [s["prompt"] for s in batch]
        targets = [s["target"] for s in batch]

        encoding = processor(
            images=images,
            text=["<image> " + p for p in prompts],
            suffix=targets,
            padding="longest",
            return_tensors="pt",
        )

        input_ids      = encoding["input_ids"].to(device)
        attention_mask = encoding["attention_mask"].to(device)
        pixel_values   = encoding["pixel_values"].to(device)
        token_type_ids = encoding["token_type_ids"].to(device)


        labels = encoding["labels"].clone().to(device)

        labels[attention_mask == 0] = -100

        return {
            "pixel_values"  : pixel_values,
            "input_ids"     : input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
            "labels"        : labels,
        }

    return collate_fn


def build_dataloader(
    splits    : dict,
    split     : str,
    processor : PaliGemmaProcessor,
    device    : torch.device,
    batch_size: int = 2,
    shuffle   : bool = None,
) -> DataLoader:

    is_train = (split == "train")

    if shuffle is None:
        shuffle = is_train

    return DataLoader(
        CORDDataset(splits[split], is_train=is_train),
        batch_size  = batch_size,
        shuffle     = shuffle,
        collate_fn  = build_collate_fn(processor, device),
        num_workers = 0,
        pin_memory  = False,
    )


def training_step(model, batch):
    batch = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v
             for k, v in batch.items()}
    outputs = model(
        pixel_values   = batch["pixel_values"],
        input_ids      = batch["input_ids"],
        attention_mask = batch["attention_mask"],
        token_type_ids = batch["token_type_ids"],
        labels         = batch["labels"],
    )
    return outputs.loss



def train_loop(
    model     : PeftModel,
    processor : PaliGemmaProcessor,
    splits    : dict,
    config    : dict,
):
    batch_size       = config.get("batch_size",         2)
    grad_accum_steps = config.get("grad_accum_steps",   8)
    epochs           = config.get("epochs",             10)
    lr               = config.get("lr",                 2e-4)
    checkpoint_dir   = config.get("checkpoint_dir",     "./checkpoints")
    eval_every       = config.get("eval_every_n_steps", 10)
    drive_dir        = "/drive/MyDrive"

    os.makedirs(checkpoint_dir, exist_ok=True)
    device = next(model.parameters()).device

    loss_log  = {}
    log_path  = "/content/val_loss_log.json"

    train_loader = build_dataloader(splits, "train",      processor, device, batch_size)
    val_loader   = build_dataloader(splits, "validation", processor, device, batch_size=1)

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=0.01,
    )

    total_steps = (len(train_loader) // grad_accum_steps) * epochs
    scheduler   = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.1)

    wandb.init(
        project = config.get("wandb_project",  "paligemma-cord"),
        name    = config.get("wandb_run_name", "qlora-run"),
        config  = config,
    )

    model.train()
    global_step = 0
    accum_loss  = 0.0

    for epoch in range(epochs):

        epoch_bar = tqdm(
            train_loader,
            desc  = f"Epoch {epoch + 1}/{epochs}",
            unit  = "batch",
            leave = True,
        )

        for step, batch in enumerate(epoch_bar):

            loss = training_step(model, batch)
            (loss / grad_accum_steps).backward()
            accum_loss += loss.item()

            if (step + 1) % grad_accum_steps == 0:

                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                global_step += 1

                epoch_bar.set_postfix({
                    "loss": f"{accum_loss:.4f}",
                    "lr"  : f"{scheduler.get_last_lr()[0]:.2e}",
                    "step": global_step,
                })

                wandb.log({
                    "train/loss" : accum_loss,
                    "train/lr"   : scheduler.get_last_lr()[0],
                    "train/epoch": epoch + (step / len(train_loader)),
                    "train/step" : global_step,
                }, step=global_step)

                accum_loss = 0.0

                if global_step % eval_every == 0:

                    model.eval()
                    torch.cuda.empty_cache()

                    val_losses = []
                    val_bar    = tqdm(
                        val_loader,
                        desc  = f"  Validating (step {global_step})",
                        unit  = "batch",
                        leave = False,
                    )

                    with torch.no_grad():
                        for val_batch in val_bar:
                            v_loss = training_step(model, val_batch)
                            val_losses.append(v_loss.item())
                            torch.cuda.empty_cache()

                    mean_val_loss = sum(val_losses) / len(val_losses)

                    wandb.log({
                        "val/loss": mean_val_loss,
                        "val/step": global_step,
                    }, step=global_step)

                    ckpt_path = os.path.join(checkpoint_dir, f"step_{global_step}")
                    model.save_pretrained(ckpt_path)
                    processor.save_pretrained(ckpt_path)

                    loss_log[f"step_{global_step}"] = round(mean_val_loss, 6)

                    best_step = min(loss_log, key=loss_log.get)
                    best_loss = loss_log[best_step]

                    with open(log_path, "w") as f:
                        json.dump({
                            "checkpoints": loss_log,
                            "best_step"  : best_step,
                            "best_loss"  : best_loss,
                        }, f, indent=2)

                    try:
                        shutil.copy(log_path, f"{drive_dir}/val_loss_log.json")
                    except Exception:
                        pass  

                    tqdm.write(
                        f"  [step {global_step:>4}] "
                        f"val_loss={mean_val_loss:.4f} | "
                        f"best={best_step} ({best_loss:.4f})"
                    )

                    model.train()
                    torch.cuda.empty_cache()

    wandb.finish()

    print("\n" + "="*50)
    print("TRAINING COMPLETE — VAL LOSS PER CHECKPOINT")
    print("="*50)
    for ckpt, loss in sorted(loss_log.items(), key=lambda x: int(x[0].split("_")[1])):
        marker = " ← BEST" if ckpt == min(loss_log, key=loss_log.get) else ""
        print(f"  {ckpt:<12} val_loss={loss:.4f}{marker}")
    print("="*50)
    print(f"\nBest checkpoint: {min(loss_log, key=loss_log.get)}")
    print(f"Checkpoints saved to: {checkpoint_dir}")