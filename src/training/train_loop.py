import os
from typing import Dict, Any

import torch
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from ..losses.seg_losses import BCEDiceLoss
from ..losses.physics_losses import uphill_flood_loss
from .metrics import dice_coefficient


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: Dict[str, Any],
        device: torch.device,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.device = device

        self.criterion_seg = BCEDiceLoss()
        self.lambda_phys = cfg["train"]["lambda_phys"]

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg["train"]["lr"],
            weight_decay=cfg["train"]["weight_decay"],
        )
        self.scaler = GradScaler()

        self.save_dir = cfg["train"]["save_dir"]
        os.makedirs(self.save_dir, exist_ok=True)

    def train_epoch(self, epoch: int):
        self.model.train()
        running_loss = 0.0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} [train]")
        for step, batch in enumerate(pbar):
            img = batch["image"].to(self.device)
            dem = batch["dem"].to(self.device)
            mask = batch["mask"].to(self.device)

            self.optimizer.zero_grad()

            with autocast():
                logits = self.model(img, dem)
                loss_seg = self.criterion_seg(logits, mask)
                probs = torch.sigmoid(logits)
                loss_phys = uphill_flood_loss(probs, dem, alpha=1.0)
                loss = loss_seg + self.lambda_phys * loss_phys

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            running_loss += loss.item()
            if (step + 1) % self.cfg["train"]["log_interval"] == 0:
                avg_loss = running_loss / (step + 1)
                pbar.set_postfix({"loss": f"{avg_loss:.4f}"})

        return running_loss / max(1, len(self.train_loader))

    @torch.no_grad()
    def validate(self, epoch: int):
        self.model.eval()
        total_loss = 0.0
        total_dice = 0.0
        n_batches = 0

        for batch in tqdm(self.val_loader, desc=f"Epoch {epoch} [val]"):
            img = batch["image"].to(self.device)
            dem = batch["dem"].to(self.device)
            mask = batch["mask"].to(self.device)

            logits = self.model(img, dem)
            loss_seg = self.criterion_seg(logits, mask)
            probs = torch.sigmoid(logits)
            loss_phys = uphill_flood_loss(probs, dem, alpha=1.0)
            loss = loss_seg + self.lambda_phys * loss_phys

            total_loss += loss.item()
            dice = dice_coefficient((probs > 0.5).float(), mask)
            total_dice += dice
            n_batches += 1

        return total_loss / n_batches, total_dice / n_batches

    def fit(self):
        best_val_dice = 0.0
        num_epochs = self.cfg["train"]["num_epochs"]
        val_interval = self.cfg["train"]["val_interval"]

        for epoch in range(1, num_epochs + 1):
            train_loss = self.train_epoch(epoch)
            print(f"[Epoch {epoch}] train_loss = {train_loss:.4f}")

            if epoch % val_interval == 0:
                val_loss, val_dice = self.validate(epoch)
                print(f"[Epoch {epoch}] val_loss = {val_loss:.4f}, val_dice = {val_dice:.4f}")

                if val_dice > best_val_dice:
                    best_val_dice = val_dice
                    ckpt_path = os.path.join(self.save_dir, f"best_epoch{epoch}.pt")
                    torch.save(self.model.state_dict(), ckpt_path)
                    print(f"Saved best model to {ckpt_path}")
