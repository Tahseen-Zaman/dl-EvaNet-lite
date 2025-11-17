import os
import torch
from torch.utils.data import DataLoader

from src.utils.config import load_config
from src.data.datasets import FloodDataset
from src.models.evanet_lite import EvaNetLite
from src.training.train_loop import Trainer


def main():
    cfg = load_config("configs/default.yaml")

    device = torch.device(cfg["train"]["device"] if torch.cuda.is_available() else "cpu")

    train_ds = FloodDataset(
        csv_path=cfg["data"]["train_csv"],
        img_size=cfg["data"]["img_size"],
        train=True,
    )
    val_ds = FloodDataset(
        csv_path=cfg["data"]["val_csv"],
        img_size=cfg["data"]["img_size"],
        train=False,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=True,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=True,
    )

    model = EvaNetLite(
        in_channels=cfg["model"]["in_channels"],
        dem_channels=cfg["model"]["dem_channels"],
        base_channels=cfg["model"]["base_channels"],
        dem_mode=cfg["model"]["dem_mode"],
    )

    trainer = Trainer(model, train_loader, val_loader, cfg.raw, device)
    trainer.fit()


if __name__ == "__main__":
    main()
