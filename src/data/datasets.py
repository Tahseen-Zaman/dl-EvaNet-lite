import os
from typing import Callable, Optional, Dict, Any

import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset

from .transforms import ToTensorAndNormalize, RandomFlipRotate


class FloodDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        img_size: int = 256,
        train: bool = True,
        img_mean=None,
        img_std=None,
    ):
        """
        csv_path: CSV with columns [image_path, dem_path, mask_path]
        """
        self.df = pd.read_csv(csv_path)
        self.img_size = img_size
        self.train = train

        self.to_tensor = ToTensorAndNormalize(mean=img_mean, std=img_std)
        self.geo_aug = RandomFlipRotate() if train else None

    def __len__(self) -> int:
        return len(self.df)

    def _load_image(self, path: str) -> Image.Image:
        img = Image.open(path)
        img = img.convert("RGB")
        img = img.resize((self.img_size, self.img_size), resample=Image.BILINEAR)
        return img

    def _load_dem(self, path: str) -> Image.Image:
        dem = Image.open(path)
        dem = dem.convert("F")  # 32-bit float
        dem = dem.resize((self.img_size, self.img_size), resample=Image.BILINEAR)
        return dem

    def _load_mask(self, path: str) -> Image.Image:
        mask = Image.open(path)
        mask = mask.convert("L")
        mask = mask.resize((self.img_size, self.img_size), resample=Image.NEAREST)
        return mask

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        img = self._load_image(row["image_path"])
        dem = self._load_dem(row["dem_path"])
        mask = self._load_mask(row["mask_path"])

        img, dem, mask = self.to_tensor(img, dem, mask)

        # DEM normalization per-tile (could also do global)
        dem = (dem - dem.mean()) / (dem.std() + 1e-6)

        # Ensure mask is binary {0,1}
        mask = (mask > 0.5).float()

        if self.train and self.geo_aug is not None:
            img, dem, mask = self.geo_aug(img, dem, mask)

        return {
            "image": img,        # (3,H,W)
            "dem": dem,          # (1,H,W)
            "mask": mask,        # (1,H,W)
        }
