from typing import Dict, Tuple
import random

import torch
import torchvision.transforms.functional as TF


class RandomFlipRotate:
    """Apply same geometric transforms to image, dem, mask."""

    def __call__(
        self, image: torch.Tensor, dem: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # image: (C,H,W), dem: (1,H,W), mask: (1,H,W)
        if random.random() < 0.5:
            image = TF.hflip(image)
            dem = TF.hflip(dem)
            mask = TF.hflip(mask)

        if random.random() < 0.5:
            image = TF.vflip(image)
            dem = TF.vflip(dem)
            mask = TF.vflip(mask)

        # 0, 90, 180, 270
        k = random.randint(0, 3)
        if k > 0:
            image = torch.rot90(image, k, dims=(1, 2))
            dem = torch.rot90(dem, k, dims=(1, 2))
            mask = torch.rot90(mask, k, dims=(1, 2))

        return image, dem, mask


class ToTensorAndNormalize:
    """Convert PIL images to tensors and normalize."""

    def __init__(self, mean=None, std=None):
        # If None, assume [0,1] input and no normalization
        self.mean = mean
        self.std = std

    def __call__(self, img, dem, mask):
        # img, dem, mask are PIL images
        img = TF.to_tensor(img)  # (C,H,W) float32 in [0,1]
        dem = TF.to_tensor(dem)  # (1,H,W) or (C,H,W)
        if dem.ndim == 3 and dem.shape[0] > 1:
            # if multi-channel dem, keep as-is
            pass
        mask = TF.to_tensor(mask)  # (1,H,W) in [0,1]

        if self.mean is not None and self.std is not None:
            img = TF.normalize(img, self.mean, self.std)

        return img, dem, mask
