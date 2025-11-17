import torch


def dice_coefficient(probs: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6):
    """
    probs, targets: (B,1,H,W), probs already thresholded or raw probs.
    """
    probs = probs.view(probs.size(0), -1)
    targets = targets.view(targets.size(0), -1)

    intersection = (probs * targets).sum(dim=1)
    dice = (2 * intersection + eps) / (
        probs.sum(dim=1) + targets.sum(dim=1) + eps
    )
    return dice.mean().item()
