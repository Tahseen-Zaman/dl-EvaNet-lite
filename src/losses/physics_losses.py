import torch
import torch.nn.functional as F


def _shift(t: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """
    Shift tensor in H,W with replicate padding.
    dy>0: down, dy<0: up
    dx>0: right, dx<0: left
    """
    b, c, h, w = t.shape
    pad_top = max(dy, 0)
    pad_bottom = max(-dy, 0)
    pad_left = max(dx, 0)
    pad_right = max(-dx, 0)
    t_padded = F.pad(t, (pad_left, pad_right, pad_top, pad_bottom), mode="replicate")
    return t_padded[
        :, :, pad_bottom : pad_bottom + h, pad_right : pad_right + w
    ]  # careful with indexing order


def uphill_flood_loss(
    probs: torch.Tensor,
    dem: torch.Tensor,
    alpha: float = 1.0,
    mask_valid: torch.Tensor = None,
) -> torch.Tensor:
    """
    Penalize high flood probability on pixels that are much higher than
    neighboring non-flood pixels.

    probs: (B,1,H,W) in [0,1]
    dem:   (B,1,H,W) normalized
    mask_valid: (B,1,H,W) or None
    """
    # neighbor shifts
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)]

    penalty = 0.0
    for dy, dx in dirs:
        dem_n = _shift(dem, dy, dx)
        probs_n = _shift(probs, dy, dx)

        # positive slope: center higher than neighbor
        slope = dem - dem_n
        slope_pos = torch.relu(slope)

        neighbor_dry = 1.0 - probs_n  # penalize more if neighbor is predicted dry

        # penalty where center is flooded & neighbor dry & center higher
        p = probs * neighbor_dry * slope_pos
        penalty = penalty + p

    if mask_valid is not None:
        penalty = penalty * mask_valid

    loss = penalty.mean() * alpha
    return loss
