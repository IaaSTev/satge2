# utils.py
import numpy as np
import torch


def crop_with_pad(arr: np.ndarray, y1: int, y2: int, x1: int, x2: int, pad_value=0):
    """
    Crop arr[y1:y2, x1:x2] with zero padding if out-of-bounds.
    arr: (H,W) or (C,H,W)
    """
    if arr.ndim == 2:
        H, W = arr.shape
        out = np.full((y2 - y1, x2 - x1), pad_value, dtype=arr.dtype)
        yy1, yy2 = max(0, y1), min(H, y2)
        xx1, xx2 = max(0, x1), min(W, x2)
        out[(yy1 - y1):(yy2 - y1), (xx1 - x1):(xx2 - x1)] = arr[yy1:yy2, xx1:xx2]
        return out

    if arr.ndim == 3:
        C, H, W = arr.shape
        out = np.full((C, y2 - y1, x2 - x1), pad_value, dtype=arr.dtype)
        yy1, yy2 = max(0, y1), min(H, y2)
        xx1, xx2 = max(0, x1), min(W, x2)
        out[:, (yy1 - y1):(yy2 - y1), (xx1 - x1):(xx2 - x1)] = arr[:, yy1:yy2, xx1:xx2]
        return out

    raise ValueError(f"arr must be 2D or 3D, got shape={arr.shape}")


@torch.no_grad()
def dice_coeff(prob: torch.Tensor, target: torch.Tensor, eps=1e-6) -> torch.Tensor:
    """
    prob,target: (B,1,H,W), prob in [0,1], target in {0,1}
    """
    prob = prob.float()
    target = target.float()
    inter = (prob * target).sum(dim=(2, 3))
    union = prob.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    dice = (2 * inter + eps) / (union + eps)
    return dice.mean()


def make_weight_map(patch_size: int, eps: float = 1e-6) -> np.ndarray:
    """
    A simple center-weighted map for 'weighted' fusion.
    returns (H,W) float32
    """
    P = patch_size
    y = np.linspace(-1, 1, P)
    x = np.linspace(-1, 1, P)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    dist = np.sqrt(yy**2 + xx**2)
    w = 1.0 / (dist + eps)
    w = w / w.max()
    return w.astype(np.float32)
