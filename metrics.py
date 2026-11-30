"""
Test metrics, per sample, all relative (divide by the norm of the true u).

    rel_l2, rel_h1                 whole domain (H1 = broken H1, see loss.py)
    rel_l2_<region>, rel_h1_<region>  for region = inside, band, outside

The membrane band is the set of pixels within k pixels of the membrane, with
k chosen so the band has the same PHYSICAL width at every resolution
(1 pixel at 64 x 64, 2 at 128, 4 at 256).
"""
import torch
import torch.nn.functional as F

from loss import fd_differences, same_side, per_sample_sum, rel_l2_per_sample, rel_h1_per_sample

METRICS = [
    "rel_l2", "rel_h1",
    "rel_l2_inside", "rel_l2_band", "rel_l2_outside",
    "rel_h1_inside", "rel_h1_band", "rel_h1_outside",
]


def band_halfwidth(res: int) -> int:
    return max(1, round(res / 64))


def membrane_band(mask: torch.Tensor, k: int) -> torch.Tensor:
    """Pixels within k pixels of a mask change (dilation minus erosion)."""
    dilated = F.max_pool2d(mask, 2 * k + 1, stride=1, padding=k)
    eroded = 1.0 - F.max_pool2d(1.0 - mask, 2 * k + 1, stride=1, padding=k)
    return (dilated - eroded) > 0.5


def region_rel_l2(pred, target, region):
    r = region.float()
    num = per_sample_sum((pred - target) ** 2 * r)
    den = per_sample_sum(target ** 2 * r)
    return torch.sqrt(num / den.clamp_min(1e-30))


def region_rel_h1(pred, target, mask, region):
    """Broken H1 restricted to a region: only pixel pairs with both ends in the region and on the same side."""
    h = 1.0 / (target.shape[-1] - 1)
    r = region.float()
    sx, sy = same_side(mask)
    rx = r[..., 1:, :] * r[..., :-1, :] * sx
    ry = r[..., :, 1:] * r[..., :, :-1] * sy
    e = pred - target
    edx, edy = fd_differences(e, h)
    tdx, tdy = fd_differences(target, h)
    num = per_sample_sum(e ** 2 * r) + per_sample_sum(edx ** 2 * rx) + per_sample_sum(edy ** 2 * ry)
    den = per_sample_sum(target ** 2 * r) + per_sample_sum(tdx ** 2 * rx) + per_sample_sum(tdy ** 2 * ry)
    return torch.sqrt(num / den.clamp_min(1e-30))


def compute_metrics(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> dict:
    """pred, target, mask: (B, 1, H, W). Returns a dict of (B,) tensors."""
    band = membrane_band(mask, band_halfwidth(mask.shape[-1]))
    regions = {
        "inside": (mask > 0.5) & ~band,
        "band": band,
        "outside": (mask < 0.5) & ~band,
    }
    out = {
        "rel_l2": rel_l2_per_sample(pred, target),
        "rel_h1": rel_h1_per_sample(pred, target, mask, across_membrane=False),
    }
    for name, region in regions.items():
        out[f"rel_l2_{name}"] = region_rel_l2(pred, target, region)
        out[f"rel_h1_{name}"] = region_rel_h1(pred, target, mask, region)
    return out
