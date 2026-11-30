"""
Loss functions. All take (pred, target, mask), shape (B, 1, H, W), in physical units.

    rel_l2     ||e|| / ||u||                                        (baseline)
    h1         relative H1, finite differences ACROSS the membrane  (E3)
    h1_masked  relative H1, differences across the membrane left out (E3, colleague's suggestion)

Gradients are forward differences divided by the true pixel spacing h = 1/(n-1).
Array axis -2 is x and axis -1 is y.
"""
import torch
import torch.nn as nn


def fd_differences(u: torch.Tensor, h: float) -> tuple:
    """Forward-difference gradients (du/dx, du/dy)."""
    dx = (u[..., 1:, :] - u[..., :-1, :]) / h
    dy = (u[..., :, 1:] - u[..., :, :-1]) / h
    return dx, dy


def same_side(mask: torch.Tensor) -> tuple:
    """True for neighbouring pixel pairs on the same side of the membrane."""
    sx = mask[..., 1:, :] == mask[..., :-1, :]
    sy = mask[..., :, 1:] == mask[..., :, :-1]
    return sx, sy


def per_sample_sum(t: torch.Tensor) -> torch.Tensor:
    return t.flatten(1).sum(dim=1)


def rel_l2_per_sample(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(per_sample_sum((pred - target) ** 2) / per_sample_sum(target ** 2))


def rel_h1_per_sample(pred, target, mask, across_membrane: bool = False) -> torch.Tensor:
    """
    Relative H1 norm of the error. With across_membrane=False this is the
    'broken' H1 norm: gradients are only taken inside each subdomain, because
    u jumps at the membrane and has no gradient there.
    """
    h = 1.0 / (target.shape[-1] - 1)
    e = pred - target
    edx, edy = fd_differences(e, h)
    tdx, tdy = fd_differences(target, h)
    if not across_membrane:
        sx, sy = same_side(mask)
        edx, edy, tdx, tdy = edx * sx, edy * sy, tdx * sx, tdy * sy
    num = per_sample_sum(e ** 2) + per_sample_sum(edx ** 2) + per_sample_sum(edy ** 2)
    den = per_sample_sum(target ** 2) + per_sample_sum(tdx ** 2) + per_sample_sum(tdy ** 2)
    return torch.sqrt(num / den)


class RelL2Loss(nn.Module):
    def forward(self, pred, target, mask=None):
        return rel_l2_per_sample(pred, target).mean()


class RelH1Loss(nn.Module):
    def __init__(self, across_membrane: bool):
        super().__init__()
        self.across_membrane = across_membrane

    def forward(self, pred, target, mask):
        return rel_h1_per_sample(pred, target, mask, self.across_membrane).mean()


def get_loss(name: str) -> nn.Module:
    losses = {
        "rel_l2": RelL2Loss(),
        "h1": RelH1Loss(across_membrane=True),
        "h1_masked": RelH1Loss(across_membrane=False),
    }
    return losses[name]


if __name__ == "__main__":
    pred, target = torch.rand(4, 1, 64, 64), torch.rand(4, 1, 64, 64)
    mask = (torch.rand(4, 1, 64, 64) > 0.5).float()
    for name in ["rel_l2", "h1", "h1_masked"]:
        print(f"{name}: {get_loss(name)(pred, target, mask).item():.4f}")
