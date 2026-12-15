from __future__ import annotations

import torch
from torch.nn import functional as F


def flow_matching_loss(predicted_velocity: torch.Tensor, target_velocity: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(predicted_velocity, target_velocity)


def confounder_consistency_loss(
    predicted_x: torch.Tensor,
    source_confounders: torch.Tensor,
    projection_weight: torch.Tensor,
    projection_bias: torch.Tensor,
) -> torch.Tensor:
    predicted_confounders = predicted_x @ projection_weight + projection_bias
    return F.mse_loss(predicted_confounders, source_confounders)


def rbf_mmd(
    x: torch.Tensor, y: torch.Tensor, multiscale: bool = False
) -> torch.Tensor:
    combined = torch.cat([x.detach(), y.detach()], dim=0)
    pairwise = torch.pdist(combined)
    bandwidth = pairwise.square().median().clamp_min(1e-4)

    scales = (0.25, 0.5, 1.0, 2.0, 4.0) if multiscale else (1.0,)

    def kernel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        distances = torch.cdist(a, b).square()
        kernels = [
            torch.exp(-distances / (2.0 * bandwidth * scale))
            for scale in scales
        ]
        return torch.stack(kernels).mean(dim=0)

    return kernel(x, x).mean() + kernel(y, y).mean() - 2.0 * kernel(x, y).mean()
