from __future__ import annotations
import torch

ENDPOINT_TAUS = (0.05, 0.10, 0.20, 0.40, 0.80)
ENDPOINT_RIDGES = (0.001, 0.01, 0.1, 1.0, 10.0)

def normalize_rows(value: torch.Tensor) -> torch.Tensor:
    return value / value.norm(dim=1, keepdim=True).clamp_min(1e-12)


def pearson_rows(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    first = first - first.mean(1, keepdim=True)
    second = second - second.mean(1, keepdim=True)
    return (first * second).sum(1) / (
        first.norm(dim=1) * second.norm(dim=1)
    ).clamp_min(1e-12)


def fit_reference_krr(
    reference_keys: list[tuple[str, ...]],
    bank: dict[tuple[str, ...], dict[str, torch.Tensor]],
) -> dict[str, object]:
    """Fit the residual kernel using training-reference leave-one-out predictions."""
    x = normalize_rows(torch.stack([bank[key]["embedding"] for key in reference_keys]))
    y = torch.stack(
        [
            bank[key]["full_truth_mean"] - bank[key]["baseline"].mean(0)
            for key in reference_keys
        ]
    )
    similarity = x @ x.T
    eye = torch.eye(len(reference_keys), device=x.device)
    best = None
    for tau in ENDPOINT_TAUS:
        kernel = torch.exp((similarity - 1) / tau)
        for ridge in ENDPOINT_RIDGES:
            inverse = torch.linalg.inv(kernel + ridge * eye)
            alpha = inverse @ y
            loo = y - alpha / inverse.diag()[:, None]
            beta = float(
                ((loo * y).sum() / loo.square().sum().clamp_min(1e-12))
                .clamp(0, 1.5)
            )
            corrected = beta * loo
            mse = float((corrected - y).square().mean())
            mae = float((corrected - y).abs().mean())
            correlation = float(pearson_rows(corrected, y).mean())
            record = (
                mse,
                mae,
                -correlation,
                tau,
                ridge,
                beta,
                inverse,
                alpha,
                loo,
                corrected,
            )
            if best is None or record[:3] < best[:3]:
                best = record
    if best is None:
        raise AssertionError("No residual-kernel setting was evaluated")
    mse, mae, negative_correlation, tau, ridge, beta, _, alpha, loo, corrected = best
    max_other = (
        similarity - torch.eye(len(reference_keys), device=similarity.device) * 2
    ).max(1).values
    similarity_floor = float(torch.quantile(max_other, 0.10))
    base_mse = float(y.square().mean())
    gain = 1 - mse / max(base_mse, 1e-12)
    norm_cap = float(torch.quantile(y.norm(dim=1), 0.95) * 1.5)
    return {
        "refkeys": reference_keys,
        "x": x,
        "y": y,
        "tau": tau,
        "ridge": ridge,
        "beta": beta,
        "alpha": alpha,
        "loo": loo,
        "corrected_loo": corrected,
        "loo_mse": mse,
        "loo_mae": mae,
        "loo_pearson": -negative_correlation,
        "base_mse": base_mse,
        "loo_gain": gain,
        "similarity_floor": similarity_floor,
        "norm_cap": norm_cap,
    }


def predict_reference(
    fit: dict[str, object], item: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, dict[str, object]]:
    query = normalize_rows(item["embedding"][None, :]).squeeze(0)
    similarities = fit["x"] @ query
    kernel = torch.exp((similarities - 1) / fit["tau"])
    raw = kernel @ fit["alpha"]
    correction = fit["beta"] * raw
    enabled = fit["loo_gain"] > 0 and float(similarities.max()) >= fit["similarity_floor"]
    norm = float(correction.norm())
    clipped = False
    if norm > fit["norm_cap"] > 0:
        correction = correction * (fit["norm_cap"] / norm)
        clipped = True
    if not enabled:
        correction = torch.zeros_like(correction)
    audit = {
        "tau": fit["tau"],
        "ridge": fit["ridge"],
        "beta": fit["beta"],
        "loo_gain": fit["loo_gain"],
        "loo_mse": fit["loo_mse"],
        "loo_mae": fit["loo_mae"],
        "loo_pearson": fit["loo_pearson"],
        "max_similarity": float(similarities.max()),
        "similarity_floor": fit["similarity_floor"],
        "enabled": enabled,
        "clipped": clipped,
        "correction_norm": float(correction.norm()),
        "reference_count": len(fit["refkeys"]),
    }
    return correction, audit

