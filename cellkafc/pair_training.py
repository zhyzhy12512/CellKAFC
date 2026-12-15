"""Training objective for the CellKAFC two-intervention residual head."""

from __future__ import annotations

import torch

from cellkafc.pair import PairInteractionResidualHead


def fit_pair_head(features, base_effect, target_effect, base_gene,
                  target_gene, effect_decoder, train_indices, *, seed,
                  steps=500, rank=8, gate_max=0.2, gate_init=0.05,
                  dropout=0.05, learning_rate=1e-3, weight_decay=1e-3,
                  cosine_weight=0.05, gene_weight=1.0, l1_weight=0.001):
    """Fit on training-condition pairs; no query expression is an input."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    index = torch.as_tensor(train_indices, dtype=torch.long, device=features.device)
    effect_scale = torch.quantile(target_effect[index].abs(), 0.9, dim=0).clamp_min(1e-5)
    head = PairInteractionResidualHead(
        feature_dim=features.shape[1], effect_scale=effect_scale,
        rank=rank, gate_max=gate_max, gate_init=gate_init, dropout=dropout,
    ).to(features.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=learning_rate,
                                  weight_decay=weight_decay)
    target_gene_train = target_gene[index]
    magnitude = torch.quantile(target_gene_train.abs(), 0.9, dim=1, keepdim=True)
    gene_weights = 1.0 + 4.0 * torch.clamp(
        target_gene_train.abs() / (magnitude + 1e-6), max=5.0
    )
    for _ in range(steps):
        residual = head(features[index])
        corrected_effect = base_effect[index] + residual
        corrected_gene = base_gene[index] + residual @ effect_decoder
        effect_loss = torch.nn.functional.smooth_l1_loss(
            corrected_effect, target_effect[index]
        )
        direction_loss = 1.0 - torch.nn.functional.cosine_similarity(
            corrected_effect, target_effect[index], dim=1
        ).mean()
        gene_loss = (gene_weights * (corrected_gene - target_gene_train).square()).mean()
        sparsity = residual.abs().mean()
        loss = (effect_loss + cosine_weight * direction_loss
                + gene_weight * gene_loss + l1_weight * sparsity)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()
    return head.eval()
