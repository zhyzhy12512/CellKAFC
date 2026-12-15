from __future__ import annotations
import math
import torch
from torch import nn
from cellkafc.model import PopulationConditionalVelocityField
from cellkafc.gene_priors import UniversalThreeExpertVelocityField

class PairFeatureVelocityField(PopulationConditionalVelocityField):
    """Encode symmetric features for two-component interventions."""

    def encode_pair_interaction_features(
        self, perturbations: torch.Tensor
    ) -> torch.Tensor:
        if perturbations.ndim != 2 or perturbations.shape[1] != 2:
            raise ValueError("Pair features require exactly two token slots")
        flat_tokens = perturbations.reshape(-1)
        unique_tokens, inverse = torch.unique(
            flat_tokens, sorted=False, return_inverse=True
        )
        unique_condition = self._encode_perturbation_tokens(unique_tokens)
        token_condition = unique_condition[inverse].reshape(
            *perturbations.shape, unique_condition.shape[-1]
        )
        first = token_condition[:, 0]
        second = token_condition[:, 1]
        features = torch.cat(
            [first + second, (first - second).abs(), first * second], dim=-1
        )
        if self.perturbation_padding_idx is not None:
            pair_mask = perturbations.ne(self.perturbation_padding_idx).all(
                dim=1, keepdim=True
            )
            features = features * pair_mask.to(features.dtype)
        return features

    def encode_graph_effect_features(
        self, perturbations: torch.Tensor
    ) -> torch.Tensor:
        """Return the pair features used by the effect-space correction."""
        return self.encode_pair_interaction_features(perturbations)


class PairInteractionResidualHead(nn.Module):
    """Bounded symmetric correction in ICA effect space, active only for pairs."""

    def __init__(
        self,
        feature_dim: int,
        effect_scale: torch.Tensor,
        rank: int,
        gate_max: float,
        gate_init: float,
        dropout: float,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("Pair interaction rank must be positive")
        if not 0 < gate_init < gate_max <= 1:
            raise ValueError("Pair gate must satisfy 0 < init < max <= 1")
        if effect_scale.ndim != 1:
            raise ValueError("Effect scale must be one-dimensional")
        self.register_buffer(
            "effect_scale", effect_scale.detach().clone().clamp_min(1e-6)
        )
        self.gate_max = float(gate_max)
        self.network = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, rank, bias=False),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(rank, effect_scale.numel()),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)
        initial_fraction = gate_init / gate_max
        self.gate_logit = nn.Parameter(
            torch.tensor(math.log(initial_fraction / (1.0 - initial_fraction)))
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        pair_mask = features.abs().sum(dim=1, keepdim=True).gt(0)
        gate = self.gate_max * torch.sigmoid(self.gate_logit)
        residual = gate * self.effect_scale * torch.tanh(self.network(features))
        return residual * pair_mask.to(residual.dtype)

    @torch.no_grad()
    def gate_value(self) -> float:
        return float(self.gate_max * torch.sigmoid(self.gate_logit))



class UniversalThreeExpertPairFeatureVelocityField(
    UniversalThreeExpertVelocityField, PairFeatureVelocityField
):
    """Gene prior field with symmetric pair features."""
