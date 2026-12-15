from __future__ import annotations
import math
import torch
from torch import nn
from cellkafc.model import PopulationConditionalVelocityField

class TrueThreeExpertVelocityField(PopulationConditionalVelocityField):
    """Three peer perturbation experts with one normalized token-level router.

    The experts are deliberately constructed independently:

    * scGPT uses only the frozen pretrained token table and its projection;
    * coexpression uses a graph-native structural token table that contains no
      scGPT features;
    * ESM2 uses frozen protein-sequence features in a masked input slot.

    The parent initializes shared layers; this encoder uses the three
    source-specific adapters for its condition representation.
    """

    _coexpr_graph_embeddings: torch.Tensor | None = None
    _esm2_relation_embeddings: torch.Tensor | None = None
    _esm2_relation_mask: torch.Tensor | None = None
    _relation_dim: int = 64
    _dropout: float = 0.05
    _expert_dropout: float = 0.05
    _initial_weights: tuple[float, float, float] = (0.65, 0.30, 0.05)
    last_instance: "TrueThreeExpertVelocityField | None" = None

    @classmethod
    def configure_three_experts(
        cls,
        coexpr_graph_embeddings: torch.Tensor,
        esm2_relation_embeddings: torch.Tensor,
        esm2_relation_mask: torch.Tensor,
        relation_dim: int = 64,
        dropout: float = 0.05,
        expert_dropout: float = 0.05,
        initial_weights: tuple[float, float, float] = (0.65, 0.30, 0.05),
    ) -> None:
        if coexpr_graph_embeddings.ndim != 2:
            raise ValueError("Coexpression graph embeddings must be a matrix")
        if (
            esm2_relation_embeddings.ndim != 3
            or esm2_relation_embeddings.shape[1] != 4
        ):
            raise ValueError("ESM2 embeddings must have four relation channels")
        if tuple(esm2_relation_mask.shape) != tuple(
            esm2_relation_embeddings.shape[:2]
        ):
            raise ValueError("ESM2 relation mask does not align with embeddings")
        if coexpr_graph_embeddings.shape[0] != esm2_relation_embeddings.shape[0]:
            raise ValueError("The three expert token tables must align")
        if not 0.0 <= expert_dropout < 1.0 / 3.0:
            raise ValueError("expert_dropout must lie in [0, 1/3)")
        if len(initial_weights) != 3 or any(value <= 0 for value in initial_weights):
            raise ValueError("All three initial router weights must be positive")
        total = float(sum(initial_weights))
        cls._coexpr_graph_embeddings = (
            coexpr_graph_embeddings.detach().cpu().float().clone()
        )
        cls._esm2_relation_embeddings = (
            esm2_relation_embeddings.detach().cpu().float().clone()
        )
        cls._esm2_relation_mask = (
            esm2_relation_mask.detach().cpu().bool().clone()
        )
        cls._relation_dim = int(relation_dim)
        cls._dropout = float(dropout)
        cls._expert_dropout = float(expert_dropout)
        cls._initial_weights = tuple(float(value) / total for value in initial_weights)

    def __init__(self, *args: object, **kwargs: object) -> None:
        if (
            self._coexpr_graph_embeddings is None
            or self._esm2_relation_embeddings is None
            or self._esm2_relation_mask is None
        ):
            raise RuntimeError("Configure all three experts before construction")
        super().__init__(*args, **kwargs)
        coexpr = self._coexpr_graph_embeddings
        esm2 = self._esm2_relation_embeddings
        esm2_mask = self._esm2_relation_mask
        if coexpr.shape[0] != self.perturbation_embedding.num_embeddings:
            raise ValueError("Graph-native rows do not align with perturbation tokens")
        if esm2.shape[0] != self.perturbation_embedding.num_embeddings:
            raise ValueError("ESM2 rows do not align with perturbation tokens")

        self.register_buffer("coexpr_graph_embeddings", coexpr)
        self.register_buffer(
            "coexpr_graph_mask", coexpr.square().sum(dim=-1).gt(0)
        )
        self.register_buffer("esm2_relation_embeddings", esm2)
        self.register_buffer("esm2_relation_mask", esm2_mask)
        self.three_expert_dropout = self._expert_dropout

        condition_dim = int(self.perturbation_projection[1].out_features)
        self.coexpr_graph_projection = nn.Sequential(
            nn.LayerNorm(coexpr.shape[-1]),
            nn.Linear(coexpr.shape[-1], condition_dim),
            nn.SiLU(),
            nn.Dropout(self._dropout),
        )
        self.esm2_relation_projection = nn.Sequential(
            nn.LayerNorm(esm2.shape[-1]),
            nn.Linear(esm2.shape[-1], self._relation_dim),
            nn.SiLU(),
        )
        self.esm2_graph_projection = nn.Sequential(
            nn.LayerNorm(4 * self._relation_dim),
            nn.Linear(4 * self._relation_dim, condition_dim),
            nn.SiLU(),
            nn.Dropout(self._dropout),
            nn.Linear(condition_dim, condition_dim),
        )
        nn.init.xavier_uniform_(self.esm2_graph_projection[-1].weight, gain=0.05)
        nn.init.zeros_(self.esm2_graph_projection[-1].bias)

        self.three_expert_router = nn.Linear(3 * condition_dim + 2, 3)
        nn.init.zeros_(self.three_expert_router.weight)
        with torch.no_grad():
            self.three_expert_router.bias.copy_(
                torch.tensor(
                    [math.log(value) for value in self._initial_weights],
                    dtype=self.three_expert_router.bias.dtype,
                )
            )
        type(self).last_instance = self

    @staticmethod
    def _match_rms(
        reference: torch.Tensor, candidate: torch.Tensor, available: torch.Tensor
    ) -> torch.Tensor:
        reference_rms = reference.square().mean(dim=-1, keepdim=True).sqrt()
        candidate_rms = candidate.square().mean(dim=-1, keepdim=True).sqrt()
        scale = (reference_rms / candidate_rms.clamp_min(1e-6)).detach()
        return candidate * scale * available.to(candidate.dtype)

    def _encode_three_expert_tokens(
        self, tokens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        raw_scgpt = self.perturbation_embedding(tokens)
        if self.perturbation_adapter is not None:
            raw_scgpt = self.perturbation_adapter(raw_scgpt)
        scgpt_condition = self.perturbation_projection(raw_scgpt)

        has_coexpr = self.coexpr_graph_mask[tokens].unsqueeze(-1)
        coexpr_condition = self.coexpr_graph_projection(
            self.coexpr_graph_embeddings[tokens]
        )
        coexpr_condition = self._match_rms(
            scgpt_condition, coexpr_condition, has_coexpr
        )

        relations = self.esm2_relation_embeddings[tokens]
        relation_mask = self.esm2_relation_mask[tokens]
        projected_relations = self.esm2_relation_projection(relations)
        projected_relations = projected_relations * relation_mask.unsqueeze(-1).to(
            projected_relations.dtype
        )
        esm2_condition = self.esm2_graph_projection(
            projected_relations.flatten(start_dim=-2)
        )
        has_esm2 = relation_mask.any(dim=-1, keepdim=True)
        esm2_condition = self._match_rms(
            scgpt_condition, esm2_condition, has_esm2
        )

        coexpr_confidence = has_coexpr.to(scgpt_condition.dtype)
        esm2_confidence = relation_mask.float().mean(dim=-1, keepdim=True)
        logits = self.three_expert_router(
            torch.cat(
                [
                    scgpt_condition,
                    coexpr_condition,
                    esm2_condition,
                    coexpr_confidence,
                    esm2_confidence,
                ],
                dim=-1,
            )
        )
        availability = torch.cat(
            [
                torch.ones_like(has_coexpr),
                has_coexpr,
                has_esm2,
            ],
            dim=-1,
        )
        logits = logits.masked_fill(~availability, -1e4)
        weights = torch.softmax(logits, dim=-1)

        if self.training and self.three_expert_dropout > 0:
            draw = torch.rand_like(weights[..., :1])
            p = self.three_expert_dropout
            scgpt_only = draw < p
            coexpr_only = (draw >= p) & (draw < 2.0 * p) & has_coexpr
            esm2_only = (draw >= 2.0 * p) & (draw < 3.0 * p) & has_esm2
            weights = torch.where(
                scgpt_only,
                torch.tensor([1.0, 0.0, 0.0], device=weights.device),
                weights,
            )
            weights = torch.where(
                coexpr_only,
                torch.tensor([0.0, 1.0, 0.0], device=weights.device),
                weights,
            )
            weights = torch.where(
                esm2_only,
                torch.tensor([0.0, 0.0, 1.0], device=weights.device),
                weights,
            )
        return scgpt_condition, coexpr_condition, esm2_condition, weights

    def _encode_perturbation_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        scgpt, coexpr, esm2, weights = self._encode_three_expert_tokens(tokens)
        experts = torch.stack([scgpt, coexpr, esm2], dim=-2)
        return (weights.unsqueeze(-1) * experts).sum(dim=-2)

    # The parent graph gate is not part of the actual three-expert path.
    def graph_gate_values(self) -> None:
        return None

    def graph_residual_scale_values(self) -> None:
        return None

    @torch.no_grad()
    def three_expert_summary(
        self, vocabulary: tuple[str, ...]
    ) -> dict[str, object]:
        tokens = torch.arange(
            len(vocabulary), device=self.perturbation_embedding.weight.device
        )
        _, _, _, weights = self._encode_three_expert_tokens(tokens)
        has_esm2 = self.esm2_relation_mask[tokens].any(dim=-1)
        names = ("scgpt", "coexpression", "esm2")
        mean_all = weights.mean(dim=0)
        mean_covered = weights[has_esm2].mean(dim=0)
        return {
            "mode": "scgpt_coexpression_esm2",
            "expert_names": list(names),
            "initial_weights": list(self._initial_weights),
            "expert_dropout": self.three_expert_dropout,
            "esm2_covered_genes": int(has_esm2.sum().cpu()),
            "mean_weights_all": {
                name: float(value)
                for name, value in zip(names, mean_all.cpu().tolist())
            },
            "mean_weights_esm2_covered": {
                name: float(value)
                for name, value in zip(names, mean_covered.cpu().tolist())
            },
            "per_gene": {
                gene: {
                    **{
                        name: float(value)
                        for name, value in zip(names, row)
                    },
                    "has_esm2": bool(covered),
                }
                for gene, row, covered in zip(
                    vocabulary,
                    weights.cpu().tolist(),
                    has_esm2.cpu().tolist(),
                )
            },
        }


class ESM2ThreeExpertVelocityField(TrueThreeExpertVelocityField):
    """Three peer experts: scGPT, graph-native coexpression, and ESM2.

    ESM2 is placed in one relation slot of the already validated three-peer
    architecture. It therefore produces a complete condition vector through
    its own projection and participates in the same normalized token router;
    it is not gated into the scGPT branch.
    """

    last_instance: "ESM2ThreeExpertVelocityField | None" = None

    @classmethod
    def configure_esm2_three_experts(
        cls,
        coexpr_graph_embeddings: torch.Tensor,
        esm2_embeddings: torch.Tensor,
        relation_dim: int = 256,
        dropout: float = 0.05,
        expert_dropout: float = 0.05,
        initial_weights: tuple[float, float, float] = (0.65, 0.30, 0.05),
    ) -> None:
        if coexpr_graph_embeddings.ndim != 2:
            raise ValueError("Coexpression embeddings must be a matrix")
        if esm2_embeddings.ndim != 2:
            raise ValueError("ESM2 embeddings must be a matrix")
        if coexpr_graph_embeddings.shape[0] != esm2_embeddings.shape[0]:
            raise ValueError("Coexpression and ESM2 token tables must align")

        # Reuse the tested generic third-expert path. Only the first relation
        # slot is populated; the remaining slots are exactly unavailable.
        relations = torch.zeros(
            esm2_embeddings.shape[0],
            4,
            esm2_embeddings.shape[1],
            dtype=esm2_embeddings.dtype,
        )
        relation_mask = torch.zeros(
            esm2_embeddings.shape[0], 4, dtype=torch.bool
        )
        has_esm2 = esm2_embeddings.square().sum(dim=-1).gt(0)
        relations[:, 0] = esm2_embeddings
        relation_mask[:, 0] = has_esm2
        super().configure_three_experts(
            coexpr_graph_embeddings,
            relations,
            relation_mask,
            relation_dim=relation_dim,
            dropout=dropout,
            expert_dropout=expert_dropout,
            initial_weights=initial_weights,
        )

    @torch.no_grad()
    def esm2_three_expert_summary(
        self, vocabulary: tuple[str, ...]
    ) -> dict[str, object]:
        summary = super().three_expert_summary(vocabulary)
        summary["mode"] = "scgpt_coexpression_esm2"
        return summary


class UniversalThreeExpertVelocityField(ESM2ThreeExpertVelocityField):
    """Gene prior field for vocabulary-aligned scGPT, graph, and ESM2 tables."""

    last_instance: "UniversalThreeExpertVelocityField | None" = None

    @classmethod
    def configure_universal_three_experts(
        cls,
        coexpression_embeddings: torch.Tensor,
        esm2_embeddings: torch.Tensor,
        adapter_dim: int = 256,
        projection_dropout: float = 0.05,
        expert_dropout: float = 0.05,
        initial_weights: tuple[float, float, float] = (0.65, 0.30, 0.05),
    ) -> None:
        cls.configure_esm2_three_experts(
            coexpression_embeddings,
            esm2_embeddings,
            relation_dim=adapter_dim,
            dropout=projection_dropout,
            expert_dropout=expert_dropout,
            initial_weights=initial_weights,
        )

    @torch.no_grad()
    def universal_three_expert_summary(
        self, vocabulary: tuple[str, ...]
    ) -> dict[str, object]:
        summary = self.esm2_three_expert_summary(vocabulary)
        summary.update(
            {
                "mode": "universal_scgpt_coexpression_esm2_three_peer_experts",
                "dataset_specific_architecture": False,
                "supports_variable_perturbation_order": True,
            }
        )
        return summary

