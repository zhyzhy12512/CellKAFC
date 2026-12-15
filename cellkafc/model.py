from __future__ import annotations
import math
import torch
from torch import nn
from cellkafc.config import ModelConfig

class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        frequencies = torch.exp(
            torch.arange(half, device=time.device, dtype=time.dtype)
            * (-math.log(10_000.0) / max(half - 1, 1))
        )
        angles = time[:, None] * frequencies[None, :]
        embedding = torch.cat([angles.sin(), angles.cos()], dim=-1)
        if embedding.shape[1] < self.dim:
            embedding = torch.nn.functional.pad(embedding, (0, 1))
        return embedding


class ConditionalResidualBlock(nn.Module):
    def __init__(self, dim: int, condition_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.modulation = nn.Linear(condition_dim, 2 * dim)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)
        self.block = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(
        self, x: torch.Tensor, condition: torch.Tensor
    ) -> torch.Tensor:
        scale, shift = self.modulation(condition).chunk(2, dim=-1)
        modulated = self.norm(x) * (1.0 + scale) + shift
        return x + self.block(modulated)


class ResidualMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ResidualEmbeddingAdapter(nn.Module):
    """Small residual adapter that preserves the pretrained representation at init."""

    def __init__(
        self,
        dim: int,
        bottleneck_dim: int,
        dropout: float,
        zero_init: bool = False,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, bottleneck_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck_dim, dim),
        )
        if zero_init:
            nn.init.zeros_(self.block[-1].weight)
        else:
            nn.init.normal_(self.block[-1].weight, std=1e-3)
        nn.init.zeros_(self.block[-1].bias)

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        return embedding + self.block(embedding)


class PopulationConditionalVelocityField(nn.Module):
    """Velocity field conditioned on cell state without a paired source cell."""

    def __init__(
        self,
        effect_dim: int,
        confounder_dim: int,
        n_perturbations: int,
        config: ModelConfig,
        perturbation_padding_idx: int | None = None,
        pretrained_perturbation_embeddings: torch.Tensor | None = None,
        graph_perturbation_embeddings: torch.Tensor | None = None,
        graph_neighbor_embeddings: torch.Tensor | None = None,
        graph_neighbor_weights: torch.Tensor | None = None,
        graph_neighbor_correlations: torch.Tensor | None = None,
        graph_edge_stability: torch.Tensor | None = None,
        graph_reliability: torch.Tensor | None = None,
        graph_message_construction: str = "weighted",
        graph_softmax_beta: float = 20.0,
        graph_similarity_temperature: float = 0.5,
        graph_correlation_scale: float = 5.0,
        graph_stability_scale: float = 3.0,
        freeze_perturbation_embeddings: bool = True,
        graph_gate_bias: float = 1.0,
        graph_adapter_dim: int = 64,
        graph_dropout: float = 0.0,
        graph_residual_gate_max: float = 0.0,
        graph_residual_gate_init: float = 0.05,
        graph_zero_init: bool = False,
        graph_message_enabled: bool = True,
        pretrained_adapter_dim: int = 0,
        pretrained_adapter_zero_init: bool = False,
        pretrained_adapter_dropout: float = 0.0,
        pair_interaction: bool = False,
        pair_interaction_dropout: float = 0.0,
        secondary_perturbation_embeddings: torch.Tensor | None = None,
        secondary_fusion_dropout: float = 0.0,
        secondary_gate_bias: float = -2.0,
        secondary_condition_mode: str = "gated_fusion",
    ) -> None:
        super().__init__()
        graph_message_modes = {
            "weighted",
            "signed_linear",
            "signed_softmax",
            "signed_softmax_reliability",
            "relation_attention",
        }
        if graph_message_construction not in graph_message_modes:
            raise ValueError(
                "Graph message construction must be one of "
                f"{sorted(graph_message_modes)}"
            )
        if graph_softmax_beta <= 0:
            raise ValueError("Graph softmax beta must be positive")
        if graph_similarity_temperature <= 0:
            raise ValueError("Graph similarity temperature must be positive")
        if graph_correlation_scale < 0:
            raise ValueError("Graph correlation scale cannot be negative")
        if graph_stability_scale < 0:
            raise ValueError("Graph stability scale cannot be negative")
        if secondary_condition_mode not in {"gated_fusion", "dual_branch"}:
            raise ValueError(
                "Secondary condition mode must be 'gated_fusion' or 'dual_branch'"
            )
        if (
            secondary_condition_mode == "dual_branch"
            and secondary_perturbation_embeddings is None
        ):
            raise ValueError(
                "Dual-branch conditioning requires secondary perturbation embeddings"
            )
        self.secondary_condition_mode = secondary_condition_mode
        self.perturbation_padding_idx = perturbation_padding_idx
        self.time_embedding = SinusoidalTimeEmbedding(config.time_dim)
        if pretrained_perturbation_embeddings is None:
            self.perturbation_embedding = nn.Embedding(
                n_perturbations,
                config.perturbation_dim,
                padding_idx=perturbation_padding_idx,
            )
            self.perturbation_projection = nn.Identity()
        else:
            if pretrained_perturbation_embeddings.shape[0] != n_perturbations:
                raise ValueError(
                    "Pretrained perturbation embeddings must have one row per token"
                )
            self.perturbation_embedding = nn.Embedding.from_pretrained(
                pretrained_perturbation_embeddings,
                freeze=freeze_perturbation_embeddings,
                padding_idx=perturbation_padding_idx,
            )
            self.perturbation_projection = nn.Sequential(
                nn.LayerNorm(pretrained_perturbation_embeddings.shape[1]),
                nn.Linear(
                    pretrained_perturbation_embeddings.shape[1],
                    config.perturbation_dim,
                ),
                nn.SiLU(),
            )
        self.perturbation_adapter: ResidualEmbeddingAdapter | None = None
        if pretrained_adapter_dim > 0:
            if pretrained_perturbation_embeddings is None:
                raise ValueError("The pretrained adapter requires pretrained embeddings")
            self.perturbation_adapter = ResidualEmbeddingAdapter(
                pretrained_perturbation_embeddings.shape[1],
                pretrained_adapter_dim,
                pretrained_adapter_dropout,
                zero_init=pretrained_adapter_zero_init,
            )
        self.graph_perturbation_embedding: nn.Embedding | None = None
        self.graph_perturbation_projection: nn.Module | None = None
        self.graph_gate: nn.Linear | None = None
        self.graph_adapter: ResidualEmbeddingAdapter | None = None
        self.graph_message: nn.Module | None = None
        self.graph_residual_gate_max = (
            graph_residual_gate_max if graph_residual_gate_max > 0 else None
        )
        self.graph_message_enabled = graph_message_enabled
        self.graph_message_construction = graph_message_construction
        self.graph_softmax_beta = float(graph_softmax_beta)
        self.graph_similarity_temperature = float(graph_similarity_temperature)
        self.graph_correlation_scale = float(graph_correlation_scale)
        self.graph_stability_scale = float(graph_stability_scale)
        self.pair_interaction: nn.Module | None = None
        self.secondary_perturbation_embedding: nn.Embedding | None = None
        self.secondary_perturbation_projection: nn.Module | None = None
        self.secondary_perturbation_gate: nn.Linear | None = None
        self.secondary_flow_projection: nn.Linear | None = None
        if graph_perturbation_embeddings is not None and graph_neighbor_embeddings is not None:
            raise ValueError("Choose either static graph embeddings or graph neighborhoods")
        if graph_perturbation_embeddings is not None:
            if pretrained_perturbation_embeddings is None:
                raise ValueError("Graph fusion requires pretrained embeddings")
            if graph_perturbation_embeddings.shape != pretrained_perturbation_embeddings.shape:
                raise ValueError("Graph and pretrained embedding tables must align")
            self.graph_perturbation_embedding = nn.Embedding.from_pretrained(
                graph_perturbation_embeddings,
                freeze=True,
                padding_idx=perturbation_padding_idx,
            )
            self.graph_perturbation_projection = nn.Sequential(
                nn.LayerNorm(graph_perturbation_embeddings.shape[1]),
                nn.Linear(
                    graph_perturbation_embeddings.shape[1],
                    config.perturbation_dim,
                ),
                nn.SiLU(),
            )
            self.graph_gate = nn.Linear(
                2 * config.perturbation_dim, config.perturbation_dim
            )
            nn.init.zeros_(self.graph_gate.weight)
            nn.init.constant_(self.graph_gate.bias, graph_gate_bias)
        if graph_neighbor_embeddings is not None:
            if pretrained_perturbation_embeddings is None:
                raise ValueError("Graph message passing requires pretrained embeddings")
            if graph_neighbor_weights is None:
                raise ValueError("Graph message passing requires neighbor weights")
            expected_prefix = (
                pretrained_perturbation_embeddings.shape[0],
                graph_neighbor_embeddings.shape[1],
            )
            if graph_neighbor_embeddings.shape[0] != expected_prefix[0]:
                raise ValueError("Graph neighborhoods must align with perturbation tokens")
            if graph_neighbor_embeddings.shape[2] != pretrained_perturbation_embeddings.shape[1]:
                raise ValueError("Graph neighborhood and pretrained dimensions must match")
            if tuple(graph_neighbor_weights.shape) != expected_prefix:
                raise ValueError("Graph neighbor weights must align with neighborhoods")
            if graph_message_construction != "weighted":
                if graph_neighbor_correlations is None:
                    raise ValueError(
                        "Signed graph construction requires raw neighbor correlations"
                    )
                if tuple(graph_neighbor_correlations.shape) != expected_prefix:
                    raise ValueError(
                        "Graph neighbor correlations must align with neighborhoods"
                    )
            if graph_message_construction == "signed_softmax_reliability":
                if graph_reliability is None:
                    raise ValueError(
                        "Reliability-aware graph construction requires graph reliability"
                    )
                if tuple(graph_reliability.shape) != (expected_prefix[0],):
                    raise ValueError(
                        "Graph reliability must have one value per perturbation token"
                    )
            if graph_message_construction == "relation_attention":
                if graph_edge_stability is None:
                    raise ValueError(
                        "Relation attention requires per-edge stability"
                    )
                if tuple(graph_edge_stability.shape) != expected_prefix:
                    raise ValueError(
                        "Graph edge stability must align with neighborhoods"
                    )
            self.register_buffer("graph_neighbor_embeddings", graph_neighbor_embeddings)
            self.register_buffer("graph_neighbor_weights", graph_neighbor_weights)
            if graph_neighbor_correlations is not None:
                self.register_buffer(
                    "graph_neighbor_correlations", graph_neighbor_correlations
                )
            else:
                self.graph_neighbor_correlations = None
            if graph_edge_stability is not None:
                self.register_buffer(
                    "graph_edge_stability", graph_edge_stability
                )
            else:
                self.graph_edge_stability = None
            if graph_reliability is not None:
                self.register_buffer("graph_reliability", graph_reliability)
            else:
                self.graph_reliability = None
            self.graph_adapter = ResidualEmbeddingAdapter(
                pretrained_perturbation_embeddings.shape[1],
                graph_adapter_dim,
                graph_dropout,
                zero_init=graph_zero_init,
            )
            graph_message_contexts = (
                3
                if graph_message_construction == "relation_attention"
                else 2
            )
            self.graph_message = nn.Sequential(
                nn.LayerNorm(graph_message_contexts * config.perturbation_dim),
                nn.Linear(
                    graph_message_contexts * config.perturbation_dim,
                    config.perturbation_dim,
                ),
                nn.SiLU(),
                nn.Dropout(graph_dropout),
                nn.Linear(config.perturbation_dim, config.perturbation_dim),
            )
            if graph_zero_init:
                nn.init.zeros_(self.graph_message[-1].weight)
            else:
                nn.init.xavier_uniform_(self.graph_message[-1].weight, gain=0.05)
            nn.init.zeros_(self.graph_message[-1].bias)
            gate_dim = (
                1
                if self.graph_residual_gate_max is not None
                else config.perturbation_dim
            )
            self.graph_gate = nn.Linear(2 * config.perturbation_dim, gate_dim)
            nn.init.zeros_(self.graph_gate.weight)
            if self.graph_residual_gate_max is None:
                nn.init.constant_(self.graph_gate.bias, graph_gate_bias)
            else:
                if not 0 < graph_residual_gate_init < self.graph_residual_gate_max:
                    raise ValueError(
                        "Residual gate init must lie strictly between zero and its maximum"
                    )
                initial_fraction = (
                    graph_residual_gate_init / self.graph_residual_gate_max
                )
                initial_logit = math.log(initial_fraction / (1.0 - initial_fraction))
                nn.init.constant_(self.graph_gate.bias, initial_logit)
        condition_input_dim = (
            confounder_dim + config.time_dim + config.perturbation_dim
        )
        self.state_projection = nn.Linear(effect_dim, config.hidden_dim)
        self.condition_projection = nn.Sequential(
            nn.Linear(condition_input_dim, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
        )
        self.blocks = nn.ModuleList(
            [
                ConditionalResidualBlock(
                    config.hidden_dim, config.hidden_dim, config.dropout
                )
                for _ in range(config.depth)
            ]
        )
        self.output = nn.Sequential(
            nn.LayerNorm(config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, effect_dim),
        )
        if secondary_perturbation_embeddings is not None:
            rng_state = torch.random.get_rng_state()
            if secondary_perturbation_embeddings.shape[0] != n_perturbations:
                raise ValueError(
                    "Secondary perturbation embeddings must have one row per token"
                )
            self.secondary_perturbation_embedding = nn.Embedding.from_pretrained(
                secondary_perturbation_embeddings,
                freeze=True,
                padding_idx=perturbation_padding_idx,
            )
            if secondary_condition_mode == "dual_branch":
                self.secondary_perturbation_projection = nn.Sequential(
                    nn.LayerNorm(secondary_perturbation_embeddings.shape[1]),
                    nn.Linear(
                        secondary_perturbation_embeddings.shape[1],
                        config.perturbation_dim,
                    ),
                    nn.SiLU(),
                    nn.Dropout(secondary_fusion_dropout),
                )
                self.secondary_flow_projection = nn.Linear(
                    config.perturbation_dim, config.hidden_dim
                )
                nn.init.xavier_uniform_(
                    self.secondary_flow_projection.weight, gain=0.05
                )
                nn.init.zeros_(self.secondary_flow_projection.bias)
            else:
                self.secondary_perturbation_projection = nn.Sequential(
                    nn.LayerNorm(secondary_perturbation_embeddings.shape[1]),
                    nn.Linear(
                        secondary_perturbation_embeddings.shape[1],
                        config.perturbation_dim,
                    ),
                    nn.SiLU(),
                    nn.Dropout(secondary_fusion_dropout),
                    nn.Linear(config.perturbation_dim, config.perturbation_dim),
                )
                # Preserve the selected primary encoder exactly at initialization.
                nn.init.zeros_(self.secondary_perturbation_projection[-1].weight)
                nn.init.zeros_(self.secondary_perturbation_projection[-1].bias)
                self.secondary_perturbation_gate = nn.Linear(
                    2 * config.perturbation_dim, config.perturbation_dim
                )
                nn.init.zeros_(self.secondary_perturbation_gate.weight)
                nn.init.constant_(
                    self.secondary_perturbation_gate.bias, secondary_gate_bias
                )
            torch.random.set_rng_state(rng_state)
        if pair_interaction:
            rng_state = torch.random.get_rng_state()
            # Construct this after shared layers to preserve initialization order
            # does not consume RNG before shared parameters are initialized.
            # The zero output makes both variants exactly equal at step zero.
            self.pair_interaction = nn.Sequential(
                nn.LayerNorm(3 * config.perturbation_dim),
                nn.Linear(3 * config.perturbation_dim, config.perturbation_dim),
                nn.SiLU(),
                nn.Dropout(pair_interaction_dropout),
                nn.Linear(config.perturbation_dim, config.perturbation_dim),
            )
            nn.init.zeros_(self.pair_interaction[-1].weight)
            nn.init.zeros_(self.pair_interaction[-1].bias)
            torch.random.set_rng_state(rng_state)

    def forward(
        self,
        effect_t: torch.Tensor,
        time: torch.Tensor,
        confounders: torch.Tensor,
        perturbations: torch.Tensor,
    ) -> torch.Tensor:
        perturbation_condition = self.encode_perturbations(perturbations)
        condition = self.condition_projection(
            torch.cat(
                [
                    confounders,
                    self.time_embedding(time),
                    perturbation_condition,
                ],
                dim=-1,
            )
        )
        if self.secondary_condition_mode == "dual_branch":
            if self.secondary_flow_projection is None:
                raise RuntimeError("Dual-branch ESM2 projection is not initialized")
            secondary_condition = self.encode_secondary_perturbations(perturbations)
            condition = condition + self.secondary_flow_projection(
                secondary_condition
            )
        hidden = self.state_projection(effect_t) + condition
        for block in self.blocks:
            hidden = block(hidden, condition)
        return self.output(hidden)

    def _encode_perturbation_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """Encode token ids without reducing a multi-perturbation condition.

        Keeping this operation token-wise lets ``encode_perturbations`` avoid
        recomputing the same graph neighborhood hundreds of times in one
        population batch.
        """
        raw_perturbation = self.perturbation_embedding(tokens)
        if self.perturbation_adapter is not None:
            raw_perturbation = self.perturbation_adapter(raw_perturbation)
        if self.graph_adapter is not None:
            raw_perturbation = self.graph_adapter(raw_perturbation)
        perturbation_condition = self.perturbation_projection(raw_perturbation)
        if (
            self.graph_perturbation_embedding is not None
            and self.graph_perturbation_projection is not None
            and self.graph_gate is not None

        ):
            graph_condition = self.graph_perturbation_projection(
                self.graph_perturbation_embedding(tokens)
            )
            gate = torch.sigmoid(
                self.graph_gate(
                    torch.cat([perturbation_condition, graph_condition], dim=-1)
                )
            )
            perturbation_condition = (
                gate * perturbation_condition + (1.0 - gate) * graph_condition
            )
        elif (
            self.graph_adapter is not None
            and self.graph_message is not None
            and self.graph_message_enabled

        ):
            neighbor_condition, has_neighbors = self._aggregate_graph_neighbors(
                tokens, perturbation_condition
            )
            message = self.graph_message(
                torch.cat([perturbation_condition, neighbor_condition], dim=-1)
            )
            if self.graph_residual_gate_max is None:
                graph_condition = perturbation_condition + message
                gate = torch.sigmoid(
                    self.graph_gate(
                        torch.cat([perturbation_condition, graph_condition], dim=-1)
                    )
                )
                fused = gate * perturbation_condition + (1.0 - gate) * graph_condition
            else:
                residual_scale = self.graph_residual_gate_max * torch.sigmoid(
                    self.graph_gate(
                        torch.cat([perturbation_condition, message], dim=-1)
                    )
                )
                fused = perturbation_condition + residual_scale * message
            perturbation_condition = torch.where(
                has_neighbors, fused, perturbation_condition
            )
        if (
            self.secondary_perturbation_embedding is not None
            and self.secondary_perturbation_projection is not None
            and self.secondary_perturbation_gate is not None
            and self.secondary_condition_mode == "gated_fusion"
        ):
            secondary_condition = self.secondary_perturbation_projection(
                self.secondary_perturbation_embedding(tokens)
            )
            secondary_gate = torch.sigmoid(
                self.secondary_perturbation_gate(
                    torch.cat(
                        [perturbation_condition, secondary_condition], dim=-1
                    )
                )
            )
            perturbation_condition = (
                perturbation_condition + secondary_gate * secondary_condition
            )
        return perturbation_condition

    def _aggregate_graph_neighbors(
        self,
        tokens: torch.Tensor,
        target_condition: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode neighbors first, then apply signed graph aggregation.

        The default mode uses signed cached neighbor weights. Other modes
        apply the Pearson sign after neighbor encoding.
        """
        if self.graph_adapter is None:
            raise RuntimeError("Graph neighbor aggregation requires the graph adapter")
        neighbors = self.graph_neighbor_embeddings[tokens]
        neighbor_condition = self.perturbation_projection(
            self.graph_adapter(neighbors)
        )
        if self.graph_message_construction == "weighted":
            weights = self.graph_neighbor_weights[tokens]
            weight_total = weights.sum(dim=-1, keepdim=True)
            aggregated = (
                neighbor_condition * weights.unsqueeze(-1)
            ).sum(dim=-2) / weight_total.clamp_min(1e-8)
            return aggregated, weight_total > 0

        if self.graph_neighbor_correlations is None:
            raise RuntimeError("Signed graph aggregation is missing correlations")
        correlations = self.graph_neighbor_correlations[tokens]
        valid = correlations.ne(0)
        if self.graph_message_construction == "relation_attention":
            if target_condition is None:
                raise RuntimeError(
                    "Relation attention requires the target token condition"
                )
            if self.graph_edge_stability is None:
                raise RuntimeError(
                    "Relation attention is missing per-edge stability"
                )
            similarity = torch.nn.functional.cosine_similarity(
                target_condition.unsqueeze(-2), neighbor_condition, dim=-1
            )
            logits = (
                similarity / self.graph_similarity_temperature
                + self.graph_correlation_scale * correlations.abs()
                + self.graph_stability_scale * self.graph_edge_stability[tokens]
            )

            def masked_attention(mask: torch.Tensor) -> torch.Tensor:
                masked_logits = logits.masked_fill(~mask, -1e4)
                attention = torch.softmax(masked_logits, dim=-1)
                attention = torch.where(
                    mask, attention, torch.zeros_like(attention)
                )
                return attention / attention.sum(
                    dim=-1, keepdim=True
                ).clamp_min(1e-8)

            positive_mask = correlations.gt(0)
            negative_mask = correlations.lt(0)
            positive_attention = masked_attention(positive_mask)
            negative_attention = masked_attention(negative_mask)
            positive_context = (
                neighbor_condition * positive_attention.unsqueeze(-1)
            ).sum(dim=-2)
            negative_context = (
                neighbor_condition * negative_attention.unsqueeze(-1)
            ).sum(dim=-2)
            relation_context = torch.cat(
                [positive_context, negative_context], dim=-1
            )
            return relation_context, valid.any(dim=-1, keepdim=True)
        signs = correlations.sign().unsqueeze(-1)
        if self.graph_message_construction == "signed_linear":
            magnitudes = correlations.abs()
            weight_total = magnitudes.sum(dim=-1, keepdim=True)
            weights = magnitudes / weight_total.clamp_min(1e-8)
        else:
            logits = self.graph_softmax_beta * correlations.abs()
            logits = logits.masked_fill(~valid, torch.finfo(logits.dtype).min)
            weights = torch.softmax(logits, dim=-1)
            weights = torch.where(valid, weights, torch.zeros_like(weights))
            weight_total = valid.sum(dim=-1, keepdim=True)
        aggregated = (
            neighbor_condition * signs * weights.unsqueeze(-1)
        ).sum(dim=-2)
        if self.graph_message_construction == "signed_softmax_reliability":
            if self.graph_reliability is None:
                raise RuntimeError("Reliability-aware graph aggregation is missing q_g")
            aggregated = aggregated * self.graph_reliability[tokens].unsqueeze(-1)
        return aggregated, weight_total > 0

    def encode_secondary_perturbations(
        self, perturbations: torch.Tensor
    ) -> torch.Tensor:
        """Encode and pool the independent ESM2 condition branch."""
        if (
            self.secondary_perturbation_embedding is None
            or self.secondary_perturbation_projection is None
        ):
            raise RuntimeError("Secondary perturbation embeddings are not initialized")
        secondary_condition = self.secondary_perturbation_projection(
            self.secondary_perturbation_embedding(perturbations)
        )
        if self.perturbation_padding_idx is not None:
            mask = perturbations.ne(self.perturbation_padding_idx).unsqueeze(-1)
            secondary_condition = secondary_condition * mask.to(
                secondary_condition.dtype
            )
        if secondary_condition.ndim == 3:
            secondary_condition = secondary_condition.sum(dim=1)
        return secondary_condition

    def encode_perturbations(self, perturbations: torch.Tensor) -> torch.Tensor:
        use_unique_graph_tokens = (
            self.graph_adapter is not None
            and self.graph_message is not None
            and self.graph_message_enabled

            and perturbations.numel() > 0
        )
        if use_unique_graph_tokens:
            flat_tokens = perturbations.reshape(-1)
            unique_tokens, inverse = torch.unique(
                flat_tokens, sorted=False, return_inverse=True
            )
            unique_condition = self._encode_perturbation_tokens(unique_tokens)
            perturbation_condition = unique_condition[inverse].reshape(
                *perturbations.shape, unique_condition.shape[-1]
            )
        else:
            perturbation_condition = self._encode_perturbation_tokens(perturbations)
        if perturbation_condition.ndim == 3:
            pooled_condition = perturbation_condition.sum(dim=1)
            if self.pair_interaction is not None:
                if perturbation_condition.shape[1] != 2:
                    raise ValueError(
                        "Pair interaction currently requires exactly two token slots"
                    )
                first = perturbation_condition[:, 0]
                second = perturbation_condition[:, 1]
                pair_features = torch.cat(
                    [first + second, (first - second).abs(), first * second],
                    dim=-1,
                )
                interaction = self.pair_interaction(pair_features)
                if self.perturbation_padding_idx is not None:
                    pair_mask = perturbations.ne(
                        self.perturbation_padding_idx
                    ).all(dim=1, keepdim=True)
                    interaction = interaction * pair_mask.to(interaction.dtype)
                pooled_condition = pooled_condition + interaction
            perturbation_condition = pooled_condition
        return perturbation_condition

    def _encode_graph_effect_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """Return the learned graph message before residual fusion."""
        if (
            self.graph_adapter is None
            or self.graph_message is None
            or not self.graph_message_enabled
        ):
            raise RuntimeError(
                "Graph effect features require an enabled graph-message branch"
            )
        raw_perturbation = self.perturbation_embedding(tokens)
        if self.perturbation_adapter is not None:
            raw_perturbation = self.perturbation_adapter(raw_perturbation)
        raw_perturbation = self.graph_adapter(raw_perturbation)
        perturbation_condition = self.perturbation_projection(raw_perturbation)
        neighbor_condition, has_neighbors = self._aggregate_graph_neighbors(
            tokens, perturbation_condition
        )
        message = self.graph_message(
            torch.cat([perturbation_condition, neighbor_condition], dim=-1)
        )
        return torch.where(has_neighbors, message, torch.zeros_like(message))

    def encode_graph_effect_features(
        self, perturbations: torch.Tensor
    ) -> torch.Tensor:
        """Encode and pool graph-only effect features for an auxiliary head."""
        flat_tokens = perturbations.reshape(-1)
        unique_tokens, inverse = torch.unique(
            flat_tokens, sorted=False, return_inverse=True
        )
        unique_features = self._encode_graph_effect_tokens(unique_tokens)
        features = unique_features[inverse].reshape(
            *perturbations.shape, unique_features.shape[-1]
        )
        if features.ndim == 3:
            features = features.sum(dim=1)
        return features

    @torch.no_grad()
    def graph_gate_values(self) -> torch.Tensor | None:
        if self.graph_gate is None:
            return None
        stop = self.perturbation_embedding.num_embeddings
        if self.perturbation_padding_idx is not None:
            stop -= 1
        tokens = torch.arange(stop, device=self.perturbation_embedding.weight.device)
        raw_pretrained = self.perturbation_embedding(tokens)
        if self.perturbation_adapter is not None:
            raw_pretrained = self.perturbation_adapter(raw_pretrained)
        if self.graph_adapter is not None:
            raw_pretrained = self.graph_adapter(raw_pretrained)
        pretrained = self.perturbation_projection(raw_pretrained)
        if self.graph_adapter is not None and self.graph_message is not None:
            if self.graph_residual_gate_max is not None:
                return None
            neighbor_condition, _ = self._aggregate_graph_neighbors(
                tokens, pretrained
            )
            graph = pretrained + self.graph_message(
                torch.cat([pretrained, neighbor_condition], dim=-1)
            )
            return torch.sigmoid(self.graph_gate(torch.cat([pretrained, graph], dim=-1)))
        if self.graph_perturbation_embedding is None or self.graph_perturbation_projection is None:
            return None
        graph = self.graph_perturbation_projection(
            self.graph_perturbation_embedding(tokens)
        )
        return torch.sigmoid(self.graph_gate(torch.cat([pretrained, graph], dim=-1)))

    @torch.no_grad()
    def graph_residual_scale_values(self) -> torch.Tensor | None:
        if (
            self.graph_residual_gate_max is None
            or self.graph_gate is None
            or self.graph_adapter is None
            or self.graph_message is None
            or not self.graph_message_enabled
        ):
            return None
        stop = self.perturbation_embedding.num_embeddings
        if self.perturbation_padding_idx is not None:
            stop -= 1
        tokens = torch.arange(stop, device=self.perturbation_embedding.weight.device)
        raw_pretrained = self.perturbation_embedding(tokens)
        if self.perturbation_adapter is not None:
            raw_pretrained = self.perturbation_adapter(raw_pretrained)
        pretrained = self.perturbation_projection(
            self.graph_adapter(raw_pretrained)
        )
        neighbor_condition, has_neighbors = self._aggregate_graph_neighbors(
            tokens, pretrained
        )
        message = self.graph_message(
            torch.cat([pretrained, neighbor_condition], dim=-1)
        )
        scales = self.graph_residual_gate_max * torch.sigmoid(
            self.graph_gate(torch.cat([pretrained, message], dim=-1))
        )
        return torch.where(has_neighbors, scales, torch.zeros_like(scales))

