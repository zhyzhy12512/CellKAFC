from __future__ import annotations
import math
import torch
from torch import nn
from cellkafc.model import PopulationConditionalVelocityField

class ChemMorganVelocityField(PopulationConditionalVelocityField):
    """Internal base for the frozen ChemBERTa and Morgan adapters."""

    def __init__(
        self,
        *args: object,
        chemberta_embeddings: torch.Tensor,
        morgan_embeddings: torch.Tensor,
        projection_dropout: float,
        expert_dropout: float,
        router_mode: str,
        target_weights: tuple[float, float],
        **kwargs: object,
    ) -> None:
        if router_mode not in {"learned", "fixed"}:
            raise ValueError(router_mode)
        if not 0 <= expert_dropout < 0.5:
            raise ValueError("expert_dropout must be in [0, 0.5)")
        kwargs["pretrained_perturbation_embeddings"] = chemberta_embeddings
        kwargs["freeze_perturbation_embeddings"] = True
        PopulationConditionalVelocityField.__init__(self, *args, **kwargs)
        if not isinstance(self.perturbation_projection, nn.Sequential):
            raise TypeError("ChemBERTa projection must be trainable")
        self.perturbation_projection = nn.Sequential(
            *list(self.perturbation_projection.children()),
            nn.Dropout(float(projection_dropout)),
        )
        morgan = morgan_embeddings.detach().cpu().float().clone()
        if morgan.ndim != 2 or morgan.shape[0] != self.perturbation_embedding.num_embeddings:
            raise ValueError("Morgan table must align with ChemBERTa tokens")
        self.register_buffer("morgan_embeddings", morgan)
        self.register_buffer("morgan_mask", morgan.square().sum(-1).gt(0))
        condition_dim = int(self.perturbation_projection[1].out_features)
        self.morgan_projection = nn.Sequential(
            nn.LayerNorm(morgan.shape[-1]),
            nn.Linear(morgan.shape[-1], condition_dim),
            nn.SiLU(),
            nn.Dropout(float(projection_dropout)),
        )
        total = float(sum(target_weights))
        target = torch.tensor(
            [float(value) / total for value in target_weights], dtype=torch.float32
        )
        self.register_buffer("router_target", target)
        self.expert_router = nn.Linear(2 * condition_dim + 2, 2)
        nn.init.zeros_(self.expert_router.weight)
        with torch.no_grad():
            self.expert_router.bias.copy_(target.log())
        self.router_mode = router_mode
        self.drug_expert_dropout = float(expert_dropout)
        if router_mode == "fixed":
            for parameter in self.expert_router.parameters():
                parameter.requires_grad_(False)

    def router_prior_loss(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.router_mode == "fixed":
            return tokens.new_zeros((), dtype=torch.float32)
        _, weights, availability = self._expert_stack(tokens, apply_dropout=False)
        target = self.router_target.to(weights.dtype).expand_as(weights)
        target = target * availability.to(target.dtype)
        target = target / target.sum(-1, keepdim=True).clamp_min(1e-8)
        return (
            weights.clamp_min(1e-8)
            * (weights.clamp_min(1e-8).log() - target.clamp_min(1e-8).log())
        ).sum(-1).mean()

    def _encode_perturbation_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        experts, weights, _ = self._expert_stack(tokens)
        encoded = (weights.unsqueeze(-1) * experts).sum(-2)
        if self.perturbation_padding_idx is not None:
            encoded = encoded * tokens.ne(self.perturbation_padding_idx).unsqueeze(-1).to(encoded.dtype)
        return encoded

    def encode_pair_interaction_features(self, perturbations: torch.Tensor) -> torch.Tensor:
        if perturbations.ndim != 2 or perturbations.shape[1] != 2:
            raise ValueError("Pair features require two token slots")
        flat = perturbations.reshape(-1)
        unique, inverse = torch.unique(flat, sorted=False, return_inverse=True)
        encoded = self._encode_perturbation_tokens(unique)[inverse].reshape(
            *perturbations.shape, -1
        )
        first, second = encoded[:, 0], encoded[:, 1]
        features = torch.cat((first + second, (first - second).abs(), first * second), dim=-1)
        if self.perturbation_padding_idx is not None:
            pair_mask = perturbations.ne(self.perturbation_padding_idx).all(1, keepdim=True)
            features = features * pair_mask.to(features.dtype)
        return features

    def encode_graph_effect_features(self, perturbations: torch.Tensor) -> torch.Tensor:
        return self.encode_pair_interaction_features(perturbations)

    def graph_gate_values(self) -> None:
        return None

    def graph_residual_scale_values(self) -> None:
        return None

class ChemMorganTargetVelocityField(ChemMorganVelocityField):
    """Internal base adding frozen drug-target features."""

    def __init__(
        self,
        *args: object,
        target_scgpt_embeddings: torch.Tensor,
        target_weights: tuple[float, float, float],
        **kwargs: object,
    ) -> None:
        if len(target_weights) != 3 or min(target_weights) <= 0:
            raise ValueError("Three positive target weights are required")
        base_weights = (float(target_weights[0]), float(target_weights[1]))
        super().__init__(*args, target_weights=base_weights, **kwargs)
        target = target_scgpt_embeddings.detach().cpu().float().clone()
        if target.ndim != 2 or target.shape[0] != self.perturbation_embedding.num_embeddings:
            raise ValueError("scGPT target table must align with the drug vocabulary")
        self.register_buffer("target_scgpt_embeddings", target)
        self.register_buffer("target_scgpt_mask", target.square().sum(-1).gt(0))
        condition_dim = int(self.morgan_projection[1].out_features)
        projection_dropout = float(self.perturbation_projection[-1].p)
        self.target_scgpt_projection = nn.Sequential(
            nn.LayerNorm(target.shape[-1]),
            nn.Linear(target.shape[-1], condition_dim),
            nn.SiLU(),
            nn.Dropout(projection_dropout),
        )
        normalized = torch.tensor(target_weights, dtype=torch.float32)
        normalized /= normalized.sum()
        self.router_target = normalized
        self.expert_router = nn.Linear(3 * condition_dim + 3, 3)
        nn.init.zeros_(self.expert_router.weight)
        with torch.no_grad():
            self.expert_router.bias.copy_(normalized.log())
        if self.router_mode == "fixed":
            for parameter in self.expert_router.parameters():
                parameter.requires_grad_(False)

class ChemMorganNestedBirdVelocityField(ChemMorganTargetVelocityField):
    """CellKAFC drug prior encoder with a bounded target/response gate."""

    def __init__(
        self,
        *args: object,
        bird_embeddings: torch.Tensor,
        bird_gate_initial: float,
        bird_gate_maximum: float,
        **kwargs: object,
    ) -> None:
        super().__init__(*args, **kwargs)
        if not 0.0 < bird_gate_initial < bird_gate_maximum <= 1.0:
            raise ValueError("Require 0 < initial BiRD gate < maximum <= 1")
        bird = bird_embeddings.detach().cpu().float().clone()
        if bird.ndim != 2 or bird.shape[0] != self.perturbation_embedding.num_embeddings:
            raise ValueError("BiRD table must align with the drug vocabulary")
        self.register_buffer("bird_embeddings", bird)
        self.register_buffer("bird_mask", bird.square().sum(-1).gt(0))
        condition_dim = int(self.morgan_projection[1].out_features)
        projection_dropout = float(self.perturbation_projection[-1].p)
        self.bird_projection = nn.Sequential(
            nn.LayerNorm(bird.shape[-1]),
            nn.Linear(bird.shape[-1], condition_dim),
            nn.SiLU(),
            nn.Dropout(projection_dropout),
        )
        # The gate sees only projected frozen content and availability, never a drug-ID table.
        self.biological_gate = nn.Linear(2 * condition_dim + 1, 1)
        nn.init.zeros_(self.biological_gate.weight)
        gate_ratio = bird_gate_initial / bird_gate_maximum
        gate_bias = math.log(gate_ratio / (1.0 - gate_ratio))
        nn.init.constant_(self.biological_gate.bias, gate_bias)
        self.bird_gate_initial = float(bird_gate_initial)
        self.bird_gate_maximum = float(bird_gate_maximum)

    def _token_available(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.perturbation_padding_idx is None:
            return torch.ones_like(tokens, dtype=torch.bool)
        return tokens.ne(self.perturbation_padding_idx)

    def _biological_expert(
        self, tokens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        token_available = self._token_available(tokens)
        v1_available = token_available & self.target_scgpt_mask[tokens]
        bird_available = token_available & self.bird_mask[tokens]
        v1 = self.target_scgpt_projection(self.target_scgpt_embeddings[tokens])
        bird = self.bird_projection(self.bird_embeddings[tokens])

        # Put BiRD on V1's projected scale before mixing; the scale itself is not trained.
        v1_rms = v1.square().mean(-1, keepdim=True).sqrt()
        bird_rms = bird.square().mean(-1, keepdim=True).sqrt()
        bird = bird * (v1_rms / bird_rms.clamp_min(1e-6)).detach()
        bird = bird * bird_available.unsqueeze(-1).to(bird.dtype)
        gate_input = torch.cat(
            (v1, bird, bird_available.unsqueeze(-1).to(v1.dtype)), dim=-1
        )
        gate = self.bird_gate_maximum * torch.sigmoid(self.biological_gate(gate_input))
        gate = gate.squeeze(-1) * (v1_available & bird_available).to(v1.dtype)
        biological = (1.0 - gate.unsqueeze(-1)) * v1 + gate.unsqueeze(-1) * bird
        biological = biological * v1_available.unsqueeze(-1).to(biological.dtype)
        return biological, gate, v1_available, bird_available

    def _expert_stack(
        self, tokens: torch.Tensor, apply_dropout: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        chemberta = self.perturbation_projection(self.perturbation_embedding(tokens))
        morgan = self.morgan_projection(self.morgan_embeddings[tokens])
        biological, _, biological_available, _ = self._biological_expert(tokens)
        raw = torch.stack((chemberta, morgan, biological), dim=-2)
        token_available = self._token_available(tokens)
        availability = torch.stack(
            (
                token_available,
                token_available & self.morgan_mask[tokens],
                biological_available,
            ),
            dim=-1,
        )
        reference_rms = raw[..., 0, :].square().mean(-1, keepdim=True).sqrt()
        candidate_rms = raw.square().mean(-1, keepdim=True).sqrt()
        scale = (reference_rms.unsqueeze(-2) / candidate_rms.clamp_min(1e-6)).detach()
        experts = raw * scale * availability.unsqueeze(-1).to(raw.dtype)
        if self.router_mode == "fixed":
            weights = self.router_target.to(experts.dtype).expand(*tokens.shape, 3)
        else:
            router_input = torch.cat(
                (experts.flatten(start_dim=-2), availability.to(experts.dtype)), dim=-1
            )
            weights = torch.softmax(
                self.expert_router(router_input).masked_fill(~availability, -1e4), dim=-1
            )
        weights = weights * availability.to(weights.dtype)
        weights /= weights.sum(-1, keepdim=True).clamp_min(1e-8)
        if apply_dropout and self.training and self.drug_expert_dropout > 0:
            raise AssertionError("This model requires zero expert dropout")
        return experts, weights, availability

    @torch.no_grad()
    def drug_expert_summary(self, vocabulary: tuple[str, ...]) -> dict[str, object]:
        was_training = self.training
        self.eval()
        tokens = torch.arange(len(vocabulary), device=self.perturbation_embedding.weight.device)
        _, weights, availability = self._expert_stack(tokens, apply_dropout=False)
        _, gate, _, bird_available = self._biological_expert(tokens)
        mean = weights.mean(0).cpu().tolist()
        available_gate = gate[bird_available]
        result = {
            "mode": "chemberta_morgan_nested_v1_bird_biological_subject",
            "expert_names": ["chemberta", "morgan", "target_scgpt"],
            "biological_subexperts": ["target_scgpt_v1", "bird_lincs"],
            "router_mode": self.router_mode,
            "target_weights": self.router_target.cpu().tolist(),
            "mean_weights_all": {
                "chemberta": float(mean[0]),
                "morgan": float(mean[1]),
                "target_scgpt": float(mean[2]),
            },
            "target_coverage": int(availability[:, 2].sum().item()),
            "bird_coverage": int(bird_available.sum().item()),
            "bird_gate_initial": self.bird_gate_initial,
            "bird_gate_maximum": self.bird_gate_maximum,
            "bird_gate_mean_all": float(gate.mean().item()),
            "bird_gate_mean_available": float(available_gate.mean().item()),
            "bird_gate_min_available": float(available_gate.min().item()),
            "bird_gate_max_available": float(available_gate.max().item()),
            "target_embedding_frozen_buffer": True,
            "bird_embedding_frozen_buffer": True,
            "chemberta_frozen": not self.perturbation_embedding.weight.requires_grad,
            "contains_trainable_drug_id": False,
        }
        self.train(was_training)
        return result

