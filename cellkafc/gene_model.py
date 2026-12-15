"""Gene-intervention CellKAFC model with protocol-specific prior availability."""

from __future__ import annotations

import torch

from cellkafc.pair import UniversalThreeExpertPairFeatureVelocityField


class CellKAFCGeneVelocityField(UniversalThreeExpertPairFeatureVelocityField):
    def __init__(self, *args, active_prior_mask=(True, True, True), **kwargs):
        if len(active_prior_mask) != 3 or sum(bool(value) for value in active_prior_mask) < 2:
            raise ValueError("At least two of scGPT, graph, and ESM2 must be enabled")
        self.active_prior_mask = tuple(bool(value) for value in active_prior_mask)
        super().__init__(*args, **kwargs)

    def _encode_three_expert_tokens(self, tokens):
        if all(self.active_prior_mask):
            return super()._encode_three_expert_tokens(tokens)
        blocked = self.active_prior_mask.index(False)
        raw = self.perturbation_embedding(tokens)
        if blocked == 0:
            raw = torch.zeros_like(raw)
        if self.perturbation_adapter is not None:
            raw = self.perturbation_adapter(raw)
        scgpt = self.perturbation_projection(raw)
        graph_input = self.coexpr_graph_embeddings[tokens]
        if blocked == 1:
            graph_input = torch.zeros_like(graph_input)
        graph = self.coexpr_graph_projection(graph_input)
        has_graph = self.coexpr_graph_mask[tokens].unsqueeze(-1)
        if blocked == 1:
            has_graph = torch.zeros_like(has_graph)
        relation = self.esm2_relation_embeddings[tokens]
        relation_mask = self.esm2_relation_mask[tokens]
        if blocked == 2:
            relation = torch.zeros_like(relation)
            relation_mask = torch.zeros_like(relation_mask)
        relation_value = self.esm2_relation_projection(relation)
        relation_value = relation_value * relation_mask.unsqueeze(-1).to(relation_value.dtype)
        esm2 = self.esm2_graph_projection(relation_value.flatten(start_dim=-2))
        has_esm2 = relation_mask.any(dim=-1, keepdim=True)
        reference = torch.where(has_graph, graph, esm2) if blocked == 0 else scgpt
        graph = self._match_rms(reference, graph, has_graph)
        esm2 = self._match_rms(reference, esm2, has_esm2)
        if blocked == 0:
            scgpt = torch.zeros_like(scgpt)
        if blocked == 1:
            graph = torch.zeros_like(graph)
        if blocked == 2:
            esm2 = torch.zeros_like(esm2)
        logits = self.three_expert_router(torch.cat([
            scgpt, graph, esm2, has_graph.to(scgpt.dtype),
            relation_mask.float().mean(dim=-1, keepdim=True),
        ], dim=-1))
        has_scgpt = torch.ones_like(has_graph) if blocked != 0 else torch.zeros_like(has_graph)
        availability = torch.cat([has_scgpt, has_graph, has_esm2], dim=-1)
        logits = logits.masked_fill(~availability, -1e4)
        weights = torch.softmax(logits, dim=-1) * availability.to(logits.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        if self.training and self.three_expert_dropout > 0:
            draw = torch.rand_like(weights[..., :1])
            p = self.three_expert_dropout
            for index in range(3):
                choose = ((draw >= index * p) & (draw < (index + 1) * p)
                          & availability[..., index:index + 1])
                one = weights.new_zeros(3)
                one[index] = 1
                weights = torch.where(choose, one, weights)
        return scgpt, graph, esm2, weights
