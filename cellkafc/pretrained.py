from __future__ import annotations
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

def _load_scgpt_resources(
    model_path: str | Path, vocab_path: str | Path
) -> tuple[dict[str, int], torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    vocabulary = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    state = torch.load(model_path, map_location="cpu", weights_only=False)
    if "model_state_dict" in state:
        state = state["model_state_dict"]
    return (
        vocabulary,
        state["encoder.embedding.weight"].float(),
        state.get("encoder.enc_norm.weight"),
        state.get("encoder.enc_norm.bias"),
    )


def _embedding_rows(
    genes: list[str] | tuple[str, ...],
    vocabulary: dict[str, int],
    embedding: torch.Tensor,
    norm_weight: torch.Tensor | None,
    norm_bias: torch.Tensor | None,
) -> tuple[torch.Tensor, list[str]]:
    rows = []
    missing = []
    for gene in genes:
        token = vocabulary.get(gene)
        if token is None:
            missing.append(gene)
            rows.append(torch.zeros(embedding.shape[1]))
        else:
            rows.append(embedding[int(token)])
    weights = torch.stack(rows)
    if norm_weight is not None and norm_bias is not None:
        weights = F.layer_norm(
            weights,
            (weights.shape[1],),
            norm_weight.float(),
            norm_bias.float(),
        )
    return weights, missing


def load_scgpt_gene_embeddings(
    model_path: str | Path,
    vocab_path: str | Path,
    perturbation_vocabulary: tuple[str, ...],
) -> tuple[torch.Tensor, dict[str, object]]:
    """Extract normalized gene-token embeddings and append a zero padding row."""
    vocabulary, embedding, norm_weight, norm_bias = _load_scgpt_resources(
        model_path, vocab_path
    )
    weights, missing = _embedding_rows(
        perturbation_vocabulary,
        vocabulary,
        embedding,
        norm_weight,
        norm_bias,
    )
    weights = torch.cat([weights, torch.zeros(1, weights.shape[1])], dim=0)
    return weights, {
        "embedding_dim": int(weights.shape[1]),
        "matched_genes": len(perturbation_vocabulary) - len(missing),
        "missing_genes": missing,
    }


def load_esm2_gene_embeddings(
    cache_path: str | Path,
    perturbation_vocabulary: tuple[str, ...],
) -> tuple[torch.Tensor, dict[str, object]]:
    """Load cached ESM2 protein embeddings in perturbation-token order."""
    cache = Path(cache_path)
    metadata_path = cache.with_suffix(".json")
    if not cache.exists():
        raise FileNotFoundError(f"Missing ESM2 embedding cache: {cache}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing ESM2 cache metadata: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    symbol_to_ensembl = {
        str(symbol): str(identifier)
        for symbol, identifier in metadata.get("symbol_to_ensembl", {}).items()
    }
    missing_mapping = sorted(set(perturbation_vocabulary) - set(symbol_to_ensembl))
    if missing_mapping:
        raise ValueError(
            "ESM2 metadata is missing perturbation symbols: "
            f"{missing_mapping}"
        )
    with np.load(cache) as payload:
        missing_embeddings = [
            gene
            for gene in perturbation_vocabulary
            if symbol_to_ensembl[gene] not in payload.files
        ]
        if missing_embeddings:
            raise ValueError(
                "ESM2 cache is missing perturbation embeddings: "
                f"{missing_embeddings}"
            )
        rows = np.stack(
            [
                np.asarray(payload[symbol_to_ensembl[gene]], dtype=np.float32)
                for gene in perturbation_vocabulary
            ]
        )
    weights = torch.from_numpy(rows)
    weights = torch.cat([weights, torch.zeros(1, weights.shape[1])], dim=0)
    return weights, {
        "cache_path": str(cache),
        "embedding_model": metadata.get("embedding_model"),
        "embedding_dim": int(weights.shape[1]),
        "matched_genes": len(perturbation_vocabulary),
        "missing_genes": [],
    }


def load_scgpt_coexpression_neighborhoods(
    model_path: str | Path,
    vocab_path: str | Path,
    perturbation_vocabulary: tuple[str, ...],
    gene_names: np.ndarray,
    control_expression: np.ndarray,
    train_treated_expression: np.ndarray,
    top_k: int = 30,
    block_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, object]]:
    """Build signed Pearson neighborhoods using strict-training cells only.

    Correlations are computed between every perturbation gene and all loaded
    genes using controls plus training perturbations. Test-treated cells are
    deliberately absent from this API. The sign is folded into each neighbor
    embedding, while non-negative absolute correlations are used as normalized
    aggregation weights so the existing graph encoder remains numerically safe.
    """
    if top_k <= 0:
        raise ValueError("Coexpression top_k must be positive")
    if block_size <= 0:
        raise ValueError("Coexpression block_size must be positive")
    gene_names = np.asarray(gene_names, dtype=str)
    control_expression = np.asarray(control_expression, dtype=np.float32)
    train_treated_expression = np.asarray(
        train_treated_expression, dtype=np.float32
    )
    for name, expression in (
        ("control", control_expression),
        ("train_treated", train_treated_expression),
    ):
        if expression.ndim != 2:
            raise ValueError(f"{name} expression must be two-dimensional")
        if expression.shape[1] != len(gene_names):
            raise ValueError(f"{name} expression does not align with gene names")
    n_cells = len(control_expression) + len(train_treated_expression)
    if n_cells < 2:
        raise ValueError("At least two strict-training cells are required")
    if len(set(gene_names.tolist())) != len(gene_names):
        raise ValueError("Gene names must be unique for coexpression neighborhoods")

    vocabulary, embedding, norm_weight, norm_bias = _load_scgpt_resources(
        model_path, vocab_path
    )
    scgpt_weights, missing = _embedding_rows(
        perturbation_vocabulary,
        vocabulary,
        embedding,
        norm_weight,
        norm_bias,
    )
    gene_to_index = {gene: index for index, gene in enumerate(gene_names)}
    missing_expression_genes = [
        gene for gene in perturbation_vocabulary if gene not in gene_to_index
    ]
    target_indices = np.asarray(
        [gene_to_index.get(gene, -1) for gene in perturbation_vocabulary],
        dtype=np.int64,
    )

    # Only neighbors with a usable scGPT row can contribute to the graph.
    candidate_mask = np.asarray(
        [gene in vocabulary for gene in gene_names], dtype=bool
    )
    sums = (
        control_expression.sum(axis=0, dtype=np.float64)
        + train_treated_expression.sum(axis=0, dtype=np.float64)
    )
    means = (sums / n_cells).astype(np.float32)

    valid_target_positions = np.flatnonzero(target_indices >= 0)
    target_norms = np.zeros(len(perturbation_vocabulary), dtype=np.float64)
    correlations = np.zeros(
        (len(perturbation_vocabulary), len(gene_names)), dtype=np.float32
    )
    if len(valid_target_positions):
        valid_target_indices = target_indices[valid_target_positions]
        control_targets = (
            control_expression[:, valid_target_indices]
            - means[valid_target_indices]
        )
        treated_targets = (
            train_treated_expression[:, valid_target_indices]
            - means[valid_target_indices]
        )
        target_norms[valid_target_positions] = np.sqrt(
            np.square(control_targets, dtype=np.float64).sum(axis=0)
            + np.square(treated_targets, dtype=np.float64).sum(axis=0)
        )
        for start in range(0, len(gene_names), block_size):
            stop = min(start + block_size, len(gene_names))
            control_block = control_expression[:, start:stop] - means[start:stop]
            treated_block = (
                train_treated_expression[:, start:stop] - means[start:stop]
            )
            numerator = (
                control_targets.T @ control_block
                + treated_targets.T @ treated_block
            ).astype(np.float64)
            block_norm = np.sqrt(
                np.square(control_block, dtype=np.float64).sum(axis=0)
                + np.square(treated_block, dtype=np.float64).sum(axis=0)
            )
            denominator = (
                target_norms[valid_target_positions, None] * block_norm[None, :]
            )
            block_correlation = np.divide(
                numerator,
                denominator,
                out=np.zeros_like(numerator),
                where=denominator > 0,
            )
            correlations[valid_target_positions, start:stop] = np.clip(
                block_correlation, -1.0, 1.0
            ).astype(np.float32)

    neighborhood_rows = []
    neighborhood_weights = []
    neighbor_counts = []
    neighbor_report: dict[str, list[dict[str, object]]] = {}
    uncovered = []
    signed_edge_count = 0
    negative_edge_count = 0
    absolute_correlations = []
    for row_index, gene in enumerate(perturbation_vocabulary):
        row = correlations[row_index]
        eligible = candidate_mask.copy()
        target_index = target_indices[row_index]
        if target_index >= 0:
            eligible[target_index] = False
        eligible &= np.isfinite(row) & (np.abs(row) > 0)
        candidate_indices = np.flatnonzero(eligible)
        count = min(top_k, len(candidate_indices))
        if count:
            magnitudes = np.abs(row[candidate_indices])
            if count < len(candidate_indices):
                selected_local = np.argpartition(-magnitudes, count - 1)[:count]
                selected_indices = candidate_indices[selected_local]
            else:
                selected_indices = candidate_indices
            selected_indices = selected_indices[
                np.argsort(-np.abs(row[selected_indices]), kind="stable")
            ]
            selected_genes = gene_names[selected_indices].tolist()
            selected_correlations = row[selected_indices]
            rows, _ = _embedding_rows(
                selected_genes,
                vocabulary,
                embedding,
                norm_weight,
                norm_bias,
            )
            signs = torch.from_numpy(np.sign(selected_correlations).astype(np.float32))
            rows = rows * signs[:, None]
            importance = torch.from_numpy(
                np.abs(selected_correlations).astype(np.float32)
            )
            importance = importance / importance.sum().clamp_min(1e-8)
            signed_edge_count += count
            negative_edge_count += int((selected_correlations < 0).sum())
            absolute_correlations.extend(
                np.abs(selected_correlations).astype(float).tolist()
            )
            neighbor_report[gene] = [
                {
                    "gene": neighbor,
                    "pearson": float(correlation),
                }
                for neighbor, correlation in zip(
                    selected_genes, selected_correlations.tolist()
                )
            ]
        else:
            rows = torch.empty(0, scgpt_weights.shape[1])
            importance = torch.empty(0)
            neighbor_report[gene] = []
            uncovered.append(gene)
        neighbor_counts.append(count)
        padding_count = top_k - count
        if padding_count:
            rows = torch.cat(
                [rows, torch.zeros(padding_count, scgpt_weights.shape[1])], dim=0
            )
            importance = torch.cat([importance, torch.zeros(padding_count)], dim=0)
        neighborhood_rows.append(rows)
        neighborhood_weights.append(importance)

    neighbor_tensor = torch.stack(neighborhood_rows)
    weight_tensor = torch.stack(neighborhood_weights)
    scgpt_weights = torch.cat(
        [scgpt_weights, torch.zeros(1, scgpt_weights.shape[1])], dim=0
    )
    neighbor_tensor = torch.cat(
        [neighbor_tensor, torch.zeros(1, top_k, neighbor_tensor.shape[-1])], dim=0
    )
    weight_tensor = torch.cat([weight_tensor, torch.zeros(1, top_k)], dim=0)
    return scgpt_weights, neighbor_tensor, weight_tensor, {
        "embedding_dim": int(scgpt_weights.shape[1]),
        "matched_genes": len(perturbation_vocabulary) - len(missing),
        "missing_genes": missing,
        "graph_source": "strict_training_coexpression",
        "coexpression_method": "signed_pearson",
        "coexpression_top_k": top_k,
        "coexpression_block_size": block_size,
        "coexpression_control_cells": len(control_expression),
        "coexpression_train_treated_cells": len(train_treated_expression),
        "coexpression_total_cells": n_cells,
        "uses_test_treated_cells": False,
        "coexpression_covered_genes": len(perturbation_vocabulary) - len(uncovered),
        "coexpression_uncovered_genes": uncovered,
        "missing_expression_genes": missing_expression_genes,
        "mean_coexpression_neighbors": float(np.mean(neighbor_counts)),
        "mean_absolute_pearson": (
            float(np.mean(absolute_correlations)) if absolute_correlations else 0.0
        ),
        "negative_edge_fraction": (
            negative_edge_count / signed_edge_count if signed_edge_count else 0.0
        ),
        "neighbors": neighbor_report,
    }


def load_optional_esm2_gene_embeddings(
    cache_path: str | Path,
    perturbation_vocabulary: tuple[str, ...],
) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
    """Load available ESM2 rows and mask genes absent from the cache.

    Missing rows are zero and must be consumed by an availability-aware router.
    """
    cache = Path(cache_path)
    metadata_path = cache.with_suffix(".json")
    if not cache.exists():
        raise FileNotFoundError(f"Missing ESM2 embedding cache: {cache}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing ESM2 cache metadata: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    symbol_to_ensembl = {
        str(symbol): str(identifier)
        for symbol, identifier in metadata.get("symbol_to_ensembl", {}).items()
    }
    with np.load(cache) as payload:
        available_keys = {
            gene: symbol_to_ensembl[gene]
            for gene in perturbation_vocabulary
            if gene in symbol_to_ensembl
            and symbol_to_ensembl[gene] in payload.files
        }
        if available_keys:
            first_key = next(iter(available_keys.values()))
            embedding_dim = int(np.asarray(payload[first_key]).shape[0])
        else:
            embedding_dim = int(metadata.get("embedding_dim", 0))
            if embedding_dim <= 0:
                raise ValueError(
                    "The ESM2 cache covers no requested genes and metadata has no "
                    "embedding_dim"
                )
        rows = np.zeros(
            (len(perturbation_vocabulary), embedding_dim), dtype=np.float32
        )
        availability = np.zeros(len(perturbation_vocabulary), dtype=bool)
        for index, gene in enumerate(perturbation_vocabulary):
            key = available_keys.get(gene)
            if key is None:
                continue
            row = np.asarray(payload[key], dtype=np.float32)
            if tuple(row.shape) != (embedding_dim,):
                raise ValueError(
                    f"ESM2 embedding {key} has shape {row.shape}; "
                    f"expected {(embedding_dim,)}"
                )
            rows[index] = row
            availability[index] = True
    rows = np.concatenate(
        [rows, np.zeros((1, embedding_dim), dtype=np.float32)], axis=0
    )
    availability = np.concatenate([availability, np.zeros(1, dtype=bool)])
    missing = [
        gene
        for gene, present in zip(perturbation_vocabulary, availability[:-1])
        if not present
    ]
    return torch.from_numpy(rows), torch.from_numpy(availability), {
        "cache_path": str(cache),
        "embedding_model": metadata.get("embedding_model"),
        "embedding_dim": embedding_dim,
        "matched_genes": len(perturbation_vocabulary) - len(missing),
        "missing_genes": missing,
        "coverage_fraction": (
            (len(perturbation_vocabulary) - len(missing))
            / max(1, len(perturbation_vocabulary))
        ),
        "strict_cache_required": False,
    }

