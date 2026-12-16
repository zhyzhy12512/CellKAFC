"""Fixed RPE1 single-gene protocol from prepared training assets."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from cellkafc.config import ModelConfig, TrainingConfig
from cellkafc.control_transport import ControlOTSampler, fit_flow
from cellkafc.gene_model import CellKAFCGeneVelocityField
from cellkafc.norman_runtime import NormanMeanLoss, _source, _tokens, _baseline, fit_gene_reference
from cellkafc.pretrained import load_optional_esm2_gene_embeddings
from cellkafc.residual_mean import predict_reference


def build_rpe1(assets_root: Path, latent_root: Path, seed: int, device: str,
               esm2_cache: Path | None = None):
    root = Path(assets_root)
    latent = Path(latent_root) / f"seeds/seed{seed}/latent"
    data = joblib.load(root / "shared/train_data.joblib")
    if any(name.startswith("test") for name in vars(data)):
        raise ValueError("The training asset contains test fields")
    tokens = np.asarray(data.train_perturbation_tokens)
    if tokens.ndim != 2 or tokens.shape[1] != 1:
        raise ValueError("RPE1 training tokens must have one intervention slot")
    data.train_perturbation_tokens = np.column_stack(
        [tokens[:, 0], np.full(len(tokens), data.padding_idx, dtype=np.int64)]
    )
    data.train_loss_gene_indices = np.asarray(data.evaluation_gene_indices, dtype=np.int64)
    decomposition = joblib.load(latent / "decomposition.joblib")
    old = root / f"three_prior/seed{seed}"
    base = json.loads((old / "run_config.json").read_text())
    native = torch.load(root / "shared/rpe1_graph_primary_trainonly.pt", map_location="cpu", weights_only=False)
    if tuple(native["graph_primary_report"]["vocabulary"]) != tuple(data.perturbation_vocabulary):
        raise ValueError("RPE1 graph vocabulary differs from training data")
    cache = Path(esm2_cache or base["esm2_embedding_cache"])
    esm2, _, _ = load_optional_esm2_gene_embeddings(cache, data.perturbation_vocabulary)
    graph = torch.load(old / "coexpression_neighborhoods.pt", map_location="cpu", weights_only=False)
    cls = CellKAFCGeneVelocityField
    cls.configure_universal_three_experts(
        native["pretrained_embeddings"], esm2, adapter_dim=256,
        projection_dropout=0.05, expert_dropout=0.05,
        initial_weights=(0.65, 0.30, 0.05),
    )
    config = ModelConfig(**{
        key: base["model_" + key]
        for key in ("hidden_dim", "depth", "time_dim", "perturbation_dim", "dropout")
    })
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = cls(
        effect_dim=len(decomposition.effect_indices),
        confounder_dim=len(decomposition.confounder_indices_),
        n_perturbations=len(data.perturbation_vocabulary) + 1,
        config=config,
        perturbation_padding_idx=data.padding_idx,
        pretrained_perturbation_embeddings=graph["pretrained_embeddings"],
        graph_neighbor_embeddings=graph["graph_neighbor_embeddings"],
        graph_neighbor_weights=graph["graph_neighbor_weights"],
        freeze_perturbation_embeddings=True,
        graph_gate_bias=base["graph_gate_bias"],
        graph_adapter_dim=base["graph_adapter_dim"],
        graph_dropout=base["graph_dropout"],
        graph_residual_gate_max=base["graph_residual_gate_max"],
        graph_residual_gate_init=base["graph_residual_gate_init"],
        graph_zero_init=base["graph_zero_init"],
        graph_message_enabled=True,
        pretrained_adapter_dim=base["scgpt_adapter_dim"],
        pretrained_adapter_zero_init=base["scgpt_adapter_zero_init"],
        pretrained_adapter_dropout=base["scgpt_adapter_dropout"],
        active_prior_mask=(False, True, True),
    ).to(device)
    with torch.no_grad():
        model.three_expert_router.bias.copy_(
            torch.tensor([math.log(value) for value in (0.55, 0.30, 0.15)],
                         dtype=model.three_expert_router.bias.dtype, device=device)
        )
    model._initial_weights = (0.55, 0.30, 0.15)
    return model, data, decomposition, base


def load_rpe1(assets_root: Path, latent_root: Path, checkpoint: Path,
              seed: int, device: str, esm2_cache: Path | None = None):
    model, data, decomposition, base = build_rpe1(
        assets_root, latent_root, seed, device, esm2_cache
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = {name.replace("k562_", "esm2_"): value
             for name, value in payload["model_state"].items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, data, decomposition, base


def train_rpe1(assets_root: Path, latent_root: Path, output: Path,
               seed: int, device: str, esm2_cache: Path | None = None):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        model, data, decomposition, base = build_rpe1(
            assets_root, latent_root, seed, device, esm2_cache
        )
        latent = Path(latent_root) / f"seeds/seed{seed}/latent"
        sampler = ControlOTSampler(
            np.load(latent / "train_scores.npy"), np.load(latent / "control_scores.npy"),
            data.train_condition_ids, data.train_perturbation_tokens,
            decomposition.effect_indices, decomposition.confounder_indices_,
            np.load(latent / "control_given_target_cdf.npy", mmap_mode="r"), seed,
        )
        mean_loss = NormanMeanLoss(data, decomposition, seed, device)
        # The adopted RPE1 run made one training-only rollout check before fitting.
        mean_loss(model).backward()
        model.zero_grad(set_to_none=True)
        training = TrainingConfig(
            steps=500, batch_size=base["batch_size"],
            learning_rate=base["learning_rate"], weight_decay=base["weight_decay"],
            mmd_weight=base["mmd_weight"], mmd_multiscale=base["mmd_multiscale"],
            ode_steps=24,
        )
        history = fit_flow(
            model, sampler, training, device, mean_loss,
            mean_max_weight=10.0, mean_warmup_steps=500, mean_every=5,
        )
        torch.save({"model_state": model.state_dict(), "step": 500}, output / "flow_model.pt")
        (output / "training_history.json").write_text(json.dumps(history) + "\n")
    return model, data, decomposition


def fit_rpe1_postprocessing(assets_root: Path, latent_root: Path, output: Path,
                            seed: int, device: str, esm2_cache: Path | None = None):
    output = Path(output)
    if (output / "reference.pt").exists():
        raise FileExistsError(output / "reference.pt")
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        model, data, decomposition, _ = load_rpe1(
            assets_root, latent_root, output / "flow_model.pt", seed, device, esm2_cache
        )
        reference = fit_gene_reference(model, None, data, decomposition, seed, device)
        torch.save(reference, output / "reference.pt")
    return reference


@torch.no_grad()
def predict_rpe1(assets_root: Path, latent_root: Path, output: Path, seed: int,
                 device: str, names: list[str], esm2_cache: Path | None = None):
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        output = Path(output)
        model, data, decomposition, _ = load_rpe1(
            assets_root, latent_root, output / "flow_model.pt", seed, device, esm2_cache
        )
        reference = torch.load(output / "reference.pt", map_location=device, weights_only=False)
        source, effect, background = _source(data, decomposition, seed, 200000, device)
        indices = np.asarray(data.train_loss_gene_indices)
        selected = torch.as_tensor(indices, device=device)
        source = source[:, selected]
        decoder = decomposition.torch_effect_decoder().to(device)[:, selected]
        predictions = {}
        for name in names:
            if len([part for part in str(name).replace("ctrl", "control").split("+")
                    if part != "control"]) != 1:
                raise ValueError("RPE1 requires a single gene intervention")
            tokens = _tokens(data, name, device)
            baseline = _baseline(model, None, source, effect, background, tokens, decoder)
            embedding = torch.nn.functional.normalize(model.encode_perturbations(tokens).squeeze(0), dim=0)
            correction, _ = predict_reference(reference, {"embedding": embedding})
            predictions[name] = (baseline + correction).cpu().numpy()
        return predictions, np.asarray(data.gene_names)[indices]
