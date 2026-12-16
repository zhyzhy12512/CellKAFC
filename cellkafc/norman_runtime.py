"""Final Norman protocol runtime from prepared training assets."""

from __future__ import annotations

import json
import random
from pathlib import Path

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from cellkafc.config import ModelConfig, TrainingConfig
from cellkafc.control_transport import ControlOTSampler, GeneratedMeanLoss, fit_flow
from cellkafc.gene_model import CellKAFCGeneVelocityField
from cellkafc.pretrained import load_optional_esm2_gene_embeddings
from cellkafc.control_transport import transport
from cellkafc.pair_training import fit_pair_head
from cellkafc.pair import PairInteractionResidualHead
from cellkafc.residual_mean import fit_reference_krr, predict_reference


class NormanMeanLoss(GeneratedMeanLoss):
    """Generated mean loss with evaluation-mode ODE rollout."""

    def __call__(self, model, ode_steps=24):
        if ode_steps != 24:
            raise ValueError("Norman uses 24 ODE steps")
        groups = self.rng.choice(len(self.targets), self.groups, replace=False)
        indices = self.rng.choice(len(self.controls), self.groups * self.cells, replace=True)
        tokens = self.tokens[groups].repeat_interleave(self.cells, dim=0)
        start = self.control_effect[indices]
        background = self.background[indices]
        torch.randn(start.shape, device=self.device, generator=self.noise_rng)
        was_training = model.training
        model.eval()
        try:
            state = start
            for step in range(24):
                time = state.new_full((len(state),), (step + 0.5) / 24)
                state = state + (1 / 24) * model(state, time, background, tokens)
        finally:
            model.train(was_training)
        mean = self.controls[indices].reshape(self.groups, self.cells, -1).mean(1)
        mean = mean + (state - start).reshape(self.groups, self.cells, -1).mean(1) @ self.decoder
        return (mean - self.targets[groups]).square().mean()


def build_norman(assets: Path, seed: int, protocol: str, device: str,
                 esm2_cache: Path | None = None):
    """Construct the adopted prior encoder and load training-only assets."""
    if protocol not in {"additive", "holdout"}:
        raise ValueError(protocol)
    assets = Path(assets)
    data = joblib.load(assets / "train_data.joblib")
    if any(name.startswith("test") for name in vars(data)):
        raise ValueError("The training asset contains test fields")
    data.train_loss_gene_indices = np.asarray(data.evaluation_gene_indices)
    decomposition = joblib.load(assets / "decomposition.joblib")
    config = json.loads((assets / "base_config.json").read_text())
    native = torch.load(assets / "coexpr_native.pt", map_location="cpu", weights_only=False)
    cache_path = Path(esm2_cache or config["esm2_embedding_cache"])
    esm2, _, _ = load_optional_esm2_gene_embeddings(cache_path, data.perturbation_vocabulary)
    graph = torch.load(assets / "coexpression_neighborhoods.pt", map_location="cpu", weights_only=False)
    if tuple(native["graph_primary_report"]["vocabulary"]) != tuple(data.perturbation_vocabulary):
        raise ValueError("Coexpression prior vocabulary differs from training data")
    cls = CellKAFCGeneVelocityField
    cls.configure_universal_three_experts(
        native["pretrained_embeddings"], esm2, adapter_dim=256,
        projection_dropout=0.05, expert_dropout=0.05,
        initial_weights=(0.65, 0.30, 0.05),
    )
    model_config = ModelConfig(**{
        key: config["model_" + key]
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
        config=model_config,
        perturbation_padding_idx=data.padding_idx,
        pretrained_perturbation_embeddings=graph["pretrained_embeddings"],
        graph_neighbor_embeddings=graph["graph_neighbor_embeddings"],
        graph_neighbor_weights=graph["graph_neighbor_weights"],
        freeze_perturbation_embeddings=True,
        graph_gate_bias=config["graph_gate_bias"],
        graph_adapter_dim=config["graph_adapter_dim"],
        graph_dropout=config["graph_dropout"],
        graph_residual_gate_max=config["graph_residual_gate_max"],
        graph_residual_gate_init=config["graph_residual_gate_init"],
        graph_zero_init=config["graph_zero_init"],
        graph_message_enabled=True,
        pretrained_adapter_dim=config["scgpt_adapter_dim"],
        pretrained_adapter_zero_init=config["scgpt_adapter_zero_init"],
        pretrained_adapter_dropout=config["scgpt_adapter_dropout"],
        active_prior_mask=(True, protocol == "holdout", True),
    ).to(device)
    return model, data, decomposition, config


def load_norman(assets: Path, checkpoint: Path, seed: int, protocol: str,
                device: str, esm2_cache: Path | None = None):
    model, data, decomposition, config = build_norman(
        assets, seed, protocol, device, esm2_cache
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = {
        name.replace("k562_", "esm2_"): value
        for name, value in payload["model_state"].items()
    }
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, data, decomposition, config


def train_norman(assets: Path, output: Path, seed: int, protocol: str,
                 device: str, esm2_cache: Path | None = None):
    """Train the fixed Norman flow on prepared train-only ICA and OT assets."""
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        model, data, decomposition, base = build_norman(
            assets, seed, protocol, device, esm2_cache
        )
        assets = Path(assets)
        sampler = ControlOTSampler(
            np.load(assets / "train_scores.npy"), np.load(assets / "control_scores.npy"),
            data.train_condition_ids, data.train_perturbation_tokens,
            decomposition.effect_indices, decomposition.confounder_indices_,
            np.load(assets / "control_given_target_cdf.npy", mmap_mode="r"), seed,
        )
        mean_loss = NormanMeanLoss(data, decomposition, seed, device)
        training = TrainingConfig(
            steps=5000, batch_size=base["batch_size"],
            learning_rate=base["learning_rate"], weight_decay=base["weight_decay"],
            mmd_weight=base["mmd_weight"], mmd_multiscale=base["mmd_multiscale"],
            ode_steps=24,
        )
        history = fit_flow(
            model, sampler, training, device, mean_loss,
            mean_max_weight=10.0, mean_warmup_steps=500, mean_every=5,
        )
        torch.save({"model_state": model.state_dict(), "step": 5000}, output / "flow_model.pt")
        (output / "training_history.json").write_text(json.dumps(history) + "\n")
    return model, data, decomposition


def _condition_key(name: str) -> tuple[str, ...]:
    return tuple(sorted(part for part in str(name).replace("ctrl", "control").split("+")
                        if part != "control"))


def _tokens(data, name: str, device: str):
    vocabulary = {gene: index for index, gene in enumerate(data.perturbation_vocabulary)}
    genes = [part for part in str(name).replace("ctrl", "control").split("+")
             if part != "control"]
    if len(genes) not in (1, 2):
        raise ValueError(f"Expected one or two interventions: {name}")
    try:
        indices = [vocabulary[gene] for gene in genes]
    except KeyError as error:
        raise ValueError(f"Unknown intervention in {name}") from error
    return torch.tensor([indices + [data.padding_idx] * (2 - len(indices))],
                        dtype=torch.long, device=device)


@torch.no_grad()
def _source(data, decomposition, seed: int, offset: int, device: str):
    source_indices = np.random.default_rng(seed + offset).choice(len(data.control_x), 128, replace=False)
    source = torch.as_tensor(data.control_x[source_indices], device=device)
    weight, bias = decomposition.torch_effect_projection()
    effect = source @ weight.to(device) + bias.to(device)
    background = torch.as_tensor(decomposition.transform(data.control_x[source_indices]), device=device)
    return source, effect, background


@torch.no_grad()
def _baseline(model, pair, source, effect, background, tokens, decoder):
    end = transport(model, effect, background, tokens.expand(len(source), -1), 24)
    pair_change = pair(model.encode_graph_effect_features(tokens)).squeeze(0) if pair is not None else 0
    return source + (end - effect + pair_change) @ decoder


def fit_norman_pair(model, data, decomposition, seed: int, device: str):
    """Fit the fixed pair head on training-condition double interventions."""
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    source, effect, background = _source(data, decomposition, seed, 400000, device)
    control_mean = source.mean(0)
    projection, _ = decomposition.torch_effect_projection()
    projection = projection.to(device)
    decoder = decomposition.torch_effect_decoder().to(device)
    indices = torch.as_tensor(data.train_loss_gene_indices, device=device)
    names, features, predicted, observed = [], [], [], []
    with torch.no_grad():
        for condition_id, name in enumerate(data.train_conditions):
            if len(_condition_key(name)) != 2:
                continue
            rows = data.train_condition_ids == condition_id
            tokens = torch.as_tensor(data.train_perturbation_tokens[np.flatnonzero(rows)[:1]],
                                     dtype=torch.long, device=device)
            baseline = _baseline(model, None, source, effect, background, tokens, decoder)
            truth = torch.as_tensor(data.train_treated_x[rows].mean(0), device=device)
            names.append(str(name))
            features.append(model.encode_pair_interaction_features(tokens).squeeze(0))
            predicted.append(baseline.mean(0) - control_mean)
            observed.append(truth - control_mean)
    if not names:
        raise ValueError("No training double interventions for the pair head")
    base_gene = torch.stack(predicted)
    target_gene = torch.stack(observed)
    pair = fit_pair_head(
        torch.stack(features), base_gene @ projection, target_gene @ projection,
        base_gene[:, indices], target_gene[:, indices], decoder[:, indices],
        np.arange(len(names)), seed=seed + 403000,
        steps=500, rank=8, gate_max=0.2, gate_init=0.05, dropout=0.05,
        learning_rate=0.001, weight_decay=0.001, cosine_weight=0.05,
        gene_weight=1.0, l1_weight=0.001,
    )
    for parameter in pair.parameters():
        parameter.requires_grad_(False)
    return pair


def load_norman_pair(checkpoint: Path, device: str):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model_state"]
    pair = PairInteractionResidualHead(
        feature_dim=state["network.1.weight"].shape[1],
        effect_scale=state["effect_scale"],
        rank=state["network.1.weight"].shape[0],
        gate_max=0.2, gate_init=0.05, dropout=0.05,
    ).to(device)
    pair.load_state_dict(state, strict=True)
    pair.eval()
    for parameter in pair.parameters():
        parameter.requires_grad_(False)
    return pair


@torch.no_grad()
def fit_gene_reference(model, pair, data, decomposition, seed: int, device: str):
    """Fit residual means from the training populations only."""
    source, effect, background = _source(data, decomposition, seed, 200000, device)
    indices = np.asarray(data.train_loss_gene_indices)
    selected = torch.as_tensor(indices, device=device)
    source = source[:, selected]
    decoder = decomposition.torch_effect_decoder().to(device)[:, selected]
    grouped = {}
    for index, name in enumerate(data.train_conditions):
        grouped.setdefault(_condition_key(name), []).append(index)
    keys = sorted(grouped)
    bank = {}
    for key in keys:
        condition_ids = grouped[key]
        rows = np.flatnonzero(np.isin(data.train_condition_ids, condition_ids))
        tokens = torch.as_tensor(data.train_perturbation_tokens[rows[:1]], dtype=torch.long, device=device)
        baseline = _baseline(model, pair, source, effect, background, tokens, decoder)
        truth = torch.as_tensor(data.train_treated_x[rows][:, indices], device=device).mean(0)
        embedding = torch.nn.functional.normalize(model.encode_perturbations(tokens).squeeze(0), dim=0)
        bank[key] = {"baseline": baseline, "full_truth_mean": truth, "embedding": embedding}
    return fit_reference_krr(keys, bank)


def fit_norman_postprocessing(assets: Path, output: Path, seed: int, protocol: str,
                              device: str, esm2_cache: Path | None = None):
    output = Path(output)
    if (output / "pair.pt").exists() or (output / "reference.pt").exists():
        raise FileExistsError("Postprocessing outputs already exist")
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        model, data, decomposition, _ = load_norman(
            assets, output / "flow_model.pt", seed, protocol, device, esm2_cache
        )
        pair = fit_norman_pair(model, data, decomposition, seed, device)
        torch.save({"model_state": pair.state_dict()}, output / "pair.pt")
        reference = fit_gene_reference(model, pair, data, decomposition, seed, device)
        torch.save(reference, output / "reference.pt")
    return pair, reference


@torch.no_grad()
def predict_norman(assets: Path, output: Path, seed: int, protocol: str,
                   device: str, names: list[str], esm2_cache: Path | None = None):
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        output = Path(output)
        model, data, decomposition, _ = load_norman(
            assets, output / "flow_model.pt", seed, protocol, device, esm2_cache
        )
        pair = load_norman_pair(output / "pair.pt", device)
        reference = torch.load(output / "reference.pt", map_location=device, weights_only=False)
        source, effect, background = _source(data, decomposition, seed, 200000, device)
        indices = np.asarray(data.train_loss_gene_indices)
        selected = torch.as_tensor(indices, device=device)
        source = source[:, selected]
        decoder = decomposition.torch_effect_decoder().to(device)[:, selected]
        predictions = {}
        for name in names:
            tokens = _tokens(data, name, device)
            baseline = _baseline(model, pair, source, effect, background, tokens, decoder)
            embedding = torch.nn.functional.normalize(model.encode_perturbations(tokens).squeeze(0), dim=0)
            correction, _ = predict_reference(reference, {"embedding": embedding})
            predictions[name] = (baseline + correction).cpu().numpy()
        return predictions, np.asarray(data.gene_names)[indices]
