"""Fixed COM flow training from prepared, training-only assets."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import joblib
import numpy as np
import torch

from cellkafc.config import ModelConfig
from cellkafc.drug_priors import ChemMorganNestedBirdVelocityField
from cellkafc.losses import flow_matching_loss, rbf_mmd
from cellkafc.control_transport import transport
from cellkafc.pair_training import fit_pair_head
from cellkafc.pair import PairInteractionResidualHead
from cellkafc.residual_mean import fit_reference_krr, predict_reference


def _fingerprint(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    value = np.ascontiguousarray(value)
    return hashlib.sha256(str((value.shape, value.dtype)).encode() + value.tobytes()).hexdigest()


def build_model(assets_root: Path, seed: int, device: str):
    """Construct the adopted COM prior encoder from frozen assets."""
    root = Path(assets_root)
    data = joblib.load(root / "shared/train_data.joblib")
    decomposition = joblib.load(root / f"seeds/seed{seed}/latent/decomposition.joblib")
    chemical = torch.load(root / "chemical_assets/com_priors.pt", map_location="cpu", weights_only=False)
    target = torch.load(root / "assets/target_scgpt.pt", map_location="cpu", weights_only=False)
    bird = torch.load(root / "assets/subject_bird_lincs_response512.pt", map_location="cpu", weights_only=False)
    vocabulary = tuple(data.perturbation_vocabulary)
    if any(tuple(table["vocabulary"]) != vocabulary for table in (chemical, target, bird)):
        raise ValueError("COM prior tables do not match the drug vocabulary")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = ChemMorganNestedBirdVelocityField(
        effect_dim=len(decomposition.effect_indices),
        confounder_dim=len(decomposition.confounder_indices_),
        n_perturbations=len(vocabulary) + 1,
        config=ModelConfig(hidden_dim=512, depth=6, time_dim=64, perturbation_dim=256, dropout=0.05),
        perturbation_padding_idx=data.padding_idx,
        graph_message_enabled=False,
        chemberta_embeddings=chemical["chemberta_embeddings"],
        morgan_embeddings=chemical["morgan_embeddings"],
        target_scgpt_embeddings=target["embeddings"],
        bird_embeddings=bird["embeddings"],
        projection_dropout=0.1,
        expert_dropout=0.0,
        router_mode="learned",
        target_weights=(4 / 7, 1.6 / 7, 1.4 / 7),
        bird_gate_initial=0.15,
        bird_gate_maximum=0.30,
    ).to(device)
    return model, data, decomposition


class ComSourceSampler:
    """Draw target cells by condition and control cells from the stored OT coupling."""

    def __init__(self, scores, controls, ids, tokens, effect_ix, conf_ix, seed, cdf, padding_idx):
        self.scores = np.asarray(scores)
        self.controls = np.asarray(controls)
        self.ids = np.asarray(ids)
        self.tokens = np.asarray(tokens)
        self.eix = np.asarray(effect_ix)
        self.cix = np.asarray(conf_ix)
        self.rng = np.random.default_rng(seed)
        self.source_rng = np.random.default_rng(600000 + seed)
        self.conditions = np.unique(self.ids)
        self.indices = {int(c): np.flatnonzero(self.ids == c) for c in self.conditions}
        self.cdf = cdf
        frequency = {}
        active_by_condition = {}
        for condition in self.conditions:
            rows = np.unique(self.tokens[self.indices[int(condition)]], axis=0)
            if len(rows) != 1:
                raise ValueError("Each COM condition must have one token pair")
            active = tuple(int(t) for t in rows[0] if int(t) != padding_idx)
            active_by_condition[int(condition)] = active
            for token in set(active):
                frequency[token] = frequency.get(token, 0) + 1
        raw = [np.mean([float(frequency[t]) ** -1 for t in active_by_condition[int(c)]]) for c in self.conditions]
        probabilities = np.asarray(raw, dtype=np.float64)
        self.condition_probabilities = probabilities / probabilities.sum()

    def sample(self, batch_size, device):
        chosen = self.rng.choice(self.conditions, size=batch_size, p=self.condition_probabilities)
        targets = np.empty(batch_size, dtype=np.int64)
        for condition in self.conditions:
            positions = np.flatnonzero(chosen == condition)
            if len(positions):
                targets[positions] = self.rng.choice(self.indices[int(condition)], size=len(positions), replace=True)
        uniforms = self.source_rng.random(batch_size)
        sources = np.asarray([np.searchsorted(self.cdf[t], u, side="right") for t, u in zip(targets, uniforms)])
        if np.any(sources >= len(self.controls)):
            raise ValueError("OT coupling produced an invalid control index")
        y = torch.as_tensor(np.ascontiguousarray(self.scores[targets][:, self.eix]), device=device)
        start = torch.as_tensor(np.ascontiguousarray(self.controls[sources][:, self.eix]), device=device)
        background = torch.as_tensor(np.ascontiguousarray(self.controls[sources][:, self.cix]), device=device)
        tokens = torch.as_tensor(self.tokens[targets], device=device)
        return y, start, background, tokens, targets


class ComMeanLoss:
    def __init__(self, data, decomposition, seed, device):
        self.rng = np.random.default_rng(seed + 810000)
        self.device = device
        self.groups = 4
        self.cells = 32
        self.controls = torch.as_tensor(data.control_x, device=device)
        projection, bias = decomposition.torch_effect_projection()
        self.effect = self.controls @ projection.to(device) + bias.to(device)
        self.background = torch.as_tensor(decomposition.transform(data.control_x), device=device)
        self.decoder = decomposition.torch_effect_decoder().to(device)
        self.targets = torch.as_tensor(np.stack([
            data.train_treated_x[data.train_condition_ids == i].mean(0)
            for i in range(len(data.train_conditions))
        ]), device=device)
        self.tokens = torch.as_tensor(np.stack([
            data.train_perturbation_tokens[np.flatnonzero(data.train_condition_ids == i)[0]]
            for i in range(len(data.train_conditions))
        ]), device=device)

    def __call__(self, model):
        groups = self.rng.choice(len(self.targets), self.groups, replace=False)
        controls = self.rng.choice(len(self.controls), self.groups * self.cells, replace=True)
        tokens = self.tokens[groups].repeat_interleave(self.cells, dim=0)
        start = self.effect[controls]
        background = self.background[controls]
        was_training = model.training
        model.eval()
        try:
            state = start
            dt = 1.0 / 36
            for step in range(36):
                time = state.new_full((len(state),), (step + 0.5) * dt)
                state = state + dt * model(state, time, background, tokens)
        finally:
            model.train(was_training)
        mean = self.controls[controls].reshape(self.groups, self.cells, -1).mean(1)
        mean = mean + (state - start).reshape(self.groups, self.cells, -1).mean(1) @ self.decoder
        return (mean - self.targets[groups]).square().mean()


def train_flow(assets_root: Path, output: Path, seed: int, device: str):
    """Train the adopted COM flow for 6,000 steps."""
    steps = 6000
    root = Path(assets_root)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use a new empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    model, data, decomposition = build_model(root, seed, device)
    latent = root / f"seeds/seed{seed}/latent"
    sampler = ComSourceSampler(
        np.load(latent / "train_scores.npy"), np.load(latent / "control_scores.npy"),
        data.train_condition_ids, data.train_perturbation_tokens,
        decomposition.effect_indices, decomposition.confounder_indices_, seed,
        np.load(latent / "control_given_target_cdf.npy", mmap_mode="r"), data.padding_idx,
    )
    auxiliary = ComMeanLoss(data, decomposition, seed, device)
    # Match the gradient check performed before the adopted training run.
    auxiliary(model).backward()
    model.zero_grad(set_to_none=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-5)
    model.train()
    history = []
    first = None
    for step in range(1, steps + 1):
        target, start, background, tokens, _ = sampler.sample(256, device)
        # Keep the adopted run's random stream; the transport itself starts at control cells.
        noise = torch.randn_like(target)
        time = torch.rand(len(target), device=device)
        state = (1 - time[:, None]) * start + time[:, None] * target
        velocity = model(state, time, background, tokens)
        endpoint = state + (1 - time[:, None]) * velocity
        flow = flow_matching_loss(velocity, target - start)
        _, labels = torch.unique(tokens, dim=0, return_inverse=True)
        terms = [rbf_mmd(endpoint[labels == group], target[labels == group], multiscale=False)
                 for group in torch.unique(labels) if int((labels == group).sum()) > 1]
        mmd = torch.stack(terms).mean() if terms else flow.new_zeros(())
        # The zero-weight router call preserves expert-adapter random draws from the fixed run.
        prior = model.router_prior_loss(tokens)
        loss = flow + 0.02 * mmd + 0.0 * prior
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite COM flow loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        mean_value = None
        weight = 0.0
        if step % 5 == 0:
            mean_loss = auxiliary(model)
            weight = 3.0 * min(step / 250, 1.0)
            (weight * mean_loss).backward()
            mean_value = float(mean_loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1:
            first = {"target": _fingerprint(target), "tokens": _fingerprint(tokens),
                     "noise": _fingerprint(noise), "time": _fingerprint(time)}
        history.append({"step": step, "flow": float(flow.detach()), "mmd": float(mmd.detach()),
                        "mean_loss": mean_value, "mean_weight": weight})
        if step == 1 or step % 250 == 0 or step == steps:
            print(history[-1], flush=True)
    torch.save({"step": steps, "seed": seed, "model_state": model.state_dict()}, output / "flow_model.pt")
    (output / "training_history.json").write_text(json.dumps(history) + "\n")
    (output / "training_audit.json").write_text(json.dumps({"first_batch": first}, indent=2) + "\n")
    return first


def load_flow(assets_root: Path, checkpoint: Path, seed: int, device: str):
    model, data, decomposition = build_model(assets_root, seed, device)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state"], strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, data, decomposition


@torch.no_grad()
def _condition_tokens(data, name: str, device: str):
    vocabulary = {drug: i for i, drug in enumerate(data.perturbation_vocabulary)}
    parts = [part.strip() for part in name.replace("ctrl", "control").split("+")]
    if len(parts) != 2:
        raise ValueError(f"COM expects two condition components: {name}")
    unknown = [part for part in parts if part != "control" and part not in vocabulary]
    if unknown:
        raise ValueError(f"Drug absent from the frozen prior tables: {unknown}")
    row = sorted([vocabulary[part] for part in parts if part != "control"])
    row += [data.padding_idx] * (2 - len(row))
    return torch.tensor([row], dtype=torch.long, device=device)


@torch.no_grad()
def _source(data, decomposition, seed: int, offset: int, device: str, count: int = 128):
    indices = np.random.default_rng(seed + offset).choice(len(data.control_x), count, replace=False)
    expression = torch.as_tensor(data.control_x[indices], device=device)
    projection, bias = decomposition.torch_effect_projection()
    effect = expression @ projection.to(device) + bias.to(device)
    background = torch.as_tensor(decomposition.transform(data.control_x[indices]), device=device)
    return expression, effect, background


@torch.no_grad()
def _pair_training_tensors(model, data, decomposition, seed: int, device: str):
    source, start, background = _source(data, decomposition, seed, 400000, device)
    decoder = decomposition.torch_effect_decoder().to(device)
    control_mean = source.mean(0)
    names, features, predicted, observed = [], [], [], []
    for condition_id, name in enumerate(data.train_conditions):
        if sum(part != "control" for part in str(name).replace("ctrl", "control").split("+")) != 2:
            continue
        tokens = _condition_tokens(data, str(name), device)
        end = transport(model, start, background, tokens.expand(len(source), -1), 36)
        baseline = source + (end - start) @ decoder
        rows = data.train_condition_ids == condition_id
        truth = torch.as_tensor(data.train_treated_x[rows].mean(0), device=device)
        names.append(str(name))
        features.append(model.encode_pair_interaction_features(tokens).squeeze(0))
        predicted.append(baseline.mean(0) - control_mean)
        observed.append(truth - control_mean)
    if not names:
        raise ValueError("No two-drug training conditions were found")
    base_gene, target_gene = torch.stack(predicted), torch.stack(observed)
    projection, _ = decomposition.torch_effect_projection()
    projection = projection.to(device)
    indices = torch.as_tensor(data.train_loss_gene_indices, device=device)
    return {
        "names": names,
        "features": torch.stack(features),
        "base_effect": base_gene @ projection,
        "target_effect": target_gene @ projection,
        "base_gene": base_gene[:, indices],
        "target_gene": target_gene[:, indices],
        "decoder": decoder[:, indices],
    }


def fit_com_pair(model, data, decomposition, seed: int, device: str):
    """Fit the fixed two-drug interaction head on training conditions only."""
    tensors = _pair_training_tensors(model, data, decomposition, seed, device)
    pair = fit_pair_head(
        tensors["features"], tensors["base_effect"], tensors["target_effect"],
        tensors["base_gene"], tensors["target_gene"], tensors["decoder"],
        np.arange(len(tensors["names"])), seed=seed + 403000, steps=250,
        rank=8, gate_max=0.2, gate_init=0.05, dropout=0.0,
        learning_rate=0.001, weight_decay=0.0001, cosine_weight=0.0,
        gene_weight=0.5, l1_weight=0.0,
    )
    for parameter in pair.parameters():
        parameter.requires_grad_(False)
    return pair


def load_pair(checkpoint: Path, device: str):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload["model_state"]
    pair = PairInteractionResidualHead(
        feature_dim=state["network.1.weight"].shape[1],
        effect_scale=state["effect_scale"], rank=state["network.1.weight"].shape[0],
        gate_max=0.2, gate_init=0.05, dropout=0.0,
    ).to(device)
    pair.load_state_dict(state, strict=True)
    pair.eval()
    for parameter in pair.parameters():
        parameter.requires_grad_(False)
    return pair


@torch.no_grad()
def _baseline(model, pair, source, start, background, tokens, decoder):
    end = transport(model, start, background, tokens.expand(len(source), -1), 36)
    pair_change = pair(model.encode_graph_effect_features(tokens)).squeeze(0)
    return source + (end - start + pair_change) @ decoder


@torch.no_grad()
def fit_com_reference(model, pair, data, decomposition, seed: int, device: str):
    """Calibrate residual means using observed training conditions only."""
    source, start, background = _source(data, decomposition, seed, 200000, device)
    indices = torch.as_tensor(data.train_loss_gene_indices, device=device)
    source = source[:, indices]
    decoder = decomposition.torch_effect_decoder().to(device)[:, indices]
    bank = {}
    for condition_id, name in enumerate(data.train_conditions):
        tokens = _condition_tokens(data, str(name), device)
        key = tuple(sorted(part for part in str(name).replace("ctrl", "control").split("+") if part != "control"))
        rows = data.train_condition_ids == condition_id
        bank[key] = {
            "baseline": _baseline(model, pair, source, start, background, tokens, decoder),
            "full_truth_mean": torch.as_tensor(data.train_treated_x[rows][:, data.train_loss_gene_indices], device=device).mean(0),
            "embedding": torch.nn.functional.normalize(model.encode_perturbations(tokens).squeeze(0), dim=0),
        }
    return fit_reference_krr(sorted(bank), bank)


def fit_com_postprocessing(assets_root: Path, flow_checkpoint: Path, output: Path, seed: int, device: str):
    """Fit the pair head and residual correction after flow training."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "pair.pt").exists() or (output / "reference.pt").exists():
        raise FileExistsError(f"Postprocessing outputs already exist in {output}")
    model, data, decomposition = load_flow(assets_root, flow_checkpoint, seed, device)
    pair = fit_com_pair(model, data, decomposition, seed, device)
    torch.save({"model_state": pair.state_dict()}, output / "pair.pt")
    reference = fit_com_reference(model, pair, data, decomposition, seed, device)
    torch.save(reference, output / "reference.pt")
    return pair, reference


@torch.no_grad()
def predict_com(assets_root: Path, checkpoint_dir: Path, seed: int, device: str, names: list[str]):
    """Predict named COM conditions from the fixed control-cell source sample."""
    checkpoint_dir = Path(checkpoint_dir)
    model, data, decomposition = load_flow(assets_root, checkpoint_dir / "flow_model.pt", seed, device)
    pair = load_pair(checkpoint_dir / "pair.pt", device)
    reference = torch.load(checkpoint_dir / "reference.pt", map_location=device, weights_only=False)
    source, start, background = _source(data, decomposition, seed, 200000, device)
    indices = torch.as_tensor(data.train_loss_gene_indices, device=device)
    source = source[:, indices]
    decoder = decomposition.torch_effect_decoder().to(device)[:, indices]
    predictions = {}
    for name in names:
        tokens = _condition_tokens(data, name, device)
        baseline = _baseline(model, pair, source, start, background, tokens, decoder)
        embedding = torch.nn.functional.normalize(model.encode_perturbations(tokens).squeeze(0), dim=0)
        correction, _ = predict_reference(reference, {"embedding": embedding})
        predictions[name] = (baseline + correction).cpu().numpy()
    gene_names = np.asarray(data.gene_names)[data.train_loss_gene_indices]
    return predictions, gene_names
