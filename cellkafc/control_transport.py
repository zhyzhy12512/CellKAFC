"""Control-cell transport used by CellKAFC's final model.

Inputs are training-only ICA scores, a control-to-target sampling CDF, and
condition tokens.
"""

from __future__ import annotations

import numpy as np
import torch

from cellkafc.losses import flow_matching_loss, rbf_mmd


class ControlOTSampler:
    def __init__(self, treated_scores, control_scores, condition_ids, tokens,
                 effect_indices, background_indices, coupling_cdf, seed):
        self.treated = np.asarray(treated_scores, dtype=np.float32)
        self.controls = np.asarray(control_scores, dtype=np.float32)
        self.condition_ids = np.asarray(condition_ids)
        self.tokens = np.asarray(tokens)
        self.effect_indices = np.asarray(effect_indices)
        self.background_indices = np.asarray(background_indices)
        self.coupling_cdf = coupling_cdf
        self.target_rng = np.random.default_rng(seed)
        self.source_rng = np.random.default_rng(600000 + seed)
        self.conditions = np.unique(self.condition_ids)
        self.condition_rows = {
            value: np.flatnonzero(self.condition_ids == value)
            for value in self.conditions
        }

    def sample(self, batch_size, device):
        chosen_conditions = self.target_rng.choice(self.conditions, size=batch_size)
        target_rows = np.empty(batch_size, dtype=np.int64)
        for condition in self.conditions:
            positions = np.flatnonzero(chosen_conditions == condition)
            if len(positions):
                target_rows[positions] = self.target_rng.choice(
                    self.condition_rows[condition], size=len(positions), replace=True
                )
        uniforms = self.source_rng.random(batch_size)
        control_rows = np.asarray([
            np.searchsorted(self.coupling_cdf[target], draw, side="right")
            for target, draw in zip(target_rows, uniforms)
        ])
        if np.any(control_rows >= len(self.controls)):
            raise ValueError("Control OT CDF produced an invalid row")
        target = torch.as_tensor(
            np.ascontiguousarray(self.treated[target_rows][:, self.effect_indices]),
            device=device,
        )
        control_effect = torch.as_tensor(
            np.ascontiguousarray(self.controls[control_rows][:, self.effect_indices]),
            device=device,
        )
        background = torch.as_tensor(
            np.ascontiguousarray(self.controls[control_rows][:, self.background_indices]),
            device=device,
        )
        tokens = torch.as_tensor(self.tokens[target_rows], device=device)
        return target, control_effect, background, tokens


def transport(model, control_effect, background, tokens, steps=24):
    state = control_effect
    dt = 1.0 / steps
    for step in range(steps):
        time = state.new_full((len(state),), (step + 0.5) * dt)
        state = state + dt * model(state, time, background, tokens)
    return state


class GeneratedMeanLoss:
    def __init__(self, data, decomposition, seed, device, groups=4, cells=32):
        self.rng = np.random.default_rng(seed + 810000)
        self.noise_rng = torch.Generator(device=device).manual_seed(seed + 820000)
        self.device = device
        self.groups = groups
        self.cells = cells
        self.controls = torch.as_tensor(data.control_x, device=device)
        projection, bias = decomposition.torch_effect_projection()
        self.control_effect = self.controls @ projection.to(device) + bias.to(device)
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

    def __call__(self, model, ode_steps=24):
        groups = self.rng.choice(len(self.targets), self.groups, replace=False)
        indices = self.rng.choice(len(self.controls), self.groups * self.cells, replace=True)
        tokens = self.tokens[groups].repeat_interleave(self.cells, dim=0)
        start = self.control_effect[indices]
        background = self.background[indices]
        # Draw from the separate generated-mean random stream for repeatability.
        torch.randn(start.shape, device=self.device, generator=self.noise_rng)
        was_training = model.training
        model.eval()
        try:
            end = transport(model, start, background, tokens, ode_steps)
        finally:
            model.train(was_training)
        original_mean = self.controls[indices].reshape(self.groups, self.cells, -1).mean(1)
        displacement = (end - start).reshape(self.groups, self.cells, -1).mean(1)
        predicted_mean = original_mean + displacement @ self.decoder
        return (predicted_mean - self.targets[groups]).square().mean()


def fit_flow(model, sampler, config, device, generated_mean=None,
             mean_max_weight=10.0, mean_warmup_steps=500, mean_every=5):
    """Fit the final control-start flow; caller supplies training-only assets."""
    model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    history = []
    for step in range(1, config.steps + 1):
        target, start, background, tokens = sampler.sample(config.batch_size, device)
        torch.randn_like(target)
        time = torch.rand(len(target), device=device)
        state = (1 - time[:, None]) * start + time[:, None] * target
        velocity = model(state, time, background, tokens)
        endpoint = state + (1 - time[:, None]) * velocity
        flow = flow_matching_loss(velocity, target - start)
        _, groups = torch.unique(tokens, dim=0, return_inverse=True)
        terms = []
        for group in torch.unique(groups):
            mask = groups == group
            if int(mask.sum()) > 1:
                terms.append(rbf_mmd(endpoint[mask], target[mask], multiscale=config.mmd_multiscale))
        mmd = torch.stack(terms).mean() if terms else torch.zeros((), device=device)
        optimizer.zero_grad(set_to_none=True)
        (flow + config.mmd_weight * mmd).backward()
        mean_value = None
        mean_weight = 0.0
        if generated_mean is not None and step % mean_every == 0:
            mean_weight = mean_max_weight * min(step / mean_warmup_steps, 1.0)
            mean_loss = generated_mean(model, config.ode_steps)
            (mean_weight * mean_loss).backward()
            mean_value = float(mean_loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()
        history.append({"step": step, "flow": float(flow.detach()),
                        "mmd": float(mmd.detach()), "mean": mean_value,
                        "mean_weight": mean_weight})
    return history


@torch.no_grad()
def predict_expression(model, control_expression, control_effect,
                       background, tokens, effect_decoder, ode_steps=24):
    model.eval()
    end = transport(model, control_effect, background, tokens, ode_steps)
    return control_expression + (end - control_effect) @ effect_decoder
