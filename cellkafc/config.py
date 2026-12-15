from __future__ import annotations
from dataclasses import dataclass

@dataclass
class DecompositionConfig:
    n_pca_components: int = 10
    n_ica_components: int = 10
    n_confounder_components: int = 6
    selection_method: str = "threshold"
    dependence_metric: str = "chatterjee"
    dependence_threshold: float = 0.15
    max_iter: int = 3000
    tolerance: float = 1e-2


@dataclass
class ModelConfig:
    hidden_dim: int = 256
    depth: int = 4
    time_dim: int = 32
    perturbation_dim: int = 32
    dropout: float = 0.0


@dataclass
class TrainingConfig:
    steps: int = 300
    batch_size: int = 128
    learning_rate: float = 2e-4
    weight_decay: float = 1e-5
    grad_clip: float = 1.0
    sigma_min: float = 0.01
    confounder_weight: float = 0.1
    mmd_weight: float = 0.02
    mmd_multiscale: bool = False
    identity_weight: float = 0.05
    effect_aux_weight: float = 0.0
    log_every: int = 25
    ode_steps: int = 24
    device: str = "auto"

