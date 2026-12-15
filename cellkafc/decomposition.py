from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.stats import rankdata
from sklearn.decomposition import FastICA, PCA
from sklearn.preprocessing import StandardScaler

from cellkafc.config import DecompositionConfig


FloatArray = NDArray[np.float32]


@dataclass(frozen=True)
class DecompositionResult:
    control_scores: FloatArray
    treated_scores: FloatArray
    confounder_indices: NDArray[np.int64]
    dependence_scores: FloatArray


class ICAConfounderDecomposition:
    """PCA/ICA decomposition with treatment-dependence component ranking."""

    def __init__(self, config: DecompositionConfig, seed: int) -> None:
        self.config = config
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=config.n_pca_components, random_state=seed)
        self.ica = FastICA(
            n_components=config.n_ica_components,
            whiten="unit-variance",
            max_iter=config.max_iter,
            random_state=seed,
            tol=config.tolerance,
        )
        self.confounder_indices_: NDArray[np.int64] | None = None
        self.dependence_scores_: FloatArray | None = None

    def fit_transform(
        self,
        control_x: FloatArray,
        treated_x: FloatArray,
        treated_labels: NDArray[np.int64],
    ) -> DecompositionResult:
        self.fit(control_x, treated_x, treated_labels)
        return DecompositionResult(
            control_scores=self.transform(control_x),
            treated_scores=self.transform(treated_x),
            confounder_indices=self.confounder_indices_,
            dependence_scores=self.dependence_scores_,
        )

    def fit(
        self,
        control_x: FloatArray,
        treated_x: FloatArray,
        treated_labels: NDArray[np.int64],
    ) -> ICAConfounderDecomposition:
        """Fit on representative cells; larger populations can be transformed later."""
        pooled = np.concatenate([control_x, treated_x], axis=0)
        scaled = self.scaler.fit_transform(pooled)
        pca_scores = self.pca.fit_transform(scaled)
        ica_scores = self.ica.fit_transform(pca_scores).astype(np.float32)

        labels = np.concatenate(
            [np.full(len(control_x), -1, dtype=np.int64), treated_labels]
        )
        dependence = self._dependence_scores(ica_scores, labels)
        indices = self._select_confounder_indices(dependence)
        self.confounder_indices_ = indices.astype(np.int64)
        self.dependence_scores_ = dependence
        return self

    def _dependence_scores(
        self, components: FloatArray, labels: NDArray[np.int64]
    ) -> FloatArray:
        categories = np.unique(labels)
        scores = np.zeros(components.shape[1], dtype=np.float32)
        for category in categories:
            indicator = (labels == category).astype(np.float32)
            if self.config.dependence_metric == "chatterjee":
                category_scores = np.asarray(
                    [self._chatterjee_xi(component, indicator) for component in components.T],
                    dtype=np.float32,
                )
            elif self.config.dependence_metric == "pearson":
                normalized_indicator = (indicator - indicator.mean()) / (
                    indicator.std() + 1e-8
                )
                centered = components - components.mean(axis=0, keepdims=True)
                normalized = centered / (
                    components.std(axis=0, keepdims=True) + 1e-8
                )
                category_scores = np.abs(
                    (normalized * normalized_indicator[:, None]).mean(axis=0)
                ).astype(np.float32)
            else:
                raise ValueError(
                    f"Unknown dependence metric: {self.config.dependence_metric}"
                )
            scores = np.maximum(scores, category_scores)
        return scores

    def _select_confounder_indices(
        self, dependence: FloatArray
    ) -> NDArray[np.int64]:
        if self.config.selection_method == "threshold":
            indices = np.flatnonzero(
                dependence < self.config.dependence_threshold
            ).astype(np.int64)
            if len(indices) == 0:
                raise ValueError(
                    "No confounder components passed the dependence threshold; "
                    "increase decomposition.dependence_threshold"
                )
            return indices
        if self.config.selection_method == "fixed":
            return np.argsort(dependence)[: self.config.n_confounder_components].astype(
                np.int64
            )
        raise ValueError(f"Unknown selection method: {self.config.selection_method}")

    @staticmethod
    def _chatterjee_xi(x: FloatArray, y: FloatArray) -> float:
        """Chatterjee's rank correlation, matching CINEMA-OT's Xi statistic."""
        n = len(x)
        if n < 2:
            return 0.0
        order = np.argsort(x, kind="stable")
        f = rankdata(y, method="max") / n
        g = rankdata(-y, method="max") / n
        denominator = np.mean(g * (1.0 - g))
        if denominator <= 1e-12:
            return 0.0
        mean_absolute = np.mean(np.abs(np.diff(f[order]))) * (n - 1) / (2 * n)
        return float(np.clip(1.0 - mean_absolute / denominator, 0.0, 1.0))

    def transform(self, x: FloatArray) -> FloatArray:
        self._check_fitted()
        scores = self.transform_all_components(x)
        return scores[:, self.confounder_indices_].astype(np.float32)

    def transform_all_components(self, x: FloatArray) -> FloatArray:
        """Project expression into every fitted ICA component."""
        self._check_fitted()
        scores = self.ica.transform(self.pca.transform(self.scaler.transform(x)))
        return scores.astype(np.float32)

    @property
    def effect_indices(self) -> NDArray[np.int64]:
        """Return ICA components excluded from the confounder representation."""
        self._check_fitted()
        return np.setdiff1d(
            np.arange(self.config.n_ica_components), self.confounder_indices_
        ).astype(np.int64)

    def torch_affine_projection(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return weight and bias for the selected ICA transform: x @ W + b."""
        self._check_fitted()
        return self._torch_affine_projection(self.confounder_indices_)

    def torch_effect_projection(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the affine projection into treatment-associated components."""
        self._check_fitted()
        return self._torch_affine_projection(self.effect_indices)

    def _torch_affine_projection(
        self, indices: NDArray[np.int64]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_scale = 1.0 / self.scaler.scale_
        pca_components = self.pca.components_.T
        ica_components = self.ica.components_.T
        full_weight = inv_scale[:, None] * (pca_components @ ica_components)
        scaled_zero = -self.scaler.mean_ * inv_scale
        pca_zero = (scaled_zero - self.pca.mean_) @ pca_components
        full_bias = (pca_zero - self.ica.mean_) @ ica_components
        return (
            torch.tensor(full_weight[:, indices], dtype=torch.float32),
            torch.tensor(full_bias[indices], dtype=torch.float32),
        )

    def torch_effect_decoder(self) -> torch.Tensor:
        """Map a change in effect-component scores back to expression space."""
        self._check_fitted()
        indices = self.effect_indices
        decoder = (
            self.ica.mixing_[:, indices].T @ self.pca.components_
        ) * self.scaler.scale_[None, :]
        return torch.tensor(decoder, dtype=torch.float32)

    def _check_fitted(self) -> None:
        if self.confounder_indices_ is None:
            raise RuntimeError("Decomposition must be fitted before use")
