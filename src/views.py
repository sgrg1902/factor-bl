"""The 2x2 view design, the neutral controls, and the Omega rule.

Four cells are formed by crossing what the network forecasts with what the
views are expressed on:

=========  ==========================  =====================================
Cell       Network forecasts           Views expressed on
=========  ==========================  =====================================
A          individual industries       individual industries  (P = I)
B          factor portfolios           factor portfolios      (P = loadings)
C          individual industries       factor portfolios      (Q = P rhat)
D          factor portfolios           individual industries  (Q = P^+ ghat)
=========  ==========================  =====================================

A is the practitioner default and B is the proposal, so B - A is the headline.
C and D are what make the design a controlled experiment rather than a horse
race: holding the forecaster fixed and changing only the structure gives the
*structure* effect (C - A and B - D), while holding the structure fixed and
changing only the target gives the *target* effect (D - A and B - C).

Every cell also has a **neutral-view control** with the same ``P``, ``Omega``,
``tau``, optimiser and costs but ``Q = P Pi``.  Neutral views leave the
posterior mean equal to the prior, yet the posterior covariance still depends
on ``P`` and ``Omega``, so the control captures the portfolio tilt that comes
from the structure alone.  Scoring each cell against its own control is what
stops a cell being rewarded for trading less by construction.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .factors import FactorBasis, basis_transfer

CELLS = ("A", "B", "C", "D")

# Which forecaster each cell consumes, and what its views are expressed on.
CELL_SPEC = {
    "A": {"target": "asset", "structure": "asset"},
    "B": {"target": "factor", "structure": "factor"},
    "C": {"target": "asset", "structure": "factor"},
    "D": {"target": "factor", "structure": "asset"},
}


@dataclass
class ViewSet:
    """Everything the Black-Litterman step needs for one cell at one date."""

    p: np.ndarray            # K x N linking matrix
    q: np.ndarray            # K views
    omega: np.ndarray        # K diagonal entries
    q_neutral: np.ndarray    # P Pi, the control's views


def build_p(structure: str, basis: FactorBasis, n_assets: int) -> np.ndarray:
    """Linking matrix: the identity for asset views, the loadings for factor views."""
    if structure == "asset":
        return np.eye(n_assets)
    if structure == "factor":
        return basis.loadings
    raise ValueError(structure)


def build_q(cell: str,
            asset_forecast: np.ndarray | None,
            factor_forecast: np.ndarray | None,
            basis: FactorBasis) -> np.ndarray:
    """View vector for a cell, from whichever forecast that cell consumes."""
    if cell == "A":
        return np.asarray(asset_forecast, dtype=float)
    if cell == "B":
        return np.asarray(factor_forecast, dtype=float)
    if cell == "C":
        # Aggregate asset forecasts into factor views: Q = P rhat.
        return basis.loadings @ np.asarray(asset_forecast, dtype=float)
    if cell == "D":
        # Spread factor forecasts back over assets: Q = P^+ ghat.
        return basis.pseudo_inverse() @ np.asarray(factor_forecast, dtype=float)
    raise ValueError(cell)


class OmegaEstimator:
    """Diagonal Omega from the cell's own realised forecast errors.

    For every view ``k`` the entry is ``tau * MSE_k`` over the last ``window``
    *matured* forecasts, requiring at least ``minimum`` of them.  A forecast
    made at ``t`` for ``t+1..t+5`` matures only at ``t+5``, so nothing enters
    Omega before it could have been observed.

    Factor views need one extra step.  The rolling error window spans up to a
    year and therefore several quarterly bases, and a stored error in last
    quarter's basis is not comparable with this quarter's.  Errors are
    therefore carried forward through ``basis_transfer`` whenever the basis
    changes, which is exact for returns inside the factor subspace.
    """

    def __init__(self, k: int, tau: float, window: int = 52, minimum: int = 26,
                 floor: float = 1e-10, scale_by_tau: bool = True,
                 omega_scale: float = 1.0):
        self.k, self.tau = k, tau
        self.window, self.minimum, self.floor = window, minimum, floor
        self.scale_by_tau = scale_by_tau
        self.omega_scale = omega_scale
        self.errors: deque[np.ndarray] = deque(maxlen=window)
        self.basis: FactorBasis | None = None

    def rebase(self, new_basis: FactorBasis) -> None:
        """Map stored errors into a new factor basis."""
        if self.basis is not None and self.errors:
            transfer = basis_transfer(new_basis, self.basis)
            self.errors = deque((transfer @ e for e in self.errors),
                                maxlen=self.window)
        self.basis = new_basis

    def add(self, error: np.ndarray) -> None:
        self.errors.append(np.asarray(error, dtype=float))

    def ready(self) -> bool:
        return len(self.errors) >= self.minimum

    def value(self, fallback: np.ndarray) -> np.ndarray:
        """Current diagonal; ``fallback`` is used until enough errors exist.

        When ``scale_by_tau=True`` (M7 baseline), returns ``tau * MSE`` where
        ``tau`` cancels against ``(tau Sigma)^-1`` in the BL posterior.  Setting
        ``scale_by_tau=False`` returns ``omega_scale * MSE``, preserving the
        Bayesian shrinkage of ``tau``.
        """
        mult = (self.tau if self.scale_by_tau else 1.0) * self.omega_scale
        if not self.ready():
            return np.maximum(mult * np.asarray(fallback, dtype=float), self.floor)
        stacked = np.vstack(self.errors)
        mse = np.mean(stacked ** 2, axis=0)
        return np.maximum(mult * mse, self.floor)


def prior_view_variance(p: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Variance of each view portfolio under the prior covariance.

    Used as the Omega fallback during burn-in, before enough matured forecast
    errors exist.  It says "this view is as uncertain as the thing it is a view
    about", which is neutral rather than confident.
    """
    return np.einsum("kn,nm,km->k", p, sigma, p)
