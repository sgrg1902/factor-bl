"""The Black-Litterman engine and the portfolio optimiser.

The posterior mean is the textbook expression

    mu = [(tau Sigma)^-1 + P' Omega^-1 P]^-1 [(tau Sigma)^-1 Pi + P' Omega^-1 Q]

and the posterior covariance is

    Sigma_BL = Sigma + [(tau Sigma)^-1 + P' Omega^-1 P]^-1.

Two properties matter for the study and are asserted in the tests:

* With *neutral* views, ``Q = P Pi``, the posterior mean collapses to the prior
  exactly, for any ``P`` and any ``Omega``.  The posterior **covariance** does
  not: it still depends on ``P`` and ``Omega``.  That residual dependence is
  the structural tilt the neutral-view control is designed to remove from the
  comparison, which is the whole reason the control exists.
* The active position implied by the views lies in the row space of ``P``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize


@dataclass
class BLResult:
    mu: np.ndarray            # posterior expected excess returns
    sigma_bl: np.ndarray      # posterior covariance
    effective_dof: float      # how many degrees of freedom the views occupy


def posterior(pi: np.ndarray,
              sigma: np.ndarray,
              tau: float,
              p: np.ndarray,
              q: np.ndarray,
              omega: np.ndarray) -> BLResult:
    """Black-Litterman posterior moments.

    ``omega`` may be given as a 1-d array, in which case it is read as the
    diagonal of a diagonal matrix.
    """
    if omega.ndim == 1:
        omega_inv = np.diag(1.0 / omega)
    else:
        omega_inv = np.linalg.inv(omega)

    a = np.linalg.inv(tau * sigma)          # prior precision
    b = p.T @ omega_inv @ p                 # view precision, mapped to assets
    joint = np.linalg.inv(a + b)

    mu = joint @ (a @ pi + p.T @ omega_inv @ q)
    sigma_bl = sigma + joint

    # tr[(A+B)^-1 B] in [0, N]: the share of the posterior's degrees of freedom
    # the views actually control.  Reported as a mechanism diagnostic.
    dof = float(np.trace(joint @ b))
    return BLResult(mu=mu, sigma_bl=sigma_bl, effective_dof=dof)


def equilibrium_prior(sigma: np.ndarray, w_mkt: np.ndarray, lam: float) -> np.ndarray:
    """Reverse-optimised equilibrium excess returns, ``Pi = lambda Sigma w``."""
    return lam * sigma @ w_mkt


def neutral_views(p: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """``Q = P Pi``: views that agree exactly with the prior, carrying no
    information.  The control specification for each cell."""
    return p @ pi


def optimise(mu: np.ndarray,
             sigma_bl: np.ndarray,
             lam: float,
             cap: float | None = 0.25,
             long_only: bool = True,
             w_prev: np.ndarray | None = None,
             tc_penalty: float = 0.0,
             tc_eps: float = 1e-6) -> np.ndarray:
    """Maximise ``w'mu - (lambda/2) w'Sigma w - tc_penalty * ||w - w_prev||_1``
    subject to the budget and box constraints.

    Solved as a dense convex programme with SLSQP.  When ``tc_penalty == 0``
    (the M7 baseline), ``w_prev`` is used only as a warm start so the optimiser
    is memoryless.  When ``tc_penalty > 0`` and ``w_prev`` is supplied, a smooth
    Huber-L1 penalty ``sum(sqrt((w - w_prev)^2 + tc_eps^2) - tc_eps)`` creates a
    Gârleanu-Pedersen no-trade region directly inside the objective.
    """
    n = len(mu)

    if long_only:
        lower, upper = 0.0, (cap if cap is not None else 1.0)
    else:
        # Budget-only variant: allow shorts but keep gross exposure finite.
        lower, upper = (-abs(cap) if cap is not None else -1.0,
                        abs(cap) if cap is not None else 1.0)

    use_tc = tc_penalty > 0.0 and w_prev is not None

    def negative_utility(w):
        val = -(w @ mu) + 0.5 * lam * (w @ sigma_bl @ w)
        if use_tc:
            diff = w - w_prev
            val += tc_penalty * float(np.sum(np.sqrt(diff * diff + tc_eps * tc_eps) - tc_eps))
        return val

    def gradient(w):
        g = -mu + lam * (sigma_bl @ w)
        if use_tc:
            diff = w - w_prev
            g = g + tc_penalty * (diff / np.sqrt(diff * diff + tc_eps * tc_eps))
        return g

    start = w_prev.copy() if w_prev is not None else np.full(n, 1.0 / n)
    start = np.clip(start, lower, upper)
    if start.sum() != 0:
        start = start / start.sum()

    result = optimize.minimize(
        negative_utility, start, jac=gradient, method="SLSQP",
        bounds=[(lower, upper)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0,
                      "jac": lambda w: np.ones(n)}],
        options={"maxiter": 300, "ftol": 1e-12},
    )

    w = result.x
    # SLSQP can leave microscopic constraint violations; clean them up.
    w = np.clip(w, lower, upper)
    return w / w.sum()


def ewma_covariance(excess: np.ndarray, span: int, horizon: int) -> np.ndarray:
    """Exponentially weighted covariance of daily returns, scaled to ``horizon``.

    ``excess`` is ``T x N`` with the most recent observation last.
    """
    t = excess.shape[0]
    alpha = 2.0 / (span + 1.0)
    weights = (1.0 - alpha) ** np.arange(t - 1, -1, -1)
    weights = weights / weights.sum()

    mean = weights @ excess
    centred = excess - mean
    cov_daily = (centred * weights[:, None]).T @ centred
    cov_daily = cov_daily / (1.0 - np.sum(weights ** 2))  # bias correction

    cov = cov_daily * horizon
    # Symmetrise and nudge onto the PSD cone against numerical drift.
    cov = 0.5 * (cov + cov.T)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    floor = max(1e-12, 1e-10 * float(eigenvalues.max()))
    eigenvalues = np.clip(eigenvalues, floor, None)
    return eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
