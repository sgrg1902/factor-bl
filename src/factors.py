"""Statistical factor portfolios: estimation, alignment and bookkeeping.

Three decisions in this module were forced by the M5 reviews and are therefore
documented in full.

1. **Correlation, not covariance.**  The M5 text said the eigen-decomposition
   was performed on the correlation matrix while the notebook decomposed the
   covariance matrix.  The peer reviewers were right to flag it.  We settle on
   the *correlation* matrix, because the Marchenko-Pastur edge we use to choose
   ``K`` is the null distribution for the eigenvalues of a correlation matrix
   of independent series, and applying it to a covariance spectrum is simply
   the wrong yardstick.  An eigenvector of the correlation matrix lives in
   standardised-return space, so to obtain a portfolio over *raw* returns we
   rescale by the inverse of each industry's volatility before normalising.

2. **How the first factor row is scaled.**  A reviewer noted that calling every
   row "dollar-neutral with unit L1 norm" cannot be right, since the leading
   eigenvector has loadings of a single sign.  Both statements cannot hold at
   once.  We keep unit L1 norm for every row, which makes each row a portfolio
   of comparable gross size, and we drop the dollar-neutral claim: factor 1 is
   a long-only market row whose weights sum to roughly one, while factors 2..K
   are close to dollar-neutral as a consequence of their orthogonality to it,
   not by construction.  ``row_exposures`` reports the net sum of every row so
   the report can state this from measurement.

3. **Alignment across quarters.**  Eigenvectors are only defined up to sign and,
   when eigenvalues are close, up to rotation within the spanned subspace.  Left
   alone, the "factor 2 return series" a network is trained on is not the same
   object from one quarter to the next.  Factor 1 is sign-anchored; factors
   2..K are rotated onto the previous quarter's basis by orthogonal Procrustes,
   which preserves the subspace and therefore the set of available bets while
   making the individual coordinates stable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def mp_upper_edge(n_assets: int, n_obs: int) -> float:
    """Upper edge of the Marchenko-Pastur spectrum for a correlation matrix.

    Eigenvalues of the correlation matrix of ``n_assets`` independent series
    observed ``n_obs`` times lie below ``(1 + sqrt(n/T))^2`` asymptotically.
    Eigenvalues above the edge are evidence of genuine common structure.
    """
    return float((1.0 + np.sqrt(n_assets / n_obs)) ** 2)


def count_factors_above_edge(returns: pd.DataFrame) -> tuple[int, np.ndarray, float]:
    """Number of correlation eigenvalues clearing the noise edge."""
    corr = np.corrcoef(returns.to_numpy(), rowvar=False)
    eigenvalues = np.sort(np.linalg.eigvalsh(corr))[::-1]
    edge = mp_upper_edge(returns.shape[1], returns.shape[0])
    return int((eigenvalues > edge).sum()), eigenvalues, edge


def _standardised_eigenvectors(block: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Top ``k`` eigenvectors of the correlation matrix of ``block``.

    Returns ``(vectors, eigenvalues, sigma)`` where ``vectors`` is ``k x n`` in
    standardised space and ``sigma`` holds the per-column standard deviations
    needed to map back to raw returns.
    """
    sigma = block.std(axis=0, ddof=1)
    sigma = np.where(sigma > 0, sigma, 1.0)
    standardised = (block - block.mean(axis=0)) / sigma
    corr = np.cov(standardised, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(corr)
    order = np.argsort(eigenvalues)[::-1][:k]
    return eigenvectors[:, order].T, eigenvalues[order], sigma


def _procrustes(current: np.ndarray, previous: np.ndarray) -> np.ndarray:
    """Rotate ``current`` (k x n, orthonormal rows) onto ``previous``.

    Solves ``min_R ||R current - previous||`` over orthogonal ``R``, which is
    the orthogonal Procrustes problem; the solution is ``R = U V'`` from the SVD
    of ``previous current'``.  The rotated rows span exactly the same subspace.
    """
    u, _, vt = np.linalg.svd(previous @ current.T)
    return (u @ vt) @ current


@dataclass
class FactorBasis:
    """The factor portfolios in force for one quarter."""

    date: pd.Timestamp           # estimation date (quarter end)
    loadings: np.ndarray         # K x N, rows are portfolios over raw returns, unit L1
    standardised: np.ndarray     # K x N, orthonormal rows in standardised space
    sigma: np.ndarray            # N, per-industry volatility used for the mapping
    eigenvalues: np.ndarray      # K, correlation eigenvalues
    names: list[str]

    @property
    def k(self) -> int:
        return self.loadings.shape[0]

    def returns(self, asset_returns: pd.DataFrame) -> pd.DataFrame:
        """Project asset returns onto this quarter's factor portfolios."""
        values = asset_returns.to_numpy() @ self.loadings.T
        cols = [f"F{i + 1}" for i in range(self.k)]
        return pd.DataFrame(values, index=asset_returns.index, columns=cols)

    def row_exposures(self) -> np.ndarray:
        """Net (signed) sum of each row -- 1 for a fully invested long row,
        0 for a dollar-neutral one.  Reported rather than assumed."""
        return self.loadings.sum(axis=1)

    def pseudo_inverse(self) -> np.ndarray:
        """``P^+ = P'(PP')^-1``: maps factor views back onto asset views."""
        p = self.loadings
        return p.T @ np.linalg.inv(p @ p.T)


class FactorEstimator:
    """Builds quarterly factor bases and keeps them aligned through time."""

    def __init__(self, k: int, window: int = 504):
        self.k = k
        self.window = window
        self._previous: np.ndarray | None = None

    def reset(self) -> None:
        self._previous = None

    def estimate(self, excess: pd.DataFrame, as_of: pd.Timestamp) -> FactorBasis:
        """Estimate the basis from the ``window`` days ending at ``as_of``.

        Only data up to and including ``as_of`` is touched.
        """
        block = excess.loc[:as_of].tail(self.window)
        if len(block) < self.window:
            raise ValueError(f"Only {len(block)} days available at {as_of}, need {self.window}")

        vectors, eigenvalues, sigma = _standardised_eigenvectors(block.to_numpy(), self.k)

        # Factor 1: fix the sign so the market mode always points long.
        if vectors[0].sum() < 0:
            vectors[0] = -vectors[0]

        # Factors 2..K: rotate onto the previous quarter's basis.
        if self._previous is not None and self.k > 1:
            rotated = _procrustes(vectors[1:], self._previous[1:])
            vectors = np.vstack([vectors[0], rotated])
        self._previous = vectors.copy()

        # Map standardised eigenvectors to portfolios over raw returns, then
        # normalise each row to unit gross exposure.
        raw = vectors / sigma
        loadings = raw / np.abs(raw).sum(axis=1, keepdims=True)

        return FactorBasis(date=pd.Timestamp(as_of), loadings=loadings,
                           standardised=vectors, sigma=sigma,
                           eigenvalues=eigenvalues, names=list(excess.columns))


def basis_transfer(new: FactorBasis, old: FactorBasis) -> np.ndarray:
    """Map factor quantities expressed in ``old``'s basis into ``new``'s.

    Needed because the rolling window of forecast errors that feeds Omega spans
    up to a year and therefore several quarterly bases.  For a return vector
    lying in the factor subspace, ``g_new = T g_old`` with the matrix below.
    """
    return new.loadings @ np.linalg.pinv(old.loadings)


def alignment_diagnostics(bases: list[FactorBasis]) -> pd.DataFrame:
    """Quarter-to-quarter absolute cosine between consecutive factor rows.

    A value near one means the factor a network was trained on last quarter is
    the same object this quarter.  This is the table that justifies the
    alignment rule.
    """
    rows = []
    for prev, curr in zip(bases[:-1], bases[1:]):
        for i in range(curr.k):
            a, b = prev.standardised[i], curr.standardised[i]
            cosine = abs(float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))
            rows.append({"date": curr.date, "factor": i + 1, "abs_cosine": cosine})
    return pd.DataFrame(rows)
