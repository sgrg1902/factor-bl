"""Transmission-layer & System-One calibration diagnostic sweep.

Tests the root causes identified in the post-M7 audit without modifying any
frozen M7 modules in ``src/``:

  0. M7 baseline      : exact reproduction of M7 (Omega = tau * MSE, raw Q,
                        F1..F3, memoryless SLSQP, 10 bp one-way cost).
  1. Fix tau-Omega    : drop the spurious ``tau`` multiplier in OmegaEstimator
                        (Omega = MSE instead of tau * MSE) so prior scale tau
                        does not cancel out of the BL posterior.
  2. + Center on P*Pi : express views as demeaned active surprises around the
                        dynamic EWMA prior, Q = P*Pi + (q_raw - trailing_mean).
  3. + Drop Factor 1  : remove the long-only market eigenmode (F1) and use
                        dollar-neutral cross-sectional spreads (F2..FK) for
                        factor-view cells (B, C) and factor-projected cell D.
  4. + Cost hurdle QP : add a smooth L1 turnover penalty -kappa * ||w - w_prev||_1
                        (kappa = cost_rate) inside the convex utility objective
                        for both live cells and their neutral-view controls.
  5. + Slope shrink   : scale demeaned view surprises by strictly causal trailing
                        attenuation slope (clipped to [0, 1]) alongside fixes 1-4.
  6. Zero-cost check  : M7 baseline vs. fixed pipeline at cost_bp = 0 to isolate
                        gross alpha vs. transaction-cost drag.
  7. System-One head  : local 7-bin calibrated distributional forecaster trained
                        with proper scoring rule (cross-entropy + validation
                        temperature scaling) outputting native (Q_active, Omega)
                        directly from the predicted bucket distribution.

Usage:
    python diagnostic_sweep.py --models ridge
    python diagnostic_sweep.py --models ridge,lstm
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import optimize
from torch import nn

from src.backtest import (BacktestParams, build_bases, generate_forecasts,
                          quarter_ends, rebalance_dates)
from src.black_litterman import (ewma_covariance, equilibrium_prior,
                                 neutral_views, posterior)
from src.data_loader import DataStore, Panel
from src.evaluation import (PERIODS_PER_YEAR, annualised, bootstrap_delta_ir,
                            clark_west, forecast_diagnostics,
                            information_ratio, out_of_sample_r2, value_added)
from src.factors import FactorBasis, basis_transfer
from src.features import Standardiser, build_sequences, split_with_embargo
from src.forecaster import TrainConfig
from src.views import CELL_SPEC, prior_view_variance

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "results" / "cache"
TABLES = ROOT / "results" / "tables"

SAMPLE_START, EVAL_START, SAMPLE_END = "2000-01-03", "2010-01-04", "2024-12-31"


# ------------------------------------------------------------------ optimiser

def optimise_with_tc(mu: np.ndarray,
                     sigma_bl: np.ndarray,
                     lam: float,
                     cap: float | None = 0.25,
                     long_only: bool = True,
                     w_prev: np.ndarray | None = None,
                     tc_penalty: float = 0.0,
                     eps: float = 1e-6) -> np.ndarray:
    """Mean-variance optimiser with optional smooth L1 turnover cost hurdle.

    Maximises  w'mu - (lambda/2) w'Sigma_BL w - tc_penalty * sum(sqrt((w-w_prev)^2 + eps^2) - eps)
    subject to sum(w) = 1 and box bounds.  When ``tc_penalty == 0`` this is
    identical to ``src.black_litterman.optimise``.
    """
    n = len(mu)
    if long_only:
        lower, upper = 0.0, (cap if cap is not None else 1.0)
    else:
        lower, upper = (-abs(cap) if cap is not None else -1.0,
                        abs(cap) if cap is not None else 1.0)

    start = w_prev.copy() if w_prev is not None else np.full(n, 1.0 / n)
    start = np.clip(start, lower, upper)
    if start.sum() != 0:
        start = start / start.sum()

    use_tc = tc_penalty > 0.0 and w_prev is not None

    def obj(w: np.ndarray) -> float:
        val = -(w @ mu) + 0.5 * lam * (w @ sigma_bl @ w)
        if use_tc:
            diff = w - w_prev
            val += tc_penalty * float(np.sum(np.sqrt(diff * diff + eps * eps) - eps))
        return val

    def grad(w: np.ndarray) -> np.ndarray:
        g = -mu + lam * (sigma_bl @ w)
        if use_tc:
            diff = w - w_prev
            g = g + tc_penalty * (diff / np.sqrt(diff * diff + eps * eps))
        return g

    res = optimize.minimize(
        obj, start, jac=grad, method="SLSQP",
        bounds=[(lower, upper)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0,
                      "jac": lambda w: np.ones(n)}],
        options={"maxiter": 300, "ftol": 1e-12},
    )
    w = np.clip(res.x, lower, upper)
    return w / w.sum()


# ----------------------------------------------------------- basis utilities

def _basis_for(date: pd.Timestamp, bases: dict[pd.Timestamp, FactorBasis]) -> FactorBasis:
    keys = [d for d in sorted(bases) if d <= date]
    if not keys:
        raise KeyError(f"No factor basis at {date}")
    return bases[keys[-1]]


def drop_f1_orthogonal_basis(basis: FactorBasis) -> FactorBasis:
    """Keep factors 2..K and project each row orthogonal to ones (dollar-neutral),
    preserving unit L1 gross exposure."""
    raw = basis.loadings[1:].copy()
    raw = raw - raw.mean(axis=1, keepdims=True)
    norms = np.abs(raw).sum(axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    loadings = raw / norms
    return FactorBasis(
        date=basis.date,
        loadings=loadings,
        standardised=basis.standardised[1:].copy(),
        sigma=basis.sigma.copy(),
        eigenvalues=basis.eigenvalues[1:].copy(),
        names=list(basis.names),
    )


class FlexOmegaEstimator:
    """Omega estimator supporting both M7 (tau * MSE) and fixed (1.0 * MSE)."""

    def __init__(self, k: int, omega_scale: float, window: int = 52,
                 minimum: int = 26, floor: float = 1e-10):
        self.k = k
        self.omega_scale = omega_scale
        self.window = window
        self.minimum = minimum
        self.floor = floor
        self.errors: deque[np.ndarray] = deque(maxlen=window)
        self.basis: FactorBasis | None = None

    def rebase(self, new_basis: FactorBasis) -> None:
        if self.basis is not None and self.errors:
            transfer = basis_transfer(new_basis, self.basis)
            self.errors = deque((transfer @ e for e in self.errors),
                                maxlen=self.window)
        self.basis = new_basis

    def add(self, error: np.ndarray) -> None:
        self.errors.append(np.asarray(error, dtype=float))

    def value(self, fallback: np.ndarray) -> np.ndarray:
        if len(self.errors) < self.minimum:
            return np.maximum(self.omega_scale * np.asarray(fallback, dtype=float), self.floor)
        stacked = np.vstack(self.errors)
        mse = np.mean(stacked ** 2, axis=0)
        return np.maximum(self.omega_scale * mse, self.floor)


@dataclass
class SweepConfig:
    name: str
    fix_tau_omega: bool = False       # Omega = 1.0 * MSE instead of tau * MSE
    center_on_pi: bool = False        # Q = P*Pi + (q_raw - trailing_mean)
    drop_f1: bool = False             # Use dollar-neutral F2..FK only
    tc_hurdle_mult: float = 0.0       # Multiplier on cost_rate inside QP objective
    slope_shrink: bool = False        # Shrink active surprise by causal trailing OLS slope
    cost_bp: float = 10.0             # Realised one-way transaction cost in bps
    omega_override_scale: float = 1.0 # Extra multiplier on Omega (1.0 = unscaled)


def run_diagnostic_cell(
    cell: str,
    panel: Panel,
    bases: dict[pd.Timestamp, FactorBasis],
    asset_fc: pd.DataFrame | None,
    factor_fc: pd.DataFrame | None,
    params: BacktestParams,
    cfg: SweepConfig,
    start: pd.Timestamp,
    end: pd.Timestamp,
    neutral: bool = False,
    omega_override: dict | None = None,
    native_omega_asset: pd.DataFrame | None = None,
    native_omega_factor: pd.DataFrame | None = None,
):
    """Run one cell (or its like-for-like neutral control) under ``cfg``."""
    spec = CELL_SPEC[cell]
    calendar = panel.excess.index
    n_assets = panel.n_assets

    active_bases = (
        {d: drop_f1_orthogonal_basis(b) for d, b in bases.items()}
        if cfg.drop_f1 else bases
    )

    if spec["target"] == "asset":
        source = asset_fc
        native_om_src = native_omega_asset
    else:
        source = factor_fc.iloc[:, 1:] if cfg.drop_f1 else factor_fc
        native_om_src = (
            native_omega_factor.iloc[:, 1:]
            if (native_omega_factor is not None and cfg.drop_f1)
            else native_omega_factor
        )

    dates = source.index[(source.index >= start) & (source.index <= end)]
    k_views = active_bases[sorted(active_bases)[0]].k if spec["structure"] == "factor" else n_assets
    omega_scale = (1.0 if cfg.fix_tau_omega else params.tau) * cfg.omega_override_scale
    omega_est = FlexOmegaEstimator(k_views, omega_scale, params.omega_window, params.omega_minimum)

    # Strictly causal rolling history of (q_raw, realised_truth) for centering and slope shrinkage
    q_hist: deque[np.ndarray] = deque(maxlen=104)
    pair_hist: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=104)
    pending: list[tuple[pd.Timestamp, np.ndarray, np.ndarray, FactorBasis]] = []

    current_basis: FactorBasis | None = None
    w_prev = panel.weights.loc[dates[0]].to_numpy()
    cost_rate = cfg.cost_bp / 1e4
    tc_pen = cfg.tc_hurdle_mult * cost_rate

    rows, diag_rows, omega_path = [], [], {}

    for date in dates:
        basis = _basis_for(date, active_bases)
        if spec["structure"] == "factor" and (current_basis is None or basis.date != current_basis.date):
            omega_est.rebase(basis)
        current_basis = basis

        block = panel.excess.loc[:date].tail(params.cov_window).to_numpy()
        sigma = ewma_covariance(block, params.cov_span, params.horizon)
        w_mkt = panel.weights.loc[date].to_numpy()
        pi = equilibrium_prior(sigma, w_mkt, params.lam)

        p = np.eye(n_assets) if spec["structure"] == "asset" else basis.loadings
        q_neutral = neutral_views(p, pi)

        raw = source.loc[date].to_numpy(dtype=float)
        if cell == "A":
            q_raw = raw
        elif cell == "B":
            q_raw = raw
        elif cell == "C":
            q_raw = basis.loadings @ raw
        elif cell == "D":
            q_raw = basis.pseudo_inverse() @ raw
        else:
            raise ValueError(cell)

        if neutral:
            q = q_neutral
        else:
            if cfg.center_on_pi:
                # Strictly causal trailing mean of raw forecasts up to t-1
                q_mean = np.mean(np.vstack(q_hist), axis=0) if len(q_hist) >= 12 else np.zeros_like(q_raw)
                active_signal = q_raw - q_mean
                if cfg.slope_shrink and len(pair_hist) >= 26:
                    qs = np.vstack([a for a, _ in pair_hist])
                    ys = np.vstack([b for _, b in pair_hist])
                    # Pooled scalar attenuation slope across the view vector (low variance)
                    qf, yf = qs.ravel(), ys.ravel()
                    var_q = float(np.var(qf))
                    if var_q > 1e-14:
                        slope = float(np.cov(qf, yf, ddof=0)[0, 1] / var_q)
                        slope = float(np.clip(slope, 0.0, 1.0))
                    else:
                        slope = 0.0
                    active_signal = slope * active_signal
                q = q_neutral + active_signal
            else:
                q = q_raw

        if omega_override is not None and date in omega_override:
            omega = np.asarray(omega_override[date], dtype=float)
        elif native_om_src is not None and cell in ("A", "B"):
            # Native System-One bucket variance directly as Omega
            om_raw = native_om_src.loc[date].to_numpy(dtype=float)
            omega = np.maximum(cfg.omega_override_scale * om_raw, 1e-10)
        elif native_om_src is not None and cell == "C":
            om_raw = native_om_src.loc[date].to_numpy(dtype=float)
            omega = np.maximum(cfg.omega_override_scale * np.einsum("kn,n,kn->k", p, om_raw, p), 1e-10)
        elif native_om_src is not None and cell == "D":
            om_raw = native_om_src.loc[date].to_numpy(dtype=float)
            pinv = basis.pseudo_inverse()
            diag_var = np.einsum("nk,k,nk->n", pinv, om_raw, pinv)
            omega = np.maximum(cfg.omega_override_scale * diag_var, 1e-10)
        else:
            omega = omega_est.value(prior_view_variance(p, sigma))

        omega_path[date] = omega.copy()

        res = posterior(pi, sigma, params.tau, p, q, omega)
        w_target = optimise_with_tc(
            res.mu, res.sigma_bl, params.lam,
            cap=params.cap, long_only=params.long_only,
            w_prev=w_prev, tc_penalty=tc_pen,
        )

        turnover = float(np.abs(w_target - w_prev).sum())
        cost = cost_rate * turnover

        pos = calendar.get_loc(date)
        future = panel.returns.iloc[pos + 1: pos + 1 + params.horizon]
        if len(future) < params.horizon:
            break
        growth = (1.0 + future).prod().to_numpy()
        gross = float(w_target @ growth - 1.0)

        rows.append({"date": date, "gross": gross, "net": gross - cost,
                     "cost": cost, "turnover": turnover})
        diag_rows.append({"date": date, "effective_dof": res.effective_dof,
                          "active_share": float(np.abs(w_target - w_mkt).sum() / 2)})

        drifted = w_target * growth
        w_prev = drifted / drifted.sum()

        # Record raw forecast for causal centering (available at date t, before t+1)
        q_hist.append(q_raw.copy())
        pending.append((date, np.asarray(q, dtype=float), np.asarray(q_raw, dtype=float), basis))
        still_pending = []
        for d0, q0, qraw0, basis0 in pending:
            pos0 = calendar.get_loc(d0)
            if pos0 + params.horizon > pos:
                still_pending.append((d0, q0, qraw0, basis0))
                continue
            future0 = panel.excess.iloc[pos0 + 1: pos0 + 1 + params.horizon]
            if spec["structure"] == "factor":
                truth = (1.0 + basis0.returns(future0)).prod().to_numpy() - 1.0
            else:
                truth = (1.0 + future0).prod().to_numpy() - 1.0
            omega_est.add(q0 - truth)
            pair_hist.append((qraw0, truth))
        pending = still_pending

    frame = pd.DataFrame(rows).set_index("date")
    diag = pd.DataFrame(diag_rows).set_index("date")
    return frame, diag, omega_path


# ----------------------------------------- local System-One 7-bin forecaster

def _multi_horizon_features(x: np.ndarray) -> np.ndarray:
    """Compact multi-horizon state features from (B, 60, N) daily returns:
    1d, 5d, 21d, 60d cumulative returns + 21d realized volatility per asset.
    Reduces 1,800 noisy lags to 5 * N = 150 economically meaningful features."""
    r1 = x[:, -1, :]
    r5 = np.prod(1.0 + x[:, -5:, :], axis=1) - 1.0
    r21 = np.prod(1.0 + x[:, -21:, :], axis=1) - 1.0
    r60 = np.prod(1.0 + x, axis=1) - 1.0
    v21 = np.std(x[:, -21:, :], axis=1)
    return np.concatenate([r1, r5, r21, r60, v21], axis=1).astype(np.float32)


class SystemOneBucketForecaster:
    """Local lookahead-free System-One style calibrated 7-bin distributional model.

    Maps multi-horizon state features in one parallel forward pass to calibrated
    7-bucket return probabilities per target (trained with cross-entropy + L2
    weight decay + post-hoc validation temperature scaling on the embargoed split).
    Outputs both the expected return (bucket mean) and native epistemic+aleatoric
    bucket variance directly for Black-Litterman (Q, Omega).
    """

    def __init__(self, n_bins: int = 7, weight_decay: float = 1e-1,
                 max_epochs: int = 60, lr: float = 5e-3, seed: int = 0):
        self.n_bins = n_bins
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.lr = lr
        self.seed = seed
        self.edges_: np.ndarray | None = None
        self.centers_: np.ndarray | None = None
        self.x_mean_: np.ndarray | None = None
        self.x_std_: np.ndarray | None = None
        self.model_: nn.Module | None = None
        self.temperature_: float = 1.0
        self.n_outputs_: int = 0

    def _fit_bins(self, y: np.ndarray) -> None:
        # Quantile-based bin edges per target column on training split only
        qs = np.linspace(0.0, 1.0, self.n_bins + 1)
        self.edges_ = np.quantile(y, qs, axis=0)  # (B+1, M)
        # Representative return value per bin = empirical conditional mean in bin
        centers = np.zeros((self.n_bins, y.shape[1]), dtype=np.float32)
        for m in range(y.shape[1]):
            idx = np.clip(np.digitize(y[:, m], self.edges_[1:-1, m]), 0, self.n_bins - 1)
            for b in range(self.n_bins):
                vals = y[idx == b, m]
                centers[b, m] = float(vals.mean()) if len(vals) else float(y[:, m].mean())
        self.centers_ = centers

    def _digitize(self, y: np.ndarray) -> np.ndarray:
        out = np.zeros(y.shape, dtype=np.int64)
        for m in range(y.shape[1]):
            out[:, m] = np.clip(np.digitize(y[:, m], self.edges_[1:-1, m]), 0, self.n_bins - 1)
        return out

    def fit(self, data) -> "SystemOneBucketForecaster":
        train, valid = split_with_embargo(data, 0.2, 5)
        ft = _multi_horizon_features(train.x)
        fv = _multi_horizon_features(valid.x)

        self.x_mean_ = ft.mean(axis=0)
        self.x_std_ = np.where(ft.std(axis=0) > 1e-8, ft.std(axis=0), 1.0)
        xt = torch.from_numpy((ft - self.x_mean_) / self.x_std_)
        xv = torch.from_numpy((fv - self.x_mean_) / self.x_std_)

        self._fit_bins(train.y)
        yt = torch.from_numpy(self._digitize(train.y))
        yv = torch.from_numpy(self._digitize(valid.y))

        self.n_outputs_ = train.y.shape[1]
        torch.manual_seed(self.seed)
        # Low-rank bottleneck linear-softmax head (prevents overfitting on ~400 weekly obs)
        d_in = xt.shape[1]
        self.model_ = nn.Sequential(
            nn.Linear(d_in, 16),
            nn.LayerNorm(16),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(16, self.n_outputs_ * self.n_bins),
        )
        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr,
                                weight_decay=self.weight_decay)
        loss_fn = nn.CrossEntropyLoss()

        best_loss, best_state, bad = np.inf, None, 0
        rng = np.random.default_rng(self.seed)
        order = np.arange(len(xt))

        for _ in range(self.max_epochs):
            self.model_.train()
            rng.shuffle(order)
            for s in range(0, len(order), 64):
                idx = order[s:s + 64]
                opt.zero_grad()
                logits = self.model_(xt[idx]).view(-1, self.n_outputs_, self.n_bins)
                loss = loss_fn(logits.reshape(-1, self.n_bins), yt[idx].reshape(-1))
                loss.backward()
                opt.step()
            self.model_.eval()
            with torch.no_grad():
                v_logits = self.model_(xv).view(-1, self.n_outputs_, self.n_bins)
                v_loss = float(loss_fn(v_logits.reshape(-1, self.n_bins), yv.reshape(-1)))
            if v_loss < best_loss - 1e-5:
                best_loss = v_loss
                best_state = {k: v.clone() for k, v in self.model_.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= 8:
                    break

        if best_state is not None:
            self.model_.load_state_dict(best_state)
        self.model_.eval()

        # Post-hoc temperature scaling on embargoed validation split (proper calibration)
        with torch.no_grad():
            v_logits = self.model_(xv).view(-1, self.n_outputs_, self.n_bins).reshape(-1, self.n_bins)
            yv_flat = yv.reshape(-1)
            best_t, best_nll = 1.0, np.inf
            for t in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0):
                nll = float(loss_fn(v_logits / t, yv_flat))
                if nll < best_nll:
                    best_nll, best_t = nll, t
            self.temperature_ = best_t
        return self

    def predict_dist(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean, variance) arrays of shape (batch, n_outputs)."""
        f = (_multi_horizon_features(x) - self.x_mean_) / self.x_std_
        xt = torch.from_numpy(f.astype(np.float32))
        self.model_.eval()
        with torch.no_grad():
            logits = self.model_(xt).view(-1, self.n_outputs_, self.n_bins) / self.temperature_
            probs = torch.softmax(logits, dim=-1).numpy()  # (B, M, n_bins)
        centers = self.centers_.T[None, :, :]              # (1, M, n_bins)
        mean = np.sum(probs * centers, axis=-1)
        var = np.sum(probs * (centers - mean[:, :, None]) ** 2, axis=-1)
        return mean, var


def generate_sys1_forecasts(panel: Panel, bases: dict[pd.Timestamp, FactorBasis],
                            target: str, params: BacktestParams,
                            rebalances: pd.DatetimeIndex, train_years: int = 10):
    """Walk-forward quarterly fit of SystemOneBucketForecaster returning mean + native variance."""
    path = CACHE / f"fc_sys1_dist_{target}_u30_k3.pkl"
    if path.exists():
        print(f"  cache hit {path.name}", flush=True)
        return pd.read_pickle(path)

    t0 = time.time()
    calendar = panel.excess.index
    retrain_dates = sorted(bases)
    fc_rows, var_rows, rl_rows = {}, {}, {}

    for i, train_date in enumerate(retrain_dates):
        basis = bases[train_date]
        upper = retrain_dates[i + 1] if i + 1 < len(retrain_dates) else calendar[-1]
        due = rebalances[(rebalances > train_date) & (rebalances <= upper)]
        if len(due) == 0:
            continue
        block = panel.excess.loc[:train_date].tail(train_years * 252)
        if len(block) < 3 * 252:
            continue
        target_frame = block if target == "asset" else basis.returns(block)
        data = build_sequences(block, target_frame, params.lookback, params.horizon)
        if len(data) < 200:
            continue

        model = SystemOneBucketForecaster(seed=0).fit(data)
        cols = [f"F{j+1}" for j in range(basis.k)] if target == "factor" else list(panel.excess.columns)

        for date in due:
            window = panel.excess.loc[:date].tail(params.lookback)
            if len(window) < params.lookback:
                continue
            x = window.to_numpy(dtype=np.float32)[None, :, :]
            mean, var = model.predict_dist(x)
            fc_rows[date] = pd.Series(mean[0], index=cols)
            var_rows[date] = pd.Series(var[0], index=cols)

            pos = calendar.get_loc(date)
            if pos + params.horizon < len(calendar):
                future = panel.excess.iloc[pos + 1: pos + 1 + params.horizon]
                truth = ((1.0 + future).prod().to_numpy() - 1.0 if target == "asset"
                         else (1.0 + basis.returns(future)).prod().to_numpy() - 1.0)
            else:
                truth = np.full(len(cols), np.nan)
            rl_rows[date] = pd.Series(truth, index=cols)

    out = {
        "forecast": pd.DataFrame(fc_rows).T.sort_index(),
        "variance": pd.DataFrame(var_rows).T.sort_index(),
        "realised": pd.DataFrame(rl_rows).T.sort_index(),
        "elapsed_s": time.time() - t0,
    }
    pd.to_pickle(out, path)
    print(f"  sys1_dist/{target} trained in {out['elapsed_s']:.1f} s", flush=True)
    return out


# ---------------------------------------------------------------------- main

def get_cached(panel, bases, model, target, params, config, rebalances):
    path = CACHE / f"fc_{model}_{target}_u30_k3.pkl"
    if path.exists():
        print(f"  cache hit {path.name}", flush=True)
        return pd.read_pickle(path)
    t0 = time.time()
    out = generate_forecasts(panel, bases, model, target, params, config,
                             rebalances, progress=False)
    out["elapsed_s"] = time.time() - t0
    pd.to_pickle(out, path)
    print(f"  {model}/{target} trained in {out['elapsed_s']:.1f} s", flush=True)
    return out


def evaluate_sweep_config(
    model_name: str,
    cfg: SweepConfig,
    panel: Panel,
    bases: dict[pd.Timestamp, FactorBasis],
    asset_fc: pd.DataFrame,
    factor_fc: pd.DataFrame,
    params: BacktestParams,
    native_om_a: pd.DataFrame | None = None,
    native_om_f: pd.DataFrame | None = None,
):
    start, end = pd.Timestamp(EVAL_START), pd.Timestamp(SAMPLE_END)
    added, cell_rows = {}, []
    for cell in ("A", "B", "C", "D"):
        spec = CELL_SPEC[cell]
        a = asset_fc if spec["target"] == "asset" else None
        f = factor_fc if spec["target"] == "factor" else None
        live_f, live_d, om_path = run_diagnostic_cell(
            cell, panel, bases, a, f, params, cfg, start, end,
            neutral=False, native_omega_asset=native_om_a, native_omega_factor=native_om_f,
        )
        ctrl_f, _, _ = run_diagnostic_cell(
            cell, panel, bases, a, f, params, cfg, start, end,
            neutral=True, omega_override=om_path,
        )
        va = value_added(live_f["net"], ctrl_f["net"])
        added[cell] = va
        s_live = annualised(live_f["net"])
        s_ctrl = annualised(ctrl_f["net"])
        cell_rows.append({
            "model": model_name,
            "stage": cfg.name,
            "cell": cell,
            "net_sharpe": s_live["sharpe"],
            "ctrl_sharpe": s_ctrl["sharpe"],
            "ir_va": information_ratio(va),
            "va_mean_bps_yr": float(va.mean() * PERIODS_PER_YEAR * 1e4),
            "turnover": float(live_f["turnover"].mean()),
            "cost_bps_yr": float(live_f["cost"].mean() * PERIODS_PER_YEAR * 1e4),
            "eff_dof": float(live_d["effective_dof"].mean()),
            "active_share": float(live_d["active_share"].mean()),
        })
    boot = bootstrap_delta_ir(added["A"], added["B"], n_boot=2000, seed=0)
    head = {
        "model": model_name,
        "stage": cfg.name,
        "delta_ir_B_minus_A": boot["delta_ir"],
        "ci_low": boot["ci_low"],
        "ci_high": boot["ci_high"],
        "p_value": boot["p_value"],
        "ir_va_A": cell_rows[0]["ir_va"],
        "ir_va_B": cell_rows[1]["ir_va"],
        "sharpe_A": cell_rows[0]["net_sharpe"],
        "sharpe_B": cell_rows[1]["net_sharpe"],
        "ctrl_sharpe_B": cell_rows[1]["ctrl_sharpe"],
        "turn_A": cell_rows[0]["turnover"],
        "turn_B": cell_rows[1]["turnover"],
        "dof_A": cell_rows[0]["eff_dof"],
        "dof_B": cell_rows[1]["eff_dof"],
    }
    return cell_rows, head


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="ridge,sys1_dist",
                        help="Comma-separated: ridge,gru,lstm,sys1_dist")
    args = parser.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    CACHE.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    store = DataStore(RAW, SAMPLE_START, SAMPLE_END)
    panel = store.panel(30)
    params = BacktestParams()
    config = TrainConfig()

    cal = panel.excess.index
    retrain = quarter_ends(cal, pd.Timestamp("2008-12-01"), pd.Timestamp(SAMPLE_END))
    bases = build_bases(panel, retrain, 3, params.factor_window)
    rebalances = rebalance_dates(cal, pd.Timestamp("2009-01-05"),
                                 pd.Timestamp(SAMPLE_END), params.horizon)

    stages = [
        SweepConfig("0_M7_baseline"),
        SweepConfig("1_fix_tau_omega", fix_tau_omega=True),
        SweepConfig("2_plus_center_pi", fix_tau_omega=True, center_on_pi=True),
        SweepConfig("3_plus_drop_f1", fix_tau_omega=True, center_on_pi=True, drop_f1=True),
        SweepConfig("4_plus_tc_hurdle", fix_tau_omega=True, center_on_pi=True, drop_f1=True, tc_hurdle_mult=1.0),
        SweepConfig("5_plus_slope_shrink", fix_tau_omega=True, center_on_pi=True, drop_f1=True, tc_hurdle_mult=1.0, slope_shrink=True),
        SweepConfig("6a_M7_zero_cost", cost_bp=0.0),
        SweepConfig("6b_fixed_zero_cost", fix_tau_omega=True, center_on_pi=True, drop_f1=True, tc_hurdle_mult=0.0, slope_shrink=True, cost_bp=0.0),
    ]

    all_cells, all_heads = [], []
    for model_name in models:
        print(f"\n================ {model_name.upper()} ================", flush=True)
        if model_name == "sys1_dist":
            a_out = generate_sys1_forecasts(panel, bases, "asset", params, rebalances)
            f_out = generate_sys1_forecasts(panel, bases, "factor", params, rebalances)
            # Forecast quality readout
            for lbl, out in (("asset", a_out), ("factor", f_out)):
                r2 = 100 * out_of_sample_r2(out["forecast"], out["realised"])
                cw = clark_west(out["forecast"], out["realised"])
                dg = forecast_diagnostics(out["forecast"], out["realised"])
                print(f"  sys1_dist {lbl}: R2={r2:+.3f}% CW_t={cw['statistic']:.2f} "
                      f"(p={cw['p_value']:.4f}) IC={dg['ic']:.4f} slope={dg['slope']:.3f}", flush=True)

            # Run System-One native Omega stages (centered + drop F1 + TC hurdle)
            sys1_stages = [
                SweepConfig("7a_sys1_native_omega", fix_tau_omega=True, center_on_pi=True, drop_f1=False, tc_hurdle_mult=0.0),
                SweepConfig("7b_sys1_native_dropF1_tc", fix_tau_omega=True, center_on_pi=True, drop_f1=True, tc_hurdle_mult=1.0),
                SweepConfig("7c_sys1_native_dropF1_tc_shrink", fix_tau_omega=True, center_on_pi=True, drop_f1=True, tc_hurdle_mult=1.0, slope_shrink=True),
                SweepConfig("7d_sys1_native_zero_cost", fix_tau_omega=True, center_on_pi=True, drop_f1=True, tc_hurdle_mult=0.0, slope_shrink=True, cost_bp=0.0),
            ]
            for sc in sys1_stages:
                c_rows, head = evaluate_sweep_config(
                    model_name, sc, panel, bases, a_out["forecast"], f_out["forecast"],
                    params, native_om_a=a_out["variance"], native_om_f=f_out["variance"],
                )
                all_cells.extend(c_rows)
                all_heads.append(head)
                print(f"  {sc.name:32s} | Shp A={head['sharpe_A']:.3f} B={head['sharpe_B']:.3f} "
                      f"(ctrl={head['ctrl_sharpe_B']:.3f}) | IR(VA) A={head['ir_va_A']:+.3f} "
                      f"B={head['ir_va_B']:+.3f} | dIR={head['delta_ir_B_minus_A']:+.3f} "
                      f"(p={head['p_value']:.3f}) | turn A={head['turn_A']:.3f} B={head['turn_B']:.3f} "
                      f"| dof B={head['dof_B']:.2f}", flush=True)
        else:
            a_out = get_cached(panel, bases, model_name, "asset", params, config, rebalances)
            f_out = get_cached(panel, bases, model_name, "factor", params, config, rebalances)
            for sc in stages:
                c_rows, head = evaluate_sweep_config(
                    model_name, sc, panel, bases, a_out["forecast"], f_out["forecast"], params
                )
                all_cells.extend(c_rows)
                all_heads.append(head)
                print(f"  {sc.name:22s} | Shp A={head['sharpe_A']:.3f} B={head['sharpe_B']:.3f} "
                      f"(ctrl={head['ctrl_sharpe_B']:.3f}) | IR(VA) A={head['ir_va_A']:+.3f} "
                      f"B={head['ir_va_B']:+.3f} | dIR={head['delta_ir_B_minus_A']:+.3f} "
                      f"(p={head['p_value']:.3f}) | turn A={head['turn_A']:.3f} B={head['turn_B']:.3f} "
                      f"| dof A={head['dof_A']:.2f} B={head['dof_B']:.2f}", flush=True)

    df_cells = pd.DataFrame(all_cells)
    df_heads = pd.DataFrame(all_heads)
    df_cells.to_csv(TABLES / "diag_transmission_cells.csv", index=False)
    df_heads.to_csv(TABLES / "diag_transmission_summary.csv", index=False)
    print("\nSaved diagnostic tables to results/tables/diag_transmission_*.csv", flush=True)


if __name__ == "__main__":
    main()
