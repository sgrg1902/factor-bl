"""Modern AI forecasters for the publication-v2 benchmark.

Implements four distinct paradigms under the identical quarterly walk-forward
and embargoed train/validation protocol as ``src.forecaster``:

1. ``PatchITransformerForecaster`` (``"patch_itransformer"``)
   Channel-independent temporal patching (6 x 10-day patches -> d=16) plus a
   low-rank cross-asset self-attention bottleneck.  ~3.8e5 FLOPs/sample (~7.8x
   fewer FLOPs than the 60-step hidden=64 LSTM).

2. ``SystemOneDistForecaster`` (``"sys1_dist"``)
   Local lookahead-free System-One calibrated 7-bin distributional model.
   Maps multi-horizon state features in one parallel pass to calibrated bucket
   probabilities via cross-entropy + post-hoc temperature scaling on the
   embargoed validation split, outputting both expected return (Q) and native
   bucket variance (Omega) directly.

3. ``DecisionFocusedBLForecaster`` (``"df_bl"``)
   End-to-end differentiable Black-Litterman utility layer extending Butler &
   Kwon (2023) to structured pick matrices.  Backpropagates directly through
   the closed-form BL active tilt ``Delta w = (tau/lam) Sigma_t^-1 * mu_tilt``
   with a differentiable turnover penalty on training-split consecutive days.

4. ``Pre2000TSJEPAForecaster`` (``"ts_jepa"``)
   Self-supervised Joint-Embedding Predictive Architecture pretrained strictly
   on 1926-1999 daily returns (zero overlap with 2000-2024), then frozen with
   a quarterly ridge probe on top of its learned state embeddings.

Also includes ``ChronosAdapter`` (explicit opt-in only; refuses to download
weights >100 MB without user confirmation) and calibration metrics (ECE, Brier).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from torch import nn

from .features import Dataset, Standardiser, split_with_embargo
from .forecaster import TrainConfig


def _resolve_device(preferred: str = "auto") -> torch.device:
    if preferred == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preferred)


def multi_horizon_features(x: np.ndarray) -> np.ndarray:
    """Compact multi-horizon state features from ``(B, L, N)`` daily returns:
    1d, 5d, 21d, full-window cumulative returns, 21d realised volatility, and
    volatility-scaled 21d momentum (6 * N features total)."""
    r1 = x[:, -1, :]
    r5 = np.prod(1.0 + x[:, -5:, :], axis=1) - 1.0
    r21 = np.prod(1.0 + x[:, -21:, :], axis=1) - 1.0
    r60 = np.prod(1.0 + x, axis=1) - 1.0
    v21 = np.std(x[:, -21:, :], axis=1)
    mom_vol = r21 / (v21 + 1e-3)
    return np.concatenate([r1, r5, r21, r60, v21, mom_vol], axis=1).astype(np.float32)


# ------------------------------------ 1. PatchTST / iTransformer-lite (d=16)

class _PatchITransformerNet(nn.Module):
    """Channel-independent 10-day temporal patches + low-rank cross-asset
    self-attention bottleneck."""

    def __init__(self, n_assets: int, n_outputs: int, lookback: int = 60,
                 patch_len: int = 10, d_model: int = 16, n_heads: int = 2,
                 dropout: float = 0.25):
        super().__init__()
        self.n_assets = n_assets
        self.patch_len = patch_len
        self.n_patches = lookback // patch_len
        self.patch_proj = nn.Linear(patch_len, d_model)
        self.temporal_pool = nn.Linear(self.n_patches * d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.readout = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(n_assets * d_model, 16),
            nn.GELU(),
            nn.Linear(16, n_outputs),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, N) -> (B, N, n_patches, patch_len)
        b, l, n = x.shape
        x_t = x[:, -self.n_patches * self.patch_len:, :].transpose(1, 2)
        patches = x_t.reshape(b, n, self.n_patches, self.patch_len)
        h = self.patch_proj(patches).reshape(b, n, -1)
        h = self.norm1(self.temporal_pool(h))           # (B, N, d_model)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        h = self.norm2(h + attn_out)
        h = h + self.ffn(h)
        return self.readout(h.reshape(b, -1))


class PatchITransformerForecaster:
    """Seed-ensembled PatchTST/iTransformer-lite with Huber loss and early stopping."""

    def __init__(self, config: TrainConfig, d_model: int = 16, device: str = "auto"):
        self.config = config
        self.d_model = d_model
        self.device = _resolve_device(device)
        self.models: list[_PatchITransformerNet] = []
        self.scaler: Standardiser | None = None
        self.history: list[dict] = []

    def fit(self, data: Dataset) -> "PatchITransformerForecaster":
        cfg = self.config
        train, valid = split_with_embargo(data, cfg.validation_fraction, cfg.embargo)
        self.scaler = Standardiser().fit(train)

        xt = torch.from_numpy(self.scaler.transform_x(train.x)).to(self.device)
        yt = torch.from_numpy(self.scaler.transform_y(train.y)).to(self.device)
        xv = torch.from_numpy(self.scaler.transform_x(valid.x)).to(self.device)
        yv = torch.from_numpy(self.scaler.transform_y(valid.y)).to(self.device)

        loss_fn = nn.HuberLoss(delta=cfg.huber_delta)
        self.models, self.history = [], []

        for seed in cfg.seeds:
            torch.manual_seed(seed)
            model = _PatchITransformerNet(
                data.x.shape[-1], data.y.shape[-1], lookback=data.x.shape[1],
                d_model=self.d_model, dropout=max(cfg.dropout, 0.25),
            ).to(self.device)
            opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate,
                                    weight_decay=1e-2)
            best_loss, best_state, bad = np.inf, None, 0
            order = np.arange(len(train))
            rng = np.random.default_rng(seed)

            for epoch in range(cfg.max_epochs):
                model.train()
                rng.shuffle(order)
                for s in range(0, len(order), cfg.batch_size):
                    idx = order[s: s + cfg.batch_size]
                    opt.zero_grad()
                    loss = loss_fn(model(xt[idx]), yt[idx])
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()

                model.eval()
                with torch.no_grad():
                    vloss = float(loss_fn(model(xv), yv))
                if vloss < best_loss - 1e-6:
                    best_loss = vloss
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    bad = 0
                else:
                    bad += 1
                    if bad >= cfg.patience:
                        break

            if best_state is not None:
                model.load_state_dict(best_state)
            model.cpu().eval()
            self.models.append(model)
            self.history.append({"seed": seed, "val_loss": best_loss, "epochs": epoch + 1})
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        xs = torch.from_numpy(self.scaler.transform_x(x))
        with torch.no_grad():
            stacked = np.stack([m(xs).numpy() for m in self.models])
        return self.scaler.inverse_y(stacked.mean(axis=0))


# ------------------------------- 2. Local System-One 7-Bin Distributional Net

class SystemOneDistForecaster:
    """Calibrated 7-bin System-One distributional forecaster (seed-ensembled).

    Trained with cross-entropy over empirical quantile bins + post-hoc validation
    temperature scaling.  Exposes both ``predict(x)`` (bucket mean) and
    ``predict_with_variance(x)`` (native bucket mean and variance for BL Omega).
    """

    def __init__(self, config: TrainConfig, n_bins: int = 7, hidden: int = 16,
                 weight_decay: float = 1e-1, device: str = "auto"):
        self.config = config
        self.n_bins = n_bins
        self.hidden = hidden
        self.weight_decay = weight_decay
        self.device = _resolve_device(device)
        self.edges_: np.ndarray | None = None
        self.centers_: np.ndarray | None = None
        self.x_mean_: np.ndarray | None = None
        self.x_std_: np.ndarray | None = None
        self.models: list[nn.Module] = []
        self.temps: list[float] = []
        self.n_outputs_: int = 0

    def _fit_bins(self, y: np.ndarray) -> None:
        qs = np.linspace(0.0, 1.0, self.n_bins + 1)
        self.edges_ = np.quantile(y, qs, axis=0)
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

    def fit(self, data: Dataset) -> "SystemOneDistForecaster":
        cfg = self.config
        train, valid = split_with_embargo(data, cfg.validation_fraction, cfg.embargo)
        ft = multi_horizon_features(train.x)
        fv = multi_horizon_features(valid.x)

        self.x_mean_ = ft.mean(axis=0)
        self.x_std_ = np.where(ft.std(axis=0) > 1e-8, ft.std(axis=0), 1.0)
        xt = torch.from_numpy((ft - self.x_mean_) / self.x_std_).to(self.device)
        xv = torch.from_numpy((fv - self.x_mean_) / self.x_std_).to(self.device)

        self._fit_bins(train.y)
        yt = torch.from_numpy(self._digitize(train.y)).to(self.device)
        yv = torch.from_numpy(self._digitize(valid.y)).to(self.device)

        self.n_outputs_ = train.y.shape[1]
        loss_fn = nn.CrossEntropyLoss()
        self.models, self.temps = [], []

        for seed in cfg.seeds:
            torch.manual_seed(seed)
            model = nn.Sequential(
                nn.Linear(xt.shape[1], self.hidden),
                nn.LayerNorm(self.hidden),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(self.hidden, self.n_outputs_ * self.n_bins),
            ).to(self.device)
            opt = torch.optim.AdamW(model.parameters(), lr=5e-3,
                                    weight_decay=self.weight_decay)
            best_loss, best_state, bad = np.inf, None, 0
            rng = np.random.default_rng(seed)
            order = np.arange(len(xt))

            for _ in range(max(cfg.max_epochs, 50)):
                model.train()
                rng.shuffle(order)
                for s in range(0, len(order), cfg.batch_size):
                    idx = order[s: s + cfg.batch_size]
                    opt.zero_grad()
                    logits = model(xt[idx]).view(-1, self.n_outputs_, self.n_bins)
                    loss = loss_fn(logits.reshape(-1, self.n_bins), yt[idx].reshape(-1))
                    loss.backward()
                    opt.step()
                model.eval()
                with torch.no_grad():
                    vl = model(xv).view(-1, self.n_outputs_, self.n_bins)
                    vloss = float(loss_fn(vl.reshape(-1, self.n_bins), yv.reshape(-1)))
                if vloss < best_loss - 1e-5:
                    best_loss = vloss
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    bad = 0
                else:
                    bad += 1
                    if bad >= 8:
                        break

            if best_state is not None:
                model.load_state_dict(best_state)
            model.eval()

            with torch.no_grad():
                v_logits = model(xv).view(-1, self.n_outputs_, self.n_bins).reshape(-1, self.n_bins)
                yv_flat = yv.reshape(-1)
                best_t, best_nll = 1.0, np.inf
                for t in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0):
                    nll = float(loss_fn(v_logits / t, yv_flat))
                    if nll < best_nll:
                        best_nll, best_t = nll, t

            model.cpu().eval()
            self.models.append(model)
            self.temps.append(best_t)
        return self

    def predict_probs(self, x: np.ndarray) -> np.ndarray:
        f = ((multi_horizon_features(x) - self.x_mean_) / self.x_std_).astype(np.float32)
        xt = torch.from_numpy(f)
        probs_list = []
        with torch.no_grad():
            for m, t in zip(self.models, self.temps):
                logits = m(xt).view(-1, self.n_outputs_, self.n_bins) / t
                probs_list.append(torch.softmax(logits, dim=-1).numpy())
        return np.mean(probs_list, axis=0)  # (B, M, n_bins)

    def predict_with_variance(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        probs = self.predict_probs(x)
        centers = self.centers_.T[None, :, :]
        mean = np.sum(probs * centers, axis=-1)
        var = np.sum(probs * (centers - mean[:, :, None]) ** 2, axis=-1)
        return mean, var

    def predict(self, x: np.ndarray) -> np.ndarray:
        mean, _ = self.predict_with_variance(x)
        return mean


# ------------------------------------ 3. Decision-Focused Differentiable BL

class DecisionFocusedBLForecaster:
    """End-to-end differentiable Black-Litterman utility forecaster.

    Maps multi-horizon state features to view forecasts ``q_hat`` and trains
    directly against differentiable net-of-cost portfolio utility through the
    closed-form BL active weight map:

        Delta w_t = (tau / lam) * (Omega + tau * Sigma_y)^-1 * (q_hat_t - q_bar)

    evaluated chronologically over training sequences so consecutive-step L1
    turnover ``||Delta w_t - Delta w_{t-1}||_1`` is penalised end-to-end.
    A light Huber MSE anchor keeps predictions calibrated in return units.
    """

    def __init__(self, config: TrainConfig, hidden: int = 16, tau: float = 0.05,
                 lam: float = 2.5, cost_rate: float = 10e-4, mse_anchor: float = 0.10,
                 device: str = "auto"):
        self.config = config
        self.hidden = hidden
        self.tau = tau
        self.lam = lam
        self.cost_rate = cost_rate
        self.mse_anchor = mse_anchor
        self.device = _resolve_device(device)
        self.x_mean_: np.ndarray | None = None
        self.x_std_: np.ndarray | None = None
        self.y_mean_: np.ndarray | None = None
        self.y_std_: np.ndarray | None = None
        self.models: list[nn.Module] = []

    def fit(self, data: Dataset) -> "DecisionFocusedBLForecaster":
        cfg = self.config
        train, valid = split_with_embargo(data, cfg.validation_fraction, cfg.embargo)
        ft = multi_horizon_features(train.x)
        fv = multi_horizon_features(valid.x)

        self.x_mean_ = ft.mean(axis=0)
        self.x_std_ = np.where(ft.std(axis=0) > 1e-8, ft.std(axis=0), 1.0)
        self.y_mean_ = train.y.mean(axis=0)
        self.y_std_ = np.where(train.y.std(axis=0) > 1e-8, train.y.std(axis=0), 1.0)

        xt = torch.from_numpy(((ft - self.x_mean_) / self.x_std_).astype(np.float32)).to(self.device)
        xv = torch.from_numpy(((fv - self.x_mean_) / self.x_std_).astype(np.float32)).to(self.device)
        yt_raw = torch.from_numpy(train.y.astype(np.float32)).to(self.device)
        yv_raw = torch.from_numpy(valid.y.astype(np.float32)).to(self.device)
        y_mean_t = torch.from_numpy(self.y_mean_.astype(np.float32)).to(self.device)
        y_std_t = torch.from_numpy(self.y_std_.astype(np.float32)).to(self.device)

        # Training-split target covariance for closed-form BL tilt matrix M = (tau/lam)(Omega + tau Sigma_y)^-1
        cov_y = np.cov(train.y, rowvar=False)
        if cov_y.ndim == 0:
            cov_y = np.array([[float(cov_y)]])
        omega_diag = np.diag(np.maximum(np.diag(cov_y), 1e-8))
        reg = 1e-5 * float(np.trace(cov_y) / cov_y.shape[0]) * np.eye(cov_y.shape[0])
        bl_gain = (self.tau / self.lam) * np.linalg.inv(omega_diag + self.tau * cov_y + reg)
        bl_gain_t = torch.from_numpy(bl_gain.astype(np.float32)).to(self.device)

        n_out = train.y.shape[1]
        huber = nn.HuberLoss(delta=1.0)
        self.models = []

        def df_loss(q_scaled: torch.Tensor, y_raw: torch.Tensor) -> torch.Tensor:
            q_raw = q_scaled * y_std_t + y_mean_t
            q_active = q_raw - y_mean_t
            # Closed-form BL active tilt in view-portfolio space
            dw = q_active @ bl_gain_t.T                         # (T, M)
            # Differentiable turnover across chronological steps (every 5th day ~ weekly)
            gross = (dw * y_raw).sum(dim=1)
            if len(dw) > 5:
                turn = torch.abs(dw[5:] - dw[:-5]).sum(dim=1)
                net = gross[5:] - self.cost_rate * turn
            else:
                net = gross
            sharpe_proxy = net.mean() / (net.std(unbiased=False) + 1e-6)
            y_scaled = (y_raw - y_mean_t) / y_std_t
            return -sharpe_proxy + self.mse_anchor * huber(q_scaled, y_scaled)

        for seed in cfg.seeds:
            torch.manual_seed(seed)
            model = nn.Sequential(
                nn.Linear(xt.shape[1], self.hidden),
                nn.LayerNorm(self.hidden),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(self.hidden, n_out),
            ).to(self.device)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=5e-2)

            best_loss, best_state, bad = np.inf, None, 0
            # Chronological block mini-batches preserve consecutive turnover structure
            block_size = 256
            for _ in range(max(cfg.max_epochs, 50)):
                model.train()
                for s in range(0, len(xt), block_size):
                    e = min(s + block_size, len(xt))
                    if e - s < 20:
                        continue
                    opt.zero_grad()
                    loss = df_loss(model(xt[s:e]), yt_raw[s:e])
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()

                model.eval()
                with torch.no_grad():
                    vloss = float(df_loss(model(xv), yv_raw))
                if vloss < best_loss - 1e-5:
                    best_loss = vloss
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    bad = 0
                else:
                    bad += 1
                    if bad >= 8:
                        break

            if best_state is not None:
                model.load_state_dict(best_state)
            model.cpu().eval()
            self.models.append(model)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        f = ((multi_horizon_features(x) - self.x_mean_) / self.x_std_).astype(np.float32)
        xt = torch.from_numpy(f)
        with torch.no_grad():
            stacked = np.stack([m(xt).numpy() for m in self.models])
        return stacked.mean(axis=0) * self.y_std_ + self.y_mean_


# ------------------------------ 4. Pre-2000 Self-Supervised TS-JEPA + Probe

class _TSJEPAEncoder(nn.Module):
    """Lightweight temporal-convolutional encoder for 1926-1999 pretraining."""

    def __init__(self, n_assets: int, d_embed: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_assets, d_embed, kernel_size=5, stride=1, padding=2),
            nn.GELU(),
            nn.Conv1d(d_embed, d_embed, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.norm = nn.LayerNorm(d_embed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, N) -> (B, N, L)
        h = self.net(x.transpose(1, 2)).squeeze(-1)
        return self.norm(h)


def pretrain_ts_jepa(pre2000_returns: pd.DataFrame, save_path: Path,
                     lookback: int = 60, horizon: int = 5, d_embed: int = 32,
                     epochs: int = 25, seed: int = 0) -> dict:
    """Pretrain a TS-JEPA encoder strictly on pre-2000 returns (zero overlap
    with 2000-2024 design/evaluation samples) and save weights to ``save_path``."""
    assert pre2000_returns.index.max() < pd.Timestamp("2000-01-01"), (
        "Pretraining data must end strictly before 2000-01-01!"
    )
    if save_path.exists():
        return torch.load(save_path, map_location="cpu", weights_only=False)

    device = _resolve_device("auto")
    arr = pre2000_returns.to_numpy(dtype=np.float32)
    mu = arr.mean(axis=0)
    sd = np.where(arr.std(axis=0) > 1e-8, arr.std(axis=0), 1.0)
    arr_s = (arr - mu) / sd

    # Non-overlapping stride=5 context/target windows across 1926-1999 (~3,700 windows)
    ctxs, tgts = [], []
    for t in range(lookback, len(arr_s) - horizon, 5):
        ctxs.append(arr_s[t - lookback: t])
        tgts.append(arr_s[t: t + horizon])
    x_ctx = torch.from_numpy(np.stack(ctxs)).to(device)
    x_tgt = torch.from_numpy(np.stack(tgts)).to(device)

    torch.manual_seed(seed)
    n_assets = arr.shape[1]
    ctx_enc = _TSJEPAEncoder(n_assets, d_embed).to(device)
    tgt_enc = _TSJEPAEncoder(n_assets, d_embed).to(device)
    tgt_enc.load_state_dict(ctx_enc.state_dict())
    for p in tgt_enc.parameters():
        p.requires_grad_(False)

    predictor = nn.Sequential(
        nn.Linear(d_embed, d_embed),
        nn.GELU(),
        nn.Linear(d_embed, d_embed),
    ).to(device)

    opt = torch.optim.AdamW(
        list(ctx_enc.parameters()) + list(predictor.parameters()),
        lr=1e-3, weight_decay=1e-3,
    )
    rng = np.random.default_rng(seed)
    order = np.arange(len(x_ctx))
    ema = 0.99

    for _ in range(epochs):
        ctx_enc.train()
        predictor.train()
        rng.shuffle(order)
        for s in range(0, len(order), 128):
            idx = order[s: s + 128]
            opt.zero_grad()
            z_pred = predictor(ctx_enc(x_ctx[idx]))
            with torch.no_grad():
                z_tgt = tgt_enc(x_tgt[idx])
            # Cosine + variance-preserving VICReg-style regulariser to prevent collapse
            cos_loss = 1.0 - nn.functional.cosine_similarity(z_pred, z_tgt, dim=-1).mean()
            std_pen = torch.relu(1.0 - z_pred.std(dim=0)).mean()
            loss = cos_loss + 0.1 * std_pen
            loss.backward()
            opt.step()
            with torch.no_grad():
                for pc, pt in zip(ctx_enc.parameters(), tgt_enc.parameters()):
                    pt.data.mul_(ema).add_(pc.data, alpha=1.0 - ema)

    payload = {
        "n_assets": n_assets,
        "d_embed": d_embed,
        "mu": mu,
        "sd": sd,
        "state_dict": {k: v.detach().cpu() for k, v in ctx_enc.state_dict().items()},
        "cutoff_date": str(pre2000_returns.index.max().date()),
        "n_pretrain_days": int(len(arr)),
    }
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, save_path)
    return payload


class Pre2000TSJEPAForecaster:
    """Frozen pre-2000 TS-JEPA representation + quarterly Ridge probe."""

    def __init__(self, config: TrainConfig, checkpoint_path: Path,
                 alphas: tuple[float, ...] = (1e1, 1e2, 1e3, 1e4, 1e5)):
        self.config = config
        self.checkpoint_path = Path(checkpoint_path)
        self.alphas = alphas
        self.payload = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        self.encoder = _TSJEPAEncoder(self.payload["n_assets"], self.payload["d_embed"])
        self.encoder.load_state_dict(self.payload["state_dict"])
        self.encoder.eval()
        self.model: Ridge | None = None
        self.y_mean_: np.ndarray | None = None
        self.y_std_: np.ndarray | None = None
        self.f_mean_: np.ndarray | None = None
        self.f_std_: np.ndarray | None = None
        self.alpha_: float | None = None

    def _embed(self, x: np.ndarray) -> np.ndarray:
        xs = ((x - self.payload["mu"]) / self.payload["sd"]).astype(np.float32)
        with torch.no_grad():
            z = self.encoder(torch.from_numpy(xs)).numpy()
        mh = multi_horizon_features(x)
        return np.concatenate([z, mh], axis=1)

    def fit(self, data: Dataset) -> "Pre2000TSJEPAForecaster":
        cfg = self.config
        train, valid = split_with_embargo(data, cfg.validation_fraction, cfg.embargo)
        ft = self._embed(train.x)
        fv = self._embed(valid.x)
        self.f_mean_ = ft.mean(axis=0)
        self.f_std_ = np.where(ft.std(axis=0) > 1e-8, ft.std(axis=0), 1.0)
        self.y_mean_ = train.y.mean(axis=0)
        self.y_std_ = np.where(train.y.std(axis=0) > 1e-8, train.y.std(axis=0), 1.0)

        xt = (ft - self.f_mean_) / self.f_std_
        xv = (fv - self.f_mean_) / self.f_std_
        yt = (train.y - self.y_mean_) / self.y_std_
        yv = (valid.y - self.y_mean_) / self.y_std_

        best = (np.inf, None, None)
        for alpha in self.alphas:
            m = Ridge(alpha=alpha, fit_intercept=True).fit(xt, yt)
            err = float(np.mean((m.predict(xv) - yv) ** 2))
            if err < best[0]:
                best = (err, alpha, m)
        _, self.alpha_, self.model = best
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        f = (self._embed(x) - self.f_mean_) / self.f_std_
        return self.model.predict(f) * self.y_std_ + self.y_mean_


# ------------------------------ 5. Calibration metrics & Chronos guard stub

def calibration_metrics(probs: np.ndarray, targets: np.ndarray,
                        edges: np.ndarray) -> dict[str, float]:
    """Expected Calibration Error (ECE) and multiclass Brier score for
    discrete-bucket distributional predictions ``probs`` of shape ``(T, M, B)``."""
    t_len, m_dim, n_bins = probs.shape
    true_idx = np.zeros((t_len, m_dim), dtype=np.int64)
    for m in range(m_dim):
        true_idx[:, m] = np.clip(np.digitize(targets[:, m], edges[1:-1, m]), 0, n_bins - 1)
    one_hot = np.eye(n_bins)[true_idx]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=-1)))

    conf = probs.max(axis=-1).ravel()
    pred = probs.argmax(axis=-1).ravel()
    correct = (pred == true_idx.ravel()).astype(float)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, 11)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf >= lo) & (conf < hi if hi < 1.0 else conf <= hi)
        if mask.any():
            ece += float(mask.mean()) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return {"ece": ece, "brier": brier}


class ChronosOptInGuard:
    """Zero-shot Time-Series Foundation Model adapter (Chronos-Bolt-Small, ~190 MB).

    Does not auto-download model weights >100 MB unless ``allow_download=True``
    is passed explicitly by the user.
    """

    def __init__(self, model_id: str = "amazon/chronos-bolt-small",
                 allow_download: bool = False):
        if not allow_download:
            raise RuntimeError(
                f"{model_id} requires downloading ~190 MB of weights. "
                "Re-run with allow_download=True after confirming download permission."
            )
        self.model_id = model_id
