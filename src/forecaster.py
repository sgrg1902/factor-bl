"""Forecasters: LSTM, GRU and a ridge benchmark.

All three present the same interface -- fit on a ``Dataset``, predict for a
``Dataset`` -- so the backtest is blind to which one it is using.  The ridge
model is not decoration: it is the control that tells us whether anything the
networks do requires depth at all.

Every model standardises with statistics taken from its own training split
only (see ``features.Standardiser``), trains with early stopping on an
embargoed validation tail, and is refit from scratch at each quarter end.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from sklearn.linear_model import Ridge
from torch import nn

from .features import Dataset, Standardiser, split_with_embargo

torch.set_num_threads(max(1, torch.get_num_threads()))


@dataclass
class TrainConfig:
    """Everything the training loop needs; frozen before evaluation opens."""

    hidden: int = 64
    dropout: float = 0.2
    lookback: int = 60
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    max_epochs: int = 40
    patience: int = 6
    validation_fraction: float = 0.2
    embargo: int = 5
    seeds: tuple[int, ...] = (0, 1, 2)
    huber_delta: float = 1.0
    device: str = "cpu"


class _RecurrentNet(nn.Module):
    """One recurrent layer and a linear head.

    Deliberately small.  The question under test is where the views point, not
    how large a network can be made, and a small model keeps 64 quarterly
    refits across several specifications inside a sane compute budget.
    """

    def __init__(self, n_inputs: int, n_outputs: int, hidden: int,
                 dropout: float, kind: str):
        super().__init__()
        cell = {"lstm": nn.LSTM, "gru": nn.GRU}[kind]
        self.rnn = cell(input_size=n_inputs, hidden_size=hidden, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, n_outputs)

    def forward(self, x):
        output, _ = self.rnn(x)
        return self.head(self.dropout(output[:, -1, :]))


class RecurrentForecaster:
    """Seed-ensembled LSTM or GRU trained with early stopping."""

    def __init__(self, kind: str, config: TrainConfig):
        assert kind in {"lstm", "gru"}
        self.kind = kind
        self.config = config
        self.models: list[_RecurrentNet] = []
        self.scaler: Standardiser | None = None
        self.history: list[dict] = []

    def fit(self, data: Dataset) -> "RecurrentForecaster":
        cfg = self.config
        train, valid = split_with_embargo(data, cfg.validation_fraction, cfg.embargo)
        if len(train) < 50 or len(valid) < 10:
            raise ValueError(f"Too few samples to train: {len(train)}/{len(valid)}")

        dev = torch.device(cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu")
        # Scale using the training split only -- never the validation tail.
        self.scaler = Standardiser().fit(train)
        xt = torch.from_numpy(self.scaler.transform_x(train.x)).to(dev)
        yt = torch.from_numpy(self.scaler.transform_y(train.y)).to(dev)
        xv = torch.from_numpy(self.scaler.transform_x(valid.x)).to(dev)
        yv = torch.from_numpy(self.scaler.transform_y(valid.y)).to(dev)

        loss_fn = nn.HuberLoss(delta=cfg.huber_delta)
        self.models, self.history = [], []

        for seed in cfg.seeds:
            torch.manual_seed(seed)
            if dev.type == "cuda":
                torch.cuda.manual_seed_all(seed)
            model = _RecurrentNet(data.x.shape[-1], data.y.shape[-1],
                                  cfg.hidden, cfg.dropout, self.kind).to(dev)
            optimiser = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate,
                                         weight_decay=cfg.weight_decay)

            best_loss, best_state, bad_epochs = np.inf, None, 0
            order = np.arange(len(train))
            generator = np.random.default_rng(seed)

            for epoch in range(cfg.max_epochs):
                model.train()
                generator.shuffle(order)
                for start in range(0, len(order), cfg.batch_size):
                    idx = order[start: start + cfg.batch_size]
                    optimiser.zero_grad()
                    loss = loss_fn(model(xt[idx]), yt[idx])
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimiser.step()

                model.eval()
                with torch.no_grad():
                    val_loss = float(loss_fn(model(xv), yv))

                if val_loss < best_loss - 1e-6:
                    best_loss = val_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    bad_epochs = 0
                else:
                    bad_epochs += 1
                    if bad_epochs >= cfg.patience:
                        break

            if best_state is not None:
                model.load_state_dict(best_state)
            model.cpu().eval()
            self.models.append(model)
            self.history.append({"seed": seed, "val_loss": best_loss, "epochs": epoch + 1})

        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Average the seed ensemble, in the original return units."""
        xs = torch.from_numpy(self.scaler.transform_x(x))
        with torch.no_grad():
            stacked = np.stack([m(xs).numpy() for m in self.models])
        return self.scaler.inverse_y(stacked.mean(axis=0))

    def validation_loss(self) -> float:
        return float(np.mean([h["val_loss"] for h in self.history]))


class RidgeForecaster:
    """Flattened-window ridge regression; the non-deep control.

    Uses the identical input tensor, flattened, and the identical train/
    validation/embargo protocol, so a comparison against the networks isolates
    model class rather than data handling.
    """

    def __init__(self, config: TrainConfig,
                 alphas: tuple[float, ...] = (1e1, 1e2, 1e3, 1e4, 1e5)):
        self.config = config
        self.alphas = alphas
        self.model: Ridge | None = None
        self.scaler: Standardiser | None = None
        self.alpha_: float | None = None

    def fit(self, data: Dataset) -> "RidgeForecaster":
        cfg = self.config
        train, valid = split_with_embargo(data, cfg.validation_fraction, cfg.embargo)
        self.scaler = Standardiser().fit(train)

        xt = self.scaler.transform_x(train.x).reshape(len(train), -1)
        yt = self.scaler.transform_y(train.y)
        xv = self.scaler.transform_x(valid.x).reshape(len(valid), -1)
        yv = self.scaler.transform_y(valid.y)

        best = (np.inf, None, None)
        for alpha in self.alphas:
            model = Ridge(alpha=alpha, fit_intercept=True).fit(xt, yt)
            error = float(np.mean((model.predict(xv) - yv) ** 2))
            if error < best[0]:
                best = (error, alpha, model)
        _, self.alpha_, self.model = best
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        flat = self.scaler.transform_x(x).reshape(len(x), -1)
        return self.scaler.inverse_y(self.model.predict(flat))


class ZeroForecaster:
    """Predicts zero excess return everywhere.

    The natural null for out-of-sample R-squared on returns, and the benchmark
    the Clark-West test is run against.
    """

    def __init__(self, n_outputs: int):
        self.n_outputs = n_outputs

    def fit(self, data: Dataset) -> "ZeroForecaster":
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.zeros((len(x), self.n_outputs), dtype=np.float64)


def build_forecaster(name: str, config: TrainConfig, n_outputs: int, **kwargs):
    """Factory so the backtest can name a model in configuration alone."""
    if name in {"lstm", "gru"}:
        return RecurrentForecaster(name, config)
    if name == "ridge":
        return RidgeForecaster(config)
    if name == "zero":
        return ZeroForecaster(n_outputs)
    from .modern_forecasters import (DecisionFocusedBLForecaster,
                                     PatchITransformerForecaster,
                                     Pre2000TSJEPAForecaster,
                                     SystemOneDistForecaster)
    if name == "patch_itransformer":
        return PatchITransformerForecaster(config, **kwargs)
    if name == "sys1_dist":
        return SystemOneDistForecaster(config, **kwargs)
    if name == "df_bl":
        return DecisionFocusedBLForecaster(config, **kwargs)
    if name == "ts_jepa":
        return Pre2000TSJEPAForecaster(config, **kwargs)
    raise ValueError(f"Unknown forecaster {name!r}")
