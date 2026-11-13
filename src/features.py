"""Supervised samples for the forecasters.

Both arms see the *same* input tensor: a rolling 60-day window of the full
cross-section of industry excess returns.  Only the target differs -- the next
five-day cumulative excess return of each industry, or of each factor
portfolio.  Giving both networks identical inputs is what lets the 2x2 design
attribute a difference to the target or the view structure rather than to one
arm quietly seeing more data, which was the first reviewer's concern.

Two leakage controls live here:

* The target at ``t`` spans ``t+1 .. t+5``, so the last usable input date in a
  training block is five days before the block ends.
* Because targets overlap, a sample immediately before the validation split
  shares days with it.  ``embargo`` drops that overlap.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Dataset:
    """Model-ready arrays with the dates each sample was formed on."""

    x: np.ndarray            # (samples, lookback, n_assets)
    y: np.ndarray            # (samples, n_targets)
    dates: pd.DatetimeIndex  # the date the input window ends on

    def __len__(self) -> int:
        return len(self.dates)

    def subset(self, mask: np.ndarray) -> "Dataset":
        return Dataset(self.x[mask], self.y[mask], self.dates[mask])


def forward_returns(returns: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Cumulative return over the ``horizon`` days *after* each date.

    The value stamped at ``t`` is realised over ``t+1 .. t+horizon``, so it is
    strictly future information relative to ``t`` and must never be used as an
    input at ``t``.
    """
    growth = (1.0 + returns).rolling(horizon).apply(np.prod, raw=True) - 1.0
    return growth.shift(-horizon)


def build_sequences(inputs: pd.DataFrame,
                    targets: pd.DataFrame,
                    lookback: int,
                    horizon: int) -> Dataset:
    """Stack rolling windows of ``inputs`` against forward ``targets``."""
    y_all = forward_returns(targets, horizon)
    common = inputs.index.intersection(y_all.index)
    inputs, y_all = inputs.loc[common], y_all.loc[common]

    x_values = inputs.to_numpy(dtype=np.float32)
    y_values = y_all.to_numpy(dtype=np.float32)

    xs, ys, dates = [], [], []
    for end in range(lookback - 1, len(common)):
        target = y_values[end]
        if np.isnan(target).any():      # not enough future days left
            continue
        window = x_values[end - lookback + 1: end + 1]
        if np.isnan(window).any():
            continue
        xs.append(window)
        ys.append(target)
        dates.append(common[end])

    if not xs:
        return Dataset(np.empty((0, lookback, inputs.shape[1]), dtype=np.float32),
                       np.empty((0, targets.shape[1]), dtype=np.float32),
                       pd.DatetimeIndex([]))

    return Dataset(np.stack(xs), np.stack(ys), pd.DatetimeIndex(dates))


def split_with_embargo(data: Dataset,
                       validation_fraction: float,
                       embargo: int) -> tuple[Dataset, Dataset]:
    """Chronological train/validation split with an embargo between them.

    The final ``validation_fraction`` of samples is held out.  The ``embargo``
    samples immediately preceding it are dropped from training, because their
    five-day targets overlap the validation window.
    """
    n = len(data)
    n_val = max(1, int(round(n * validation_fraction)))
    cut = n - n_val
    train_end = max(0, cut - embargo)
    train_mask = np.zeros(n, dtype=bool)
    train_mask[:train_end] = True
    val_mask = np.zeros(n, dtype=bool)
    val_mask[cut:] = True
    return data.subset(train_mask), data.subset(val_mask)


class Standardiser:
    """Mean/scale normaliser **fitted on training data only**.

    The M5 peer review found the ridge benchmark scaling the whole block before
    the inner split, which lets the validation fold influence the training
    scale.  This class exists so that cannot happen: ``fit`` is only ever
    called on a training subset, and ``transform`` is applied to everything.
    """

    def __init__(self) -> None:
        self.x_mean = self.x_scale = None
        self.y_mean = self.y_scale = None

    def fit(self, data: Dataset) -> "Standardiser":
        flat = data.x.reshape(-1, data.x.shape[-1])
        self.x_mean = flat.mean(axis=0)
        self.x_scale = flat.std(axis=0, ddof=0)
        self.x_scale = np.where(self.x_scale > 1e-12, self.x_scale, 1.0)

        self.y_mean = data.y.mean(axis=0)
        self.y_scale = data.y.std(axis=0, ddof=0)
        self.y_scale = np.where(self.y_scale > 1e-12, self.y_scale, 1.0)
        return self

    def transform_x(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.x_mean) / self.x_scale).astype(np.float32)

    def transform_y(self, y: np.ndarray) -> np.ndarray:
        return ((y - self.y_mean) / self.y_scale).astype(np.float32)

    def inverse_y(self, y: np.ndarray) -> np.ndarray:
        return y * self.y_scale + self.y_mean
