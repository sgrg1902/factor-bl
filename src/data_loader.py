"""Loading and assembly of every input series the study uses.

All data is free and public:

* Kenneth R. French Data Library -- daily value-weighted industry portfolio
  returns, plus the monthly "Number of Firms in Portfolios" and "Average Firm
  Size" tables that we multiply together to recover each industry's
  capitalisation.
* FRED series DTB3 -- the 3-month Treasury bill discount rate, converted to a
  bond-equivalent yield and then to a daily rate.

Nothing in this module looks ahead.  The capitalisation weight used at the
close of day ``t`` is the start-of-month capitalisation drifted forward with
realised returns up to and including day ``t``, which is information an
investor genuinely holds at that moment.
"""

from __future__ import annotations

import hashlib
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# File names exactly as the French library publishes them.
FRENCH_FILES = {
    "ind30_daily": "30_Industry_Portfolios_daily_CSV.zip",
    "ind30_monthly": "30_Industry_Portfolios_CSV.zip",
    "ind49_daily": "49_Industry_Portfolios_daily_CSV.zip",
    "ind49_monthly": "49_Industry_Portfolios_CSV.zip",
    "ff_daily": "F-F_Research_Data_Factors_daily_CSV.zip",
    "ff5_daily": "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
    "mom_daily": "F-F_Momentum_Factor_daily_CSV.zip",
    "sbm25_daily": "25_Portfolios_5x5_Daily_CSV.zip",
}

# French uses these sentinels for "no data"; they must never reach the maths.
FRENCH_MISSING = [-99.99, -999.0]


def file_digest(path: Path) -> str:
    """SHA-256 of a raw input file, recorded in the design-freeze manifest."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_french(path: Path) -> dict[str, pd.DataFrame]:
    """Split a French CSV zip into its separate tables.

    A single French file holds several stacked tables (value-weighted returns,
    equal-weighted returns, number of firms, average firm size, ...), each
    introduced by a title line and a header line beginning with a comma.  The
    parser walks the file, detects those boundaries and returns one frame per
    table, indexed by date and in the file's own units (percent for returns).
    """
    with zipfile.ZipFile(path) as archive:
        name = next(n for n in archive.namelist() if n.lower().endswith(".csv"))
        lines = archive.read(name).decode("latin-1").splitlines()

    data_row = re.compile(r"^\s*\d{4,8}\s*,")
    tables: dict[str, pd.DataFrame] = {}
    title, i = None, 0

    while i < len(lines):
        line = lines[i]
        # A header line starts with "," and is immediately followed by data.
        if line.startswith(",") and i + 1 < len(lines) and data_row.match(lines[i + 1]):
            header = [h.strip() for h in line.split(",")[1:]]
            rows, j = [], i + 1
            while j < len(lines) and data_row.match(lines[j]):
                rows.append([p.strip() for p in lines[j].split(",")][: len(header) + 1])
                j += 1
            frame = pd.DataFrame(rows, columns=["date"] + header)
            key = title or f"table_{len(tables)}"
            if key in tables:  # repeated titles are suffixed rather than lost
                key = f"{key} ({len(tables)})"
            tables[key] = frame
            title, i = None, j
            continue
        stripped = line.strip()
        if stripped and not stripped[0].isdigit() and not stripped.startswith("Copyright"):
            title = stripped
        i += 1

    parsed: dict[str, pd.DataFrame] = {}
    for key, frame in tables.items():
        dates = frame["date"].str.strip()
        width = len(dates.iloc[0])
        fmt = {8: "%Y%m%d", 6: "%Y%m", 4: "%Y"}[width]
        index = pd.to_datetime(dates, format=fmt)
        if width == 6:  # monthly tables are stamped at month end
            index = index + pd.offsets.MonthEnd(0)
        values = frame.drop(columns="date").apply(pd.to_numeric, errors="coerce")
        values = values.mask(values.isin(FRENCH_MISSING))
        values.index = pd.DatetimeIndex(index, name="date")
        parsed[key] = values
    return parsed


def _pick(tables: dict[str, pd.DataFrame], *needles: str) -> pd.DataFrame:
    """Return the first table whose title contains all of ``needles``."""
    for key, frame in tables.items():
        low = key.lower()
        if all(n.lower() in low for n in needles):
            return frame
    raise KeyError(f"No French table matching {needles}; have {list(tables)}")


def daily_cap_weights(returns: pd.DataFrame,
                      n_firms: pd.DataFrame,
                      avg_size: pd.DataFrame) -> pd.DataFrame:
    """Point-in-time capitalisation weights at each day's close.

    Capitalisation at the start of a month is ``number of firms x average firm
    size``.  Within the month it is drifted forward with each industry's own
    realised daily return, so the weight at the close of day ``t`` uses only
    information available at that close.
    """
    months = returns.index.to_period("M")

    start_cap = (n_firms * avg_size)
    start_cap.index = start_cap.index.to_period("M")
    start_cap = start_cap.reindex(months)
    start_cap.index = returns.index

    # Cumulative within-month growth, restarting at each month boundary.
    growth = (1.0 + returns).groupby(months).cumprod()
    cap_close = start_cap * growth
    weights = cap_close.div(cap_close.sum(axis=1), axis=0)
    return weights


@dataclass
class Panel:
    """One industry universe: excess returns, market weights and metadata."""

    returns: pd.DataFrame      # total daily returns, decimal
    excess: pd.DataFrame       # daily returns less the daily risk-free rate
    weights: pd.DataFrame      # point-in-time capitalisation weights
    names: list[str]

    @property
    def n_assets(self) -> int:
        return self.excess.shape[1]


class DataStore:
    """Reads the raw files once and serves the panels the pipeline needs."""

    def __init__(self, raw_dir: str | Path, start: str, end: str):
        self.raw = Path(raw_dir)
        self.start, self.end = start, end
        self._french: dict[str, dict[str, pd.DataFrame]] = {}
        self._rf: pd.Series | None = None

    # ---------------------------------------------------------------- inputs

    def french(self, key: str) -> dict[str, pd.DataFrame]:
        if key not in self._french:
            path = self.raw / FRENCH_FILES[key]
            if not path.exists():
                raise FileNotFoundError(f"Missing raw input {path}")
            self._french[key] = read_french(path)
        return self._french[key]

    def risk_free_daily(self, calendar: pd.DatetimeIndex) -> pd.Series:
        """Daily risk-free rate from the 3-month bill.

        DTB3 is quoted as a discount rate on a 360-day basis.  We convert to a
        bond-equivalent yield and then de-annualise over 252 trading days.
        """
        if self._rf is None:
            path = self.raw / "FRED_DTB3.csv"
            if not path.exists():
                raise FileNotFoundError(f"Missing raw input {path}")
            raw = pd.read_csv(path, index_col=0, parse_dates=True, na_values=".")
            series = raw.iloc[:, 0].dropna() / 100.0
            bey = 365.0 * series / (360.0 - 91.0 * series)
            self._rf = (1.0 + bey) ** (1.0 / 252.0) - 1.0
        rf = self._rf.reindex(calendar, method="ffill")
        if rf.isna().any():
            rf = rf.bfill()
        return rf

    # ---------------------------------------------------------------- panels

    def panel(self, n: int) -> Panel:
        """Assemble the ``n``-industry panel over the configured sample."""
        daily = self.french(f"ind{n}_daily")
        monthly = self.french(f"ind{n}_monthly")

        returns = _pick(daily, "Average Value Weighted Returns", "Daily") / 100.0
        returns = returns.loc[self.start:self.end].dropna(how="all")
        # Industries with no constituents in a month are NaN; carry zero so the
        # covariance is defined, and let the weight go to zero instead.
        returns = returns.fillna(0.0)

        n_firms = _pick(monthly, "Number of Firms")
        avg_size = _pick(monthly, "Average Firm Size")
        common = returns.columns
        weights = daily_cap_weights(returns, n_firms[common], avg_size[common])
        weights = weights.loc[returns.index].ffill()

        rf = self.risk_free_daily(returns.index)
        excess = returns.sub(rf, axis=0)

        return Panel(returns=returns, excess=excess, weights=weights,
                     names=list(returns.columns))

    def pre2000_returns(self, n: int = 30, cutoff: str = "1999-12-31") -> pd.DataFrame:
        """Strictly pre-2000 daily returns (decimal) for lookahead-free
        self-supervised pretraining (e.g. 1926-1999 TS-JEPA)."""
        daily = self.french(f"ind{n}_daily")
        returns = _pick(daily, "Average Value Weighted Returns", "Daily") / 100.0
        returns = returns.loc[:cutoff].dropna(how="all").fillna(0.0)
        return returns

    def economic_factors(self, include_mkt: bool = False) -> pd.DataFrame:
        """Daily Fama-French 5-factor spreads (SMB, HML, RMW, CMA) + Momentum (Mom)
        in decimal units over [self.start, self.end]."""
        ff5 = next(iter(self.french("ff5_daily").values())) / 100.0
        mom = next(iter(self.french("mom_daily").values())) / 100.0
        cols = [c for c in ("SMB", "HML", "RMW", "CMA") if c in ff5.columns]
        if include_mkt:
            mkt_col = next(c for c in ff5.columns if c.replace("-", "").lower().startswith("mkt"))
            cols = [mkt_col] + cols
        mom_col = mom.columns[0]
        joined = ff5[cols].join(mom[[mom_col]].rename(columns={mom_col: "Mom"}), how="inner")
        return joined.loc[self.start:self.end].dropna()

    def panel_size_bm25(self) -> Panel:
        """25 Size x Book-to-Market daily value-weighted portfolios for universe
        generalisation testing (with drifted equal-initialised benchmark weights)."""
        daily = self.french("sbm25_daily")
        returns = _pick(daily, "Average Value Weighted Returns", "Daily") / 100.0
        returns = returns.loc[self.start:self.end].dropna(how="all").fillna(0.0)
        rf = self.risk_free_daily(returns.index)
        excess = returns.sub(rf, axis=0)
        # Monthly-rebalanced equal-weight benchmark drifted daily within each month
        months = returns.index.to_period("M")
        growth = (1.0 + returns).groupby(months).cumprod()
        weights = growth.div(growth.sum(axis=1), axis=0)
        return Panel(returns=returns, excess=excess, weights=weights,
                     names=list(returns.columns))

    def market_factor(self) -> pd.Series:
        """Daily excess market return from the Fama-French factor file.

        Used only to validate the capitalisation weights we construct; it is
        never an input to the strategy.
        """
        tables = self.french("ff_daily")
        frame = next(iter(tables.values()))
        col = next(c for c in frame.columns if c.replace("-", "").replace(" ", "").lower().startswith("mkt"))
        return frame[col].loc[self.start:self.end] / 100.0

    def manifest(self) -> dict[str, str]:
        """SHA-256 of every raw input actually present, for the freeze file."""
        out = {}
        for name in list(FRENCH_FILES.values()) + ["FRED_DTB3.csv"]:
            path = self.raw / name
            if path.exists():
                out[name] = file_digest(path)
        return out


def validate_weights(panel: Panel, market_excess: pd.Series) -> dict[str, float]:
    """Compare our constructed cap-weighted market against the published one.

    Returns the correlation and the annualised tracking error.  The M2 report
    claimed 0.9997 and 0.45% a year; this recomputes both rather than quoting.
    """
    ours = (panel.excess * panel.weights).sum(axis=1)
    both = pd.concat([ours.rename("ours"), market_excess.rename("ff")], axis=1).dropna()
    diff = both["ours"] - both["ff"]
    return {
        "n_days": int(len(both)),
        "correlation": float(both["ours"].corr(both["ff"])),
        "tracking_error_annual": float(diff.std(ddof=1) * np.sqrt(252)),
        "mean_abs_diff_bp": float(diff.abs().mean() * 1e4),
    }
