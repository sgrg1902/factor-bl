"""Append-only specification registry and VA series parquet store (WP2.4).

Every V3 backtest run is logged to ``results/v3/spec_registry.csv`` with its
per-period value-added series written to ``results/v3/va/<spec_id>.parquet``.
Nothing is deleted (Rule 7).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
V3_DIR = REPO_ROOT / "results" / "v3"
REGISTRY_PATH = V3_DIR / "spec_registry.csv"
VA_DIR = V3_DIR / "va"

REGISTRY_COLUMNS = [
    "spec_id",
    "spec_group_id",
    "git_commit",
    "family",
    "window",
    "forecaster",
    "horizon",
    "universe",
    "k_factors",
    "factor_basis",
    "scale_omega_by_tau",
    "center_on_pi",
    "drop_f1",
    "slope_shrink",
    "tc_hurdle_mult",
    "cost_bp",
    "omega_scale",
    "long_only",
    "seed",
    "cell",
    "is_control",
    "ir_va",
    "ir_gross",
    "va_bps_yr",
    "gross_va_bps_yr",
    "net_sharpe",
    "ctrl_sharpe",
    "mean_turnover",
    "ctrl_turnover",
    "trading_weeks",
    "eff_dof",
    "n_periods",
    "va_path",
]


def current_git_commit(repo_root: Path = REPO_ROOT) -> str:
    res = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "--short=12", "HEAD"],
        capture_output=True, text=True, check=False,
    )
    return res.stdout.strip() if res.returncode == 0 else "unknown"


def make_spec_id(params_dict: dict, length: int = 16) -> str:
    """Deterministic SHA-256 prefix over all specification fields."""
    canonical = json.dumps(params_dict, sort_keys=True, default=str).encode()
    return hashlib.sha256(canonical).hexdigest()[:length]


def record_backtest_run(
    meta: dict,
    va_frame: pd.DataFrame | None,
    metrics: dict,
    registry_path: Path = REGISTRY_PATH,
    va_dir: Path = VA_DIR,
    repo_root: Path = REPO_ROOT,
) -> dict:
    """Persist VA parquet (if provided) and append one row to ``spec_registry.csv``."""
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    va_dir.mkdir(parents=True, exist_ok=True)

    id_keys = {
        k: meta.get(k) for k in (
            "family", "window", "forecaster", "horizon", "universe", "k_factors",
            "factor_basis", "scale_omega_by_tau", "center_on_pi", "drop_f1",
            "slope_shrink", "tc_hurdle_mult", "cost_bp", "omega_scale",
            "long_only", "seed", "cell", "is_control",
        )
    }
    group_keys = {k: v for k, v in id_keys.items() if k not in ("cell", "is_control")}
    spec_id = make_spec_id(id_keys)
    spec_group_id = make_spec_id(group_keys)

    va_rel = ""
    if va_frame is not None:
        va_file = va_dir / f"{spec_id}.parquet"
        va_frame.to_parquet(va_file)
        try:
            va_rel = str(va_file.resolve().relative_to(repo_root.resolve()))
        except ValueError:
            va_rel = str(va_file)

    row = {
        "spec_id": spec_id,
        "spec_group_id": spec_group_id,
        "git_commit": current_git_commit(repo_root),
        **id_keys,
        **{k: metrics.get(k) for k in (
            "ir_va", "ir_gross", "va_bps_yr", "gross_va_bps_yr",
            "net_sharpe", "ctrl_sharpe", "mean_turnover", "ctrl_turnover",
            "trading_weeks", "eff_dof", "n_periods",
        )},
        "va_path": va_rel,
    }

    row_df = pd.DataFrame([row], columns=REGISTRY_COLUMNS)
    if registry_path.exists():
        row_df.to_csv(registry_path, mode="a", header=False, index=False)
    else:
        row_df.to_csv(registry_path, mode="w", header=True, index=False)
    return row


def load_registry(registry_path: Path = REGISTRY_PATH) -> pd.DataFrame:
    if not registry_path.exists():
        return pd.DataFrame(columns=REGISTRY_COLUMNS)
    return pd.read_csv(registry_path)
