"""Unit tests for WP2 infrastructure: sample lock (locked & unlocked branches),
early-sample 1955-2009 data loading, specification registry + parquet VA store,
and make_numbers.py macro emission."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from make_numbers import write_numbers_tex
from src.data_loader import DataStore
from src.registry import load_registry, record_backtest_run
from src.sample_lock import (SampleLockError, assert_window_unlocked,
                             file_sha256, overlapping_locked_windows)


def test_sample_lock_allows_selection_and_blocks_locked_windows(tmp_path: Path):
    """WP2.1: SELECTION is open; BACKWARD/RETEST/FORWARD block without committed hash-matched freeze."""
    assert overlapping_locked_windows(pd.Timestamp("2000-01-03"), pd.Timestamp("2009-12-31")) == []
    assert overlapping_locked_windows(pd.Timestamp("1965-01-04"), pd.Timestamp("1999-12-31")) == ["BACKWARD"]
    assert overlapping_locked_windows(pd.Timestamp("2010-01-04"), pd.Timestamp("2024-12-31")) == ["RETEST"]
    assert overlapping_locked_windows(pd.Timestamp("2025-01-02"), pd.Timestamp("2026-09-30")) == ["FORWARD"]

    # Create an isolated temp git repo to test both locked and unlocked branches cleanly
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.email", "t@example.com"], check=True)

    freeze = tmp_path / "config" / "v3_freeze.yaml"
    hfile = tmp_path / "results" / "v3" / "FREEZE_SHA256"

    # SELECTION passes even with no freeze
    assert_window_unlocked(
        pd.Timestamp("2000-01-03"), pd.Timestamp("2009-12-31"),
        freeze_path=freeze, hash_path=hfile, repo_root=tmp_path, force_check=True,
    )

    # BACKWARD fails when freeze is missing
    with pytest.raises(SampleLockError, match="BACKWARD"):
        assert_window_unlocked(
            pd.Timestamp("1965-01-04"), pd.Timestamp("1999-12-31"),
            freeze_path=freeze, hash_path=hfile, repo_root=tmp_path, force_check=True,
        )

    # Write freeze + hash but leave UNCOMMITTED -> must still fail
    freeze.parent.mkdir(parents=True, exist_ok=True)
    hfile.parent.mkdir(parents=True, exist_ok=True)
    freeze.write_text("horizon: 21\n")
    hfile.write_text(file_sha256(freeze) + "\n")
    with pytest.raises(SampleLockError, match="not tracked"):
        assert_window_unlocked(
            pd.Timestamp("1965-01-04"), pd.Timestamp("1999-12-31"),
            freeze_path=freeze, hash_path=hfile, repo_root=tmp_path, force_check=True,
        )

    # Commit freeze -> now unlocked!
    subprocess.run(["git", "-C", str(tmp_path), "add", "config/v3_freeze.yaml"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-q", "-m", "freeze"], check=True)
    assert_window_unlocked(
        pd.Timestamp("1965-01-04"), pd.Timestamp("1999-12-31"),
        freeze_path=freeze, hash_path=hfile, repo_root=tmp_path, force_check=True,
    )

    # Tamper with freeze -> hash mismatch blocks again
    freeze.write_text("horizon: 5\n")
    with pytest.raises(SampleLockError, match="mismatch"):
        assert_window_unlocked(
            pd.Timestamp("2010-01-04"), pd.Timestamp("2024-12-31"),
            freeze_path=freeze, hash_path=hfile, repo_root=tmp_path, force_check=True,
        )


def test_datastore_loads_early_1955_to_2009_cleanly():
    """WP2.2: DataStore handles 1955-01-03..2009-12-31 with zero NaNs and unit weights."""
    raw = Path(__file__).resolve().parent.parent / "data" / "raw"
    if not (raw / "30_Industry_Portfolios_daily_CSV.zip").exists():
        pytest.skip("Raw Kenneth French files not present")
    store = DataStore(raw, "1955-01-03", "2009-12-31")
    panel = store.panel(30)
    assert panel.excess.index.min() <= pd.Timestamp("1955-01-05")
    assert panel.excess.index.max() >= pd.Timestamp("2009-12-30")
    assert int(panel.excess.isna().sum().sum()) == 0
    assert np.allclose(panel.weights.sum(axis=1), 1.0, atol=1e-6)


def test_registry_and_numbers_tex_roundtrip(tmp_path: Path):
    """WP2.4 & WP2.5: record_backtest_run writes parquet + CSV row, make_numbers emits LaTeX macros."""
    reg_p = tmp_path / "spec_registry.csv"
    va_d = tmp_path / "va"
    dates = pd.bdate_range("2000-01-03", periods=10)
    va_df = pd.DataFrame({"va_net": np.linspace(-0.001, 0.002, 10)}, index=dates)

    meta = {
        "family": "selection", "window": "SELECTION", "forecaster": "ridge",
        "horizon": 5, "universe": 30, "k_factors": 3, "factor_basis": "pca",
        "scale_omega_by_tau": False, "center_on_pi": True, "drop_f1": True,
        "slope_shrink": False, "tc_hurdle_mult": 0.25, "cost_bp": 10.0,
        "omega_scale": 1.0, "long_only": True, "seed": 0, "cell": "B", "is_control": False,
    }
    metrics = {
        "ir_va": 0.42, "ir_gross": 0.45, "va_bps_yr": 48.0, "gross_va_bps_yr": 50.0,
        "net_sharpe": 0.87, "ctrl_sharpe": 0.85, "mean_turnover": 0.01,
        "ctrl_turnover": 0.0, "trading_weeks": 5, "eff_dof": 0.10, "n_periods": 10,
    }
    rec = record_backtest_run(meta, va_df, metrics, registry_path=reg_p, va_dir=va_d, repo_root=tmp_path)
    df = load_registry(reg_p)
    assert len(df) == 1
    assert df.iloc[0]["spec_id"] == rec["spec_id"]
    loaded_va = pd.read_parquet(va_d / f"{rec['spec_id']}.parquet")
    assert len(loaded_va) == 10

    tex_p = write_numbers_tex({"TestMetricA": ("+0.420", rec["spec_id"])}, out_path=tmp_path / "numbers.tex")
    txt = tex_p.read_text()
    assert "\\newcommand{\\TestMetricA}{+0.420}" in txt
    assert rec["spec_id"] in txt
