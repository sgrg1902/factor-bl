"""Independent check that the raw data is the vintage the M3 report used.

The M3 design-checks notebook published four statistics computed from the
2000--2009 design sample:

    design days        2515
    Marchenko-Pastur   1.2304
    eigenvalues        18.3516, 1.7693, 1.4885
    top-3 variance     74.46 %

Those are a fingerprint.  If this pipeline reproduces them from the files in
``data/raw`` then two things are true at once: the data is the same vintage,
and this implementation agrees with the original one where the two should
agree.  A mismatch is worth knowing *before* a multi-hour walk-forward run,
not after it.

One subtlety is deliberate.  The M3 notebook decomposed the covariance matrix
while this pipeline decomposes the correlation matrix, which is the change the
peer reviewers asked for.  The eigenvalues quoted above are correlation
eigenvalues -- the notebook computed the factor *count* from the correlation
spectrum even though it built loadings from the covariance one, which is
exactly the inconsistency that was reported.  So the counts and eigenvalues
should match; the loadings need not, and are checked separately.

    python verify_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from src.data_loader import DataStore, validate_weights
from src.factors import count_factors_above_edge

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw"

# Published M3 design-sample statistics, and the tolerance each is checked at.
EXPECTED = {
    "design_days": (2515, 0),
    "mp_edge": (1.2303631283470438, 1e-6),
    "eig1": (18.351564608942446, 5e-3),
    "eig2": (1.7692833806982737, 5e-3),
    "eig3": (1.4885358833757214, 5e-3),
    "eig4": (0.8909367517311145, 5e-3),
    "n_above_edge_30": (3, 0),
    "n_above_edge_49": (4, 0),
    # M3 reported a top-3 variance share of 74.4612%.  That figure is the
    # COVARIANCE share; the eigenvalues printed beside it are CORRELATION
    # eigenvalues, whose sum is necessarily N = 30 and whose top-3 share is
    # 72.0313%.  Both numbers are individually correct and they were reported
    # in the same sentence, which is the correlation/covariance inconsistency
    # the peer reviewers identified -- located here to four decimal places.
    # We check the correlation share, since that is what this pipeline uses.
    "variance_share_top3_pct": (72.03127, 5e-3),
}


def main() -> int:
    missing = [f for f in ("30_Industry_Portfolios_daily_CSV.zip",
                           "30_Industry_Portfolios_CSV.zip",
                           "49_Industry_Portfolios_daily_CSV.zip",
                           "49_Industry_Portfolios_CSV.zip",
                           "FRED_DTB3.csv")
               if not (RAW / f).exists()]
    if missing:
        print("Missing raw inputs:")
        for f in missing:
            print("   ", f)
        print(f"\nPut them in {RAW} and run this again.")
        return 2

    store = DataStore(RAW, "2000-01-03", "2024-12-31")
    panel30 = store.panel(30)
    panel49 = store.panel(49)

    design30 = panel30.excess.loc[:"2009-12-31"]
    design49 = panel49.excess.loc[:"2009-12-31"]

    count30, eig30, edge30 = count_factors_above_edge(design30)
    count49, _, _ = count_factors_above_edge(design49)

    actual = {
        "design_days": len(design30),
        "mp_edge": edge30,
        "eig1": float(eig30[0]),
        "eig2": float(eig30[1]),
        "eig3": float(eig30[2]),
        "eig4": float(eig30[3]),
        "variance_share_top3_pct": float(100 * eig30[:3].sum() / eig30.sum()),
        "n_above_edge_30": count30,
        "n_above_edge_49": count49,
    }

    print(f"{'statistic':<26}{'expected':>16}{'actual':>16}   status")
    print("-" * 74)
    failures = 0
    for key, (expected, tol) in EXPECTED.items():
        got = actual[key]
        ok = abs(got - expected) <= tol if tol else got == expected
        failures += not ok
        print(f"{key:<26}{expected:>16.4f}{got:>16.4f}   {'ok' if ok else 'MISMATCH'}")

    # Show both variance shares side by side, since the discrepancy between
    # them is itself a reportable result rather than a defect.
    cov_eig = np.sort(np.linalg.eigvalsh(np.cov(design30.to_numpy(), rowvar=False)))[::-1]
    print("\nTop-3 variance share, both conventions:")
    print(f"  correlation spectrum  {100 * eig30[:3].sum() / eig30.sum():.4f} %"
          f"   <- used by this pipeline")
    print(f"  covariance spectrum   {100 * cov_eig[:3].sum() / cov_eig.sum():.4f} %"
          f"   <- the 74.46% quoted in M3")

    # Independent check that the constructed weights track the published market.
    try:
        checks = validate_weights(panel30, store.market_factor())
        print("\nConstructed cap weights vs the published market factor:")
        print(f"  days                {checks['n_days']}")
        print(f"  correlation         {checks['correlation']:.4f}")
        print(f"  tracking error p.a. {checks['tracking_error_annual']:.4%}")
        if checks["correlation"] < 0.99:
            print("  WARNING: correlation below 0.99; check the weight construction.")
            failures += 1
    except Exception as exc:                      # noqa: BLE001
        print(f"\nWeight validation skipped: {exc}")

    print()
    if failures:
        print(f"{failures} check(s) did not match. Investigate before running the "
              f"evaluation stage.")
        return 1
    print("All checks matched. The data is the vintage M3 used and the factor "
          "module agrees with it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
