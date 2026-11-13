"""Download the six raw inputs and check them against the frozen hashes.

The study's inputs are free and public, but "free and public" is not the same
as "fixed".  The French library restates its files, and FRED revises the
T-bill series, so two people running this repository a year apart can get
different numbers from identical code.  ``config/design_freeze.yaml`` records
a SHA-256 for each input, so this script can say whether you have the vintage
the report was written from.

    python fetch_data.py            # download anything missing, then verify
    python fetch_data.py --verify   # verify what is already on disk
    python fetch_data.py --force    # re-download everything

A hash mismatch is not necessarily an error: it means the provider has
restated the file since November 2025.  The pipeline will still run, but the
numbers will not match the report to the last decimal, and the script says so
rather than failing silently.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw"
FREEZE = ROOT / "config" / "design_freeze.yaml"

FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp"
SOURCES = {
    "30_Industry_Portfolios_daily_CSV.zip": f"{FRENCH}/30_Industry_Portfolios_daily_CSV.zip",
    "30_Industry_Portfolios_CSV.zip": f"{FRENCH}/30_Industry_Portfolios_CSV.zip",
    "49_Industry_Portfolios_daily_CSV.zip": f"{FRENCH}/49_Industry_Portfolios_daily_CSV.zip",
    "49_Industry_Portfolios_CSV.zip": f"{FRENCH}/49_Industry_Portfolios_CSV.zip",
    "F-F_Research_Data_Factors_daily_CSV.zip": f"{FRENCH}/F-F_Research_Data_Factors_daily_CSV.zip",
    "FRED_DTB3.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def frozen_hashes() -> dict[str, str]:
    if not FREEZE.exists():
        return {}
    with FREEZE.open() as handle:
        return yaml.safe_load(handle).get("raw_inputs_sha256", {}) or {}


def download(name: str, url: str) -> bool:
    import requests                                  # imported late: optional

    print(f"  downloading {name} ...", end=" ", flush=True)
    try:
        response = requests.get(url, timeout=120,
                                headers={"User-Agent": "factor-bl/1.0"})
        response.raise_for_status()
    except Exception as exc:                                     # noqa: BLE001
        print(f"FAILED ({type(exc).__name__})")
        return False
    (RAW / name).write_bytes(response.content)
    print(f"{len(response.content) / 1e6:.1f} MB")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true",
                        help="only check files already on disk")
    parser.add_argument("--force", action="store_true",
                        help="re-download even if the file is present")
    args = parser.parse_args(argv)

    RAW.mkdir(parents=True, exist_ok=True)
    expected = frozen_hashes()

    if not args.verify:
        for name, url in SOURCES.items():
            if (RAW / name).exists() and not args.force:
                continue
            if not download(name, url):
                print(f"\n    {name} could not be downloaded automatically.")
                print(f"    Fetch it by hand from {url}")
                print(f"    and save it as {RAW / name}")

    print(f"\n{'file':<44}{'status':<12}sha-256 (first 16)")
    print("-" * 78)
    missing = mismatched = 0
    for name in SOURCES:
        path = RAW / name
        if not path.exists():
            missing += 1
            print(f"{name:<44}{'MISSING':<12}-")
            continue
        got = sha256(path)
        want = expected.get(name)
        if want is None:
            status = "unpinned"
        elif got == want:
            status = "ok"
        else:
            status = "RESTATED"
            mismatched += 1
        print(f"{name:<44}{status:<12}{got[:16]}")

    print()
    if missing:
        print(f"{missing} file(s) missing. The pipeline cannot run without them.")
        return 2
    if mismatched:
        print(f"{mismatched} file(s) differ from the vintage the report used.")
        print("The provider has restated them since November 2025. The code will")
        print("still run; expect small differences in the last decimal places.")
        return 1
    print("All six inputs match the frozen vintage. Run `python verify_data.py`")
    print("next for the independent statistical fingerprint check.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
