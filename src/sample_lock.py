"""Sample-window lock enforcing Section 3 Rule 4 of V3_REVISION_PLAN.md.

Window table:
  * SELECTION : 2000-01-03 to 2009-12-31 (always open)
  * BACKWARD  : 1965-01-04 to 1999-12-31 (locked until freeze is committed)
  * RETEST    : 2010-01-04 to 2024-12-31 (locked until freeze is committed)
  * FORWARD   : 2025-01-02 to 2026-09-30 (locked until freeze is committed)

Calling ``run_cell`` over any date range overlapping a locked window raises
``SampleLockError`` unless:
  1. ``config/v3_freeze.yaml`` exists and is committed in git (clean vs HEAD);
  2. Its SHA-256 hex digest matches ``results/v3/FREEZE_SHA256``.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FREEZE_PATH = REPO_ROOT / "config" / "v3_freeze.yaml"
DEFAULT_HASH_PATH = REPO_ROOT / "results" / "v3" / "FREEZE_SHA256"

WINDOWS: dict[str, tuple[str, str, bool]] = {
    # name: (start, end, is_locked)
    "SELECTION": ("2000-01-03", "2009-12-31", False),
    "BACKWARD": ("1965-01-04", "1999-12-31", True),
    "RETEST": ("2010-01-04", "2024-12-31", True),
    "FORWARD": ("2025-01-02", "2026-09-30", True),
}

_SYNTH_COL_RE = re.compile(r"^[IA]\d+$")


class SampleLockError(RuntimeError):
    """Raised when a locked sample window is accessed without a committed, hash-verified freeze."""


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_synthetic_panel(names: list[str] | None) -> bool:
    """Synthetic unit-test fixtures use generic names like I00..I11 or A0..A9."""
    if not names:
        return False
    return all(bool(_SYNTH_COL_RE.match(str(c))) for c in names)


def overlapping_locked_windows(start: pd.Timestamp, end: pd.Timestamp) -> list[str]:
    """Return names of locked windows overlapping ``[start, end]``."""
    s = pd.Timestamp(start)
    e = pd.Timestamp(end)
    hits = []
    for name, (ws, we, locked) in WINDOWS.items():
        if not locked:
            continue
        if s <= pd.Timestamp(we) and e >= pd.Timestamp(ws):
            hits.append(name)
    return hits


def freeze_is_valid(
    freeze_path: Path = DEFAULT_FREEZE_PATH,
    hash_path: Path = DEFAULT_HASH_PATH,
    repo_root: Path = REPO_ROOT,
) -> tuple[bool, str]:
    """Check whether ``freeze_path`` exists, is cleanly committed in git HEAD,
    and matches the SHA-256 recorded in ``hash_path``."""
    if not freeze_path.exists():
        return False, f"Freeze file missing: {freeze_path}"
    if not hash_path.exists():
        return False, f"Freeze hash file missing: {hash_path}"

    recorded = hash_path.read_text().strip().split()[0]
    actual = file_sha256(freeze_path)
    if actual != recorded:
        return False, (
            f"Freeze SHA-256 mismatch: {freeze_path.name} has {actual[:12]}, "
            f"but {hash_path.name} records {recorded[:12]}"
        )

    rel = str(freeze_path.resolve().relative_to(repo_root.resolve()))
    ls = subprocess.run(
        ["git", "-C", str(repo_root), "ls-files", "--error-unmatch", rel],
        capture_output=True, text=True, check=False,
    )
    if ls.returncode != 0:
        return False, f"Freeze file is not tracked in git: {rel}"

    diff_head = subprocess.run(
        ["git", "-C", str(repo_root), "diff", "HEAD", "--", rel],
        capture_output=True, text=True, check=False,
    )
    if diff_head.returncode != 0 or diff_head.stdout.strip():
        return False, f"Freeze file has uncommitted changes relative to HEAD: {rel}"

    return True, actual


def assert_window_unlocked(
    start: pd.Timestamp,
    end: pd.Timestamp,
    panel_names: list[str] | None = None,
    freeze_path: Path = DEFAULT_FREEZE_PATH,
    hash_path: Path = DEFAULT_HASH_PATH,
    repo_root: Path = REPO_ROOT,
    force_check: bool = False,
) -> None:
    """Raise ``SampleLockError`` if ``[start, end]`` touches a locked window
    without a committed, hash-verified ``config/v3_freeze.yaml``."""
    if not force_check and is_synthetic_panel(panel_names):
        return
    hits = overlapping_locked_windows(start, end)
    if not hits:
        return
    ok, reason = freeze_is_valid(freeze_path=freeze_path, hash_path=hash_path, repo_root=repo_root)
    if not ok:
        raise SampleLockError(
            f"Blocked backtest over locked window(s) {hits} "
            f"[{pd.Timestamp(start).date()}..{pd.Timestamp(end).date()}]: {reason}"
        )
