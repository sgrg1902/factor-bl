# Architectural and Methodological Decisions (ADR Log)

## ADR-001: Provenance of Freeze Files (2026-12-03)
* **`config/design_freeze.yaml`** (written 2026-10-30): Genuine pre-registration for the M7 capstone (primary forecaster: 3-seed LSTM on CPU, $K=3$, weekly horizon $h=5$, design sample 2000–2009, evaluation sample 2010–2024).
* **`config/publication_freeze.yaml`** (written 2026-11-25 at 20:09): Post-hoc record written *after* `diagnostic_sweep.py` generated `diag_transmission_*.csv` at 18:55 on 2026-11-25 on the 2010–2024 sample. It is an archival log of the exploratory V2 run and must never be described as a pre-registration.
* **`config/v3_freeze.yaml`** (upcoming, WP4): Mechanical pre-registration produced solely from the 2000–2009 `SELECTION` window under the rules in `V3_REVISION_PLAN.md` (WP3 and Section 2.2), locked before any locked window (`BACKWARD`, `FORWARD`, `RETEST`) is evaluated in V3.

## ADR-002: V2 Archival Snapshot (2026-12-03)
* `results/tables/` copied verbatim to `results/v2_snapshot/tables/`.
* `report_pub/manuscript_v2.pdf` and `../Group17865_Publication_V2.pdf` verified identical with MD5 `a3766c5181b6dc971a2994f80e3df96f`.
* Full V2 working tree committed on `publication-v2` (`06be09a`) and tagged `v2-as-circulated`. Branch `v3` created from `v2-as-circulated`.

## ADR-003: Owner Decisions D1–D4 (2026-12-03)
* **D1 (Track 2 / LLM views):** Cut from the V3 manuscript (WP9 Option A). Track 2 scripts moved to `track2/`, all Track 2 claims removed from manuscript and listed only as future work. No LLM API calls made in V3.
* **D2 (Forecaster scope):** Core set = Ridge, LSTM (pre-registered M7 primary; 1 seed first pass, 3 seeds final), PatchTST/iTransformer-lite, System-One 7-Bin. Secondary = DF-BL, TS-JEPA, Chronos-Bolt-Small (TS-JEPA and Chronos-Bolt carry zero weight in `BACKWARD` claims; primary forecaster chosen from the core set only in WP3.2).
* **D3 (Remote repository):** Private GitHub repository created at `https://github.com/Seqaeon/factor-bl` (`origin`), with `.gitignore` excluding `data/raw/`, `results/cache/`, `.env*`, and LaTeX build auxiliaries.
* **D4 (Freeze approval):** Advance approval to commit `config/v3_freeze.yaml`, write its SHA-256 to `results/v3/FREEZE_SHA256`, report a concise summary, and proceed to WP5 provided every frozen choice follows WP3 and Section 2.2 mechanically without manual override or locked-window leakage.
