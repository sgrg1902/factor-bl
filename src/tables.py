"""Registry-enforced table builder (WP1.5, closes S1d).

Every row in any manuscript table must draw all of its metric columns from a
single ``spec_id`` (or a single aligned ``spec_group_id`` sharing identical
hyperparameters across cells A, B, C, D).  Attempting to mix columns from two
distinct ``spec_id``s in the same row raises ``ValueError``.
"""

from __future__ import annotations

import pandas as pd


def build_table_from_registry(
    registry: pd.DataFrame,
    row_specs: list[dict[str, str]],
    columns: list[str],
    id_col: str = "spec_id",
) -> pd.DataFrame:
    """Build a summary table where each row is sourced from a single ``spec_id``.

    ``row_specs`` is a list of mappings ``{"label": ..., "spec_id": ..., ...}``.
    If a row specification provides per-column source IDs via ``column_spec_ids``,
    every column must reference the exact same ``spec_id``; any mismatch raises
    ``ValueError`` immediately.
    """
    if id_col not in registry.columns:
        raise ValueError(f"Registry missing required column {id_col!r}")
    indexed = registry.set_index(id_col, drop=False)

    out_rows = []
    for item in row_specs:
        if "column_spec_ids" in item:
            unique_ids = set(item["column_spec_ids"].values())
            if len(unique_ids) != 1:
                raise ValueError(
                    f"Row {item.get('label', '<unnamed>')!r} mixes multiple spec_ids: "
                    f"{sorted(unique_ids)}. Every column in a table row must come "
                    "from a single spec_id."
                )
            sid = next(iter(unique_ids))
        else:
            sid = item[id_col]

        if sid not in indexed.index:
            raise KeyError(f"spec_id {sid!r} not found in registry")
        rec = indexed.loc[sid]
        if isinstance(rec, pd.DataFrame):
            rec = rec.iloc[0]

        row = {"label": item.get("label", sid), id_col: sid}
        for col in columns:
            if col not in rec.index:
                raise KeyError(f"Column {col!r} missing from registry for spec_id {sid!r}")
            row[col] = rec[col]
        out_rows.append(row)
    return pd.DataFrame(out_rows)
