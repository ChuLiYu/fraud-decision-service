"""Column selection fitted on the training range only.

The IEEE-CIS data has 339 masked ``V`` columns, many of them near copies of
each other. The 1st-place solution (Deotte and Yakovlev, 2019, part 2)
reduced them in two steps, which this module follows:

1. **Group by missing-value structure.** ``V`` columns that are missing on
   exactly the same number of training rows come from the same source and
   form one group.
2. **Keep an uncorrelated subset of each group.** Within a group, columns
   are visited from most to fewest distinct values (more distinct values
   carry more information); a column is kept only if its absolute Pearson
   correlation with every column already kept is below
   ``v_corr_threshold``. This is the 1st-place "maximum subset of
   uncorrelated columns" method; their alternatives (PCA per group, group
   mean) are not implemented.

``drop_columns`` lists columns removed outright, for example ``V322``-``V339``,
which failed the 1st-place time-consistency test, or columns flagged by
:mod:`fraud_ml.consistency` on the training range.

Everything is learned from the training range (dataset card, leakage rule
1); validation and test only have the same columns removed. The result is
plain data (column lists), saved as ``selection.json`` next to the
preprocessor.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_ml.config import SelectionParams

V_COLUMN = re.compile(r"^V\d+$")


def _v_number(column: str) -> int:
    return int(column[1:])


def reduce_v_columns(train: pd.DataFrame, threshold: float, sample_rows: int, seed: int) -> dict:
    """Groups of ``V`` columns and the columns dropped from each.

    Args:
        train: Training range (raw columns).
        threshold: Highest absolute correlation allowed between kept columns.
        sample_rows: Rows sampled (deterministically) for correlations.
        seed: Sampling seed.

    Returns:
        ``{"groups": [{"missing": n, "kept": [...], "dropped": [...]}], "dropped": [...]}``.
    """
    v_columns = sorted((c for c in train.columns if V_COLUMN.match(c)), key=_v_number)
    if not v_columns:
        return {"groups": [], "dropped": []}
    missing = train[v_columns].isna().sum()
    sample = train[v_columns]
    if len(sample) > sample_rows:
        sample = sample.sample(n=sample_rows, random_state=seed)

    groups, dropped = [], []
    for n_missing, members in missing.groupby(missing, sort=True):
        columns = sorted(members.index, key=_v_number)
        nunique = sample[columns].nunique()
        # Most distinct values first; ties by column number, so the order is stable.
        order = sorted(columns, key=lambda c: (-int(nunique[c]), _v_number(c)))
        corr = sample[order].corr().abs().fillna(0.0)
        kept: list[str] = []
        for column in order:
            if not kept or float(corr.loc[column, kept].max()) < threshold:
                kept.append(column)
        gone = [c for c in columns if c not in kept]
        dropped += gone
        groups.append(
            {
                "missing": int(n_missing),
                "kept": sorted(kept, key=_v_number),
                "dropped": gone,
            }
        )
    return {"groups": groups, "dropped": sorted(dropped, key=_v_number)}


def fit_selection(train: pd.DataFrame, params: SelectionParams, seed: int) -> dict:
    """Learn which columns to drop, from the training range only.

    Returns:
        ``{"dropped": [...], "explicit": [...], "v_reduction": {...} | None}``.
    """
    explicit = [c for c in params.drop_columns if c in train.columns]
    v_reduction = None
    dropped = set(explicit)
    if params.v_reduce:
        remaining = train.drop(columns=explicit)
        v_reduction = reduce_v_columns(remaining, params.v_corr_threshold, params.sample_rows, seed)
        dropped |= set(v_reduction["dropped"])
    order = {c: i for i, c in enumerate(train.columns)}
    return {
        "dropped": sorted(dropped, key=order.__getitem__),
        "explicit": explicit,
        "v_reduction": v_reduction,
    }


def apply_selection(frame: pd.DataFrame, selection: dict) -> pd.DataFrame:
    """Remove the selected columns; columns not present are ignored."""
    return frame.drop(columns=[c for c in selection["dropped"] if c in frame.columns])


def save(selection: dict, path: Path) -> None:
    """Write the selection as JSON."""
    path.write_text(json.dumps(selection, indent=1, default=_plain))


def _plain(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"not JSON serializable: {type(value)}")
