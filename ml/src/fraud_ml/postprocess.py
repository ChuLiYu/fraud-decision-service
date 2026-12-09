"""Per-client score averaging and known/new client segments.

The IEEE-CIS labels mark a whole card as fraud once one chargeback is
reported, so the 1st-place team (Deotte and Yakovlev, 2019) "predicted
clients, not transactions": they replaced every prediction of a client with
that client's average prediction, which added about 0.001 AUC. Their average
used the client's later transactions too, which a live decision cannot see.

The version here is past-only: a transaction's score becomes the mean of
its own score and the scores of the **same client key's earlier
transactions in the same scored range** (ordered by ``TransactionDT``, then
``TransactionID``). A serving system can do this with a per-key running
sum and count. Scores from the training range are never mixed in: they are
in-sample and would carry training labels into the average. Rows without a
complete key keep their own score.

Segments follow the 1st-place analysis of "known versus unknown clients":
``known`` rows have a client key that appears in the training range,
``new`` rows have a key that does not, and ``no_key`` rows miss a key value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraud_ml.data import ID, TIME

KNOWN, NEW, NO_KEY = "known", "new", "no_key"
SEGMENTS = (KNOWN, NEW, NO_KEY)


def client_average(frame: pd.DataFrame, scores: np.ndarray, key: list[str]) -> np.ndarray:
    """Past-only mean score per client key, in ``frame``'s row order.

    Args:
        frame: Scored range with ``TransactionDT``, ``TransactionID`` and key columns.
        scores: One score per row of ``frame``, in the same order.
        key: Client key columns.

    Returns:
        Averaged scores, aligned with ``frame``.
    """
    if len(scores) != len(frame):
        raise ValueError("scores and frame differ in length")
    work = frame[[TIME, ID, *key]].reset_index(drop=True).assign(_score=np.asarray(scores))
    order = work.sort_values([TIME, ID], kind="stable").index
    ordered = work.loc[order]
    has_key = ordered[key].notna().all(axis=1)
    keyed = ordered[has_key]
    grouped = keyed.groupby(key, sort=False)["_score"]
    mean = grouped.cumsum() / (grouped.cumcount() + 1)
    result = ordered["_score"].copy()
    result[has_key] = mean
    return result.sort_index().to_numpy()


def client_segments(train_keys: pd.DataFrame, frame: pd.DataFrame, key: list[str]) -> np.ndarray:
    """``known`` / ``new`` / ``no_key`` per row of ``frame`` (see module docstring)."""
    has_key = frame[key].notna().all(axis=1).to_numpy()
    seen = pd.MultiIndex.from_frame(train_keys[key].dropna()).unique()
    known = pd.MultiIndex.from_frame(frame[key]).isin(seen)
    return np.where(~has_key, NO_KEY, np.where(known, KNOWN, NEW))
