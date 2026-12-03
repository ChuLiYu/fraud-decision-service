import numpy as np
import pandas as pd

from fraud_ml.config import SelectionParams
from fraud_ml.select import apply_selection, fit_selection, reduce_v_columns


def v_frame(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = rng.normal(size=n)
    other = rng.normal(size=n)
    hole = rng.random(n) < 0.3
    frame = pd.DataFrame(
        {
            "V1": base,
            "V2": base * 2 + 1,  # a copy of V1 in another unit
            "V3": other,
            "V4": np.where(hole, np.nan, rng.normal(size=n)),  # own missing pattern
            "V5": np.where(hole, np.nan, rng.normal(size=n)),
            "card1": rng.integers(0, 5, size=n),
        }
    )
    return frame


def test_drops_correlated_copy_within_a_missing_group():
    result = reduce_v_columns(v_frame(), threshold=0.75, sample_rows=10_000, seed=0)
    assert result["dropped"] == ["V2"]  # V1 and V2 tie on distinct values; V1 wins on number
    missing = [g["missing"] for g in result["groups"]]
    assert missing == sorted(missing)
    assert {c for g in result["groups"] for c in g["kept"]} == {"V1", "V3", "V4", "V5"}


def test_selection_uses_only_its_input_and_is_deterministic():
    train = v_frame()
    params = SelectionParams(drop_columns=["V5", "absent"], v_reduce=True)
    first = fit_selection(train, params, seed=0)
    assert first == fit_selection(train.copy(), params, seed=0)
    assert first["explicit"] == ["V5"]
    assert first["dropped"] == ["V2", "V5"]
    # Applying it to another range only removes columns; it never learns from that range.
    later = v_frame(seed=9).assign(V2=v_frame(seed=9)["V3"])
    assert list(apply_selection(later, first).columns) == ["V1", "V3", "V4", "card1"]


def test_off_by_default():
    assert fit_selection(v_frame(), SelectionParams(), seed=0)["dropped"] == []
