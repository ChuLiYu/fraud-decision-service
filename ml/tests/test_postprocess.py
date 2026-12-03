import json

import numpy as np
import pandas as pd
import pytest
import yaml

from fraud_ml.config import load_params
from fraud_ml.postprocess import client_average, client_segments


def frame():
    return pd.DataFrame(
        {
            "TransactionID": [4, 1, 2, 3, 5],
            "TransactionDT": [300, 100, 100, 200, 400],
            "card1": [7.0, 7.0, 7.0, 8.0, np.nan],
        }
    )


def test_client_average_known_values_in_frame_order():
    # Time order: id1 (card 7), id2 (7), id3 (8), id4 (7), id5 (no key)
    scores = np.array([0.9, 0.1, 0.3, 0.5, 0.7])  # for ids 4, 1, 2, 3, 5
    out = client_average(frame(), scores, ["card1"])
    assert out.tolist() == pytest.approx([(0.1 + 0.3 + 0.9) / 3, 0.1, 0.2, 0.5, 0.7])


def test_client_average_ignores_later_rows():
    scores = np.array([0.9, 0.1, 0.3, 0.5, 0.7])
    full = client_average(frame(), scores, ["card1"])
    changed = client_average(frame(), np.array([0.0, 0.1, 0.3, 0.5, 0.7]), ["card1"])
    assert full[1:].tolist() == changed[1:].tolist()  # only id 4 itself changes


def test_segments():
    train = pd.DataFrame({"card1": [7.0, 9.0, np.nan]})
    assert client_segments(train, frame(), ["card1"]).tolist() == [
        "known",
        "known",
        "known",
        "new",
        "no_key",
    ]


@pytest.fixture
def all_options(workspace):
    """The synthetic workspace with every 1st-place option on."""
    pytest.importorskip("xgboost")
    pytest.importorskip("catboost")
    path = workspace / "params.yaml"
    params = yaml.safe_load(path.read_text())
    params["features"].update({"client_key": ["card4", "ProductCD"], "count_keys": [["ProductCD"]]})
    params["selection"] = {"drop_columns": ["card4_missing"], "v_reduce": True}
    params["xgboost"] = {"enabled": True, "max_rounds": 20, "early_stopping_rounds": 5}
    params["catboost"] = {"enabled": True, "max_rounds": 20, "early_stopping_rounds": 5}
    params["postprocess"] = {"enabled": True, "models": ["lightgbm", "gbdt_mean"]}
    params["consistency"] = {"window_days": 5, "rounds": 5}
    path.write_text(yaml.safe_dump(params))
    return load_params(path)


def test_pipeline_with_every_first_place_option(all_options):
    from fraud_ml.consistency import consistency
    from fraud_ml.decide import decide
    from fraud_ml.evaluate import evaluate
    from fraud_ml.fusion import fuse
    from fraud_ml.prepare import prepare
    from fraud_ml.train import train

    params = all_options
    prepare(params)
    train(params)
    report = evaluate(params, "unit").read_text()
    result = json.loads((params.data.reports_dir / "runs" / "unit" / "metrics.json").read_text())
    models = result["ranges"]["test"]["models"]
    assert {"xgboost", "catboost", "gbdt_mean", "lightgbm_pp", "gbdt_mean_pp"} <= set(models)
    assert set(result["training"]) >= {"xgboost", "catboost"}
    assert "known" in models["lightgbm"]["segments"]
    assert "Client segments" in report
    fusion = json.loads(fuse(params).with_suffix(".json").read_text())
    assert set(fusion["test"]) >= {"baseline", "lightgbm", "mlp"}
    assert "xgboost" not in fusion["test"]  # the fusion question stays fixed
    decide(params)
    checked = json.loads(consistency(params).with_suffix(".json").read_text())
    assert checked["features"] and {"feature", "train_auc", "valid_auc"} <= set(
        checked["features"][0]
    )
