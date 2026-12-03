import json

import numpy as np
import pandas as pd

from fraud_ml.ablation import VARIANTS, merge, run_ablation, variant_params
from fraud_ml.config import load_params
from fraud_ml.eda import clients, eda, family_of
from fraud_ml.explain import explain
from fraud_ml.explain import family_of as feature_family
from fraud_ml.figures import OPTIONAL_FIGURES, eda_volume, explain_families
from fraud_ml.figures import ablation as ablation_figure
from fraud_ml.prepare import prepare
from fraud_ml.train import train


def test_client_purity_known_values():
    day = 86_400
    train = pd.DataFrame(
        {
            "TransactionDT": [day, 2 * day, day, 2 * day, day, 2 * day, 3 * day],
            "card1": [1, 1, 2, 2, 3, 3, 4],
            "addr1": [9.0] * 7,
            "D1": [0, 1, 0, 1, 0, 1, 0],  # every card starts on day 1
            "isFraud": [0, 0, 1, 1, 0, 1, 1],
        }
    )
    c = clients(train)
    assert c["keys_with_two_or_more"] == 3  # card 4 has one transaction
    assert (c["always_legitimate"], c["always_fraud"]) == (1 / 3, 1 / 3)
    assert c["mixed"] == 1 / 3


def test_families():
    assert family_of("V12") == "Vesta features (V)" and family_of("id_31").startswith("identity")
    assert family_of("isFraud") is None
    assert feature_family("fe_client_C14_prior_std").startswith("client")
    assert feature_family("fe_card1_addr1_amount_ratio") == "history per group key"
    assert feature_family("fe_D1_start") == "engineered row features"
    assert feature_family("TransactionAmt") == "transaction fields"


def test_eda_uses_training_labels_only(workspace):
    params = load_params(workspace / "params.yaml")
    eda(params)
    first = json.loads((params.data.reports_dir / "eda" / "eda.json").read_text())
    assert any(w["range"] == "test" for w in first["weekly"])
    assert all(w["fraud_rate"] is None for w in first["weekly"] if w["range"] != "train")

    # Flipping labels after the training range must not change any label statistic.
    raw = params.data.raw_dir / "train_transaction.csv"
    df = pd.read_csv(raw)
    late = df["TransactionDT"] >= first["overview"]["valid_start_day"] * 86_400
    df.loc[late, "isFraud"] = 1 - df.loc[late, "isFraud"]
    df.to_csv(raw, index=False)
    eda(params)
    second = json.loads((params.data.reports_dir / "eda" / "eda.json").read_text())
    for key in ("weekly", "amount", "categories", "clients"):
        assert first[key] == second[key]


def test_explain_and_optional_figures(workspace):
    params = load_params(workspace / "params.yaml")
    prepare(params)
    train(params)
    result = json.loads(explain(params).with_suffix(".json").read_text())
    shares = sum(f["shap_share"] for f in result["families"])
    assert np.isclose(shares, 1.0)
    assert result["features"][0]["mean_abs_shap"] >= result["features"][-1]["mean_abs_shap"]

    eda(params)
    out = params.data.reports_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    assert eda_volume(params.data.reports_dir, out).exists()
    assert explain_families(params.data.reports_dir, out).exists()
    assert ablation_figure(params.data.reports_dir, out) is None  # no ablation runs yet
    assert len(OPTIONAL_FIGURES) == 7


def test_ablation_runs_are_separate_and_differ_by_one_step(workspace):
    path = workspace / "params.yaml"
    for run in VARIANTS:
        p = load_params(variant_params(path, run))
        assert p.data.processed_dir.parent.name == run
        assert p.data.reports_dir == load_params(path).data.reports_dir
    first = load_params(variant_params(path, "m6a-features"))
    assert not first.selection.v_reduce and not first.xgboost.enabled
    assert merge({"a": {"b": 1, "c": [1]}}, {"a": {"c": [2]}}) == {"a": {"b": 1, "c": [2]}}

    table = run_ablation(path, ["m6a-features", "m6c-models"]).read_text()
    assert "| m6a-features | lightgbm |" in table and "| m6c-models | lightgbm |" in table
    out = load_params(path).data.reports_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    assert ablation_figure(load_params(path).data.reports_dir, out).exists()
