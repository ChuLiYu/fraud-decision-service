import json
import sys

import lightgbm as lgb
import pytest

from fraud_ml import bundle
from fraud_ml.bundle import build, demo_params, serving_params, synthetic_transactions
from fraud_ml.config import load_params
from fraud_ml.preprocess import Preprocessor


def test_serving_params_drop_history_features(workspace):
    params = serving_params(load_params(workspace / "params.yaml"))
    assert params.features.group_keys == []
    assert params.features.client_key == []


def test_demo_bundle_loads_and_scores(workspace, tmp_path):
    params = load_params(workspace / "params.yaml")
    params = demo_params(params)
    out = tmp_path / "bundle"
    build(synthetic_transactions(n=3_000), params, out, "demo")

    info = json.loads((out / "bundle.json").read_text())
    policy = json.loads((out / "policy.json").read_text())
    assert info["kind"] == "demo" and info["model_version"].startswith("demo-")
    assert "TransactionAmt" in info["raw_fields"] and "isFraud" not in info["raw_fields"]
    assert policy["t_review"] is None or 0 <= policy["t_review"] <= 1
    pre = Preprocessor.load(out / "preprocessor.json")
    booster = lgb.Booster(model_file=str(out / "lightgbm.txt"))
    assert booster.num_feature() == len(pre.feature_names)
    assert not any(name.startswith("fe_card") for name in pre.feature_names)


def test_saved_preprocessor_keeps_feature_order(workspace, tmp_path):
    """Regression: sorted JSON keys reordered categorical columns after loading."""
    out = tmp_path / "bundle"
    build(
        synthetic_transactions(n=3_000),
        demo_params(load_params(workspace / "params.yaml")),
        out,
        "demo",
    )
    pre = Preprocessor.load(out / "preprocessor.json")
    booster = lgb.Booster(model_file=str(out / "lightgbm.txt"))
    assert booster.feature_name() == pre.feature_names


def test_demo_cli_passes_seed_to_synthetic_rows(workspace, tmp_path, monkeypatch):
    """Demo bundle generation accepts a reproducibility seed without Competition Data."""
    observed = {}

    def synthetic(n=20_000, seed=0):
        observed["seed"] = seed
        return synthetic_transactions(n=100, seed=seed)

    def fake_build(
        raw,
        params,
        out,
        kind,
        *,
        review_capacity=bundle.REVIEW_CAPACITY,
        scenario=bundle.BASE,
        report_dir=None,
    ):
        observed["rows"] = len(raw)
        observed["kind"] = kind
        observed["param_seed"] = params.seed
        observed["review_capacity"] = review_capacity
        observed["scenario"] = scenario
        observed["report_dir"] = report_dir
        return out / "bundle.json"

    monkeypatch.setattr(bundle, "synthetic_transactions", synthetic)
    monkeypatch.setattr(bundle, "build", fake_build)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fraud_ml.bundle",
            "--demo",
            "--seed",
            "1",
            "--params",
            str(workspace / "params.yaml"),
            "--out",
            str(tmp_path / "bundle"),
        ],
    )

    bundle.main()

    assert observed == {
        "seed": 1,
        "rows": 100,
        "kind": "demo",
        "param_seed": 1,
        "review_capacity": bundle.REVIEW_CAPACITY,
        "scenario": bundle.BASE,
        "report_dir": None,
    }


def test_build_supports_custom_scenario_and_review_capacity(workspace, tmp_path):
    params = demo_params(load_params(workspace / "params.yaml"))
    out = tmp_path / "bundle-custom"
    build(
        synthetic_transactions(n=3_000),
        params,
        out,
        "demo",
        review_capacity=0.05,
        scenario="costly_declines",
    )

    policy = json.loads((out / "policy.json").read_text())
    assert policy["name"] == "thresholds-costly_declines-review0.05"
    assert policy["review_capacity"] == 0.05
    assert policy["scenario"] == "costly_declines"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"review_capacity": 0.0}, "review_capacity"),
        ({"review_capacity": 1.0}, "review_capacity"),
        ({"scenario": "missing"}, "unknown decision scenario"),
    ],
)
def test_build_rejects_invalid_capacity_or_scenario(workspace, tmp_path, kwargs, match):
    params = demo_params(load_params(workspace / "params.yaml"))
    with pytest.raises(ValueError, match=match):
        build(synthetic_transactions(n=100), params, tmp_path / "bad", "demo", **kwargs)


def test_real_cli_forwards_seed_scenario_and_review_capacity(workspace, tmp_path, monkeypatch):
    observed = {}

    def fake_load_raw(_raw_dir):
        return synthetic_transactions(n=100)

    def fake_build(
        raw,
        params,
        out,
        kind,
        *,
        review_capacity=bundle.REVIEW_CAPACITY,
        scenario=bundle.BASE,
        report_dir=None,
    ):
        observed["kind"] = kind
        observed["param_seed"] = params.seed
        observed["review_capacity"] = review_capacity
        observed["scenario"] = scenario
        observed["report_dir"] = report_dir
        return out / "bundle.json"

    monkeypatch.setattr(bundle, "load_raw", fake_load_raw)
    monkeypatch.setattr(bundle, "build", fake_build)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fraud_ml.bundle",
            "--seed",
            "7",
            "--review-capacity",
            "0.05",
            "--scenario",
            "customer_heavy",
            "--params",
            str(workspace / "params.yaml"),
            "--out",
            str(tmp_path / "real"),
        ],
    )

    bundle.main()

    assert observed == {
        "kind": "real",
        "param_seed": 7,
        "review_capacity": 0.05,
        "scenario": "customer_heavy",
        "report_dir": None,
    }


def test_real_bundle_writes_report_only_when_report_dir_given(workspace, tmp_path, monkeypatch):
    monkeypatch.setattr(bundle, "environment", lambda: {"platform": "test"})
    params = demo_params(load_params(workspace / "params.yaml"))
    raw = synthetic_transactions(n=3_000)

    without_report = tmp_path / "no-report"
    build(raw, params, without_report, "real")
    assert not (workspace / "reports" / "serving").exists()

    report_dir = tmp_path / "serving-report"
    with_report = tmp_path / "with-report"
    build(raw, params, with_report, "real", report_dir=report_dir)
    report_json = json.loads((report_dir / "serving.json").read_text())
    report_md = (report_dir / "serving.md").read_text()
    assert report_json["seed"] == params.seed
    assert f"- Seed: {params.seed}" in report_md
    assert "Generated by `fraud_ml.bundle`" in report_md
