"""Ablation of the 1st-place adaptation: add one group of changes per run.

Each run starts from ``params.yaml`` and switches parts off, so the runs
differ by one step each (``docs/ml/first-place-adaptation.md``):

========================  ============================================================
Run                       Settings
========================  ============================================================
``m6a-features``          new features; column selection, XGBoost, CatBoost off
``m6b-selection``         + V reduction and drop list
``m6c-models``            + XGBoost and CatBoost (= ``params.yaml``), so ``gbdt_mean``
                          and the post-processed scores appear
========================  ============================================================

``m5-client`` (already committed) is the reference before the change. A
further step, dropping columns flagged by ``make consistency``, is a human
decision and is not automated.

Every run gets its own processed and models directories under
``data/ablation/<run>/`` (local only, like all data), and its parameters are
written next to them as ``params.yaml``, so each run is reproducible on its
own. Reports go to the usual ``reports/runs/<run>/``; ``make compare``
then shows all runs side by side. Judge each step on the validation columns
and compare gains with the seed noise in the tuning report.

This takes as long as running ``prepare``, ``train`` and ``evaluate`` once
per run.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml

from fraud_ml.compare import compare
from fraud_ml.config import load_params
from fraud_ml.evaluate import evaluate
from fraud_ml.prepare import prepare
from fraud_ml.train import train

OFF_SELECTION = {"selection": {"drop_columns": [], "v_reduce": False}}
OFF_MODELS = {
    "xgboost": {"enabled": False},
    "catboost": {"enabled": False},
    # gbdt_mean needs two tree models, so only LightGBM is post-processed here.
    "postprocess": {"models": ["lightgbm"]},
}
VARIANTS = {
    "m6a-features": {**OFF_SELECTION, **OFF_MODELS},
    "m6b-selection": OFF_MODELS,
    "m6c-models": {},
}


def merge(base: dict, override: dict) -> dict:
    """Recursive dict merge; values in ``override`` win, lists are replaced."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def variant_params(params_path: Path, run: str) -> Path:
    """Write the parameters of one run and return their path.

    Data paths become absolute: raw data and reports are shared, processed
    data and models are per run.
    """
    raw = yaml.safe_load(params_path.read_text())
    base = load_params(params_path)
    root = base.data.raw_dir.parent / "ablation" / run
    raw = merge(raw, VARIANTS[run])
    raw["data"] = {
        "raw_dir": str(base.data.raw_dir),
        "processed_dir": str(root / "processed"),
        "models_dir": str(root / "models"),
        "reports_dir": str(base.data.reports_dir),
    }
    root.mkdir(parents=True, exist_ok=True)
    path = root / "params.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def run_ablation(params_path: Path, runs: list[str]) -> Path:
    """Prepare, train and evaluate each run; return the comparison table path."""
    for run in runs:
        params = load_params(variant_params(params_path, run))
        print(f"[{run}] prepare", flush=True)
        prepare(params)
        print(f"[{run}] train", flush=True)
        train(params)
        print(f"[{run}] evaluate -> {evaluate(params, run)}", flush=True)
    return compare(load_params(params_path).data.reports_dir)


def main() -> None:
    """Command-line entry point: ``python -m fraud_ml.ablation [--only RUN ...]``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--only", nargs="*", choices=list(VARIANTS), help="runs to do")
    args = parser.parse_args()
    print(f"wrote {run_ablation(args.params, args.only or list(VARIANTS))}")


if __name__ == "__main__":
    main()
