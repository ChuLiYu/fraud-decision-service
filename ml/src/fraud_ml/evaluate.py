"""Stage 4: score the validation and test ranges and write the report.

Evaluation verifies that the models were trained on the current prepare
artifacts with the current parameters, then writes:

* ``reports/runs/<run>/metrics.json``: every number, for later comparison.
* ``reports/runs/<run>/evaluation.md``: a readable report generated from those numbers.

Besides the trained models, the report scores two derived ones, following
the IEEE-CIS 1st-place solution (``docs/ml/first-place-adaptation.md``):

* ``gbdt_mean``: the equal-weight mean of the boosted-tree models that were
  trained (LightGBM, XGBoost, CatBoost), as in the 1st-place final blend.
  Nothing is fitted, so it cannot leak.
* ``<model>_pp``: the past-only per-client average of a model's scores
  (:mod:`fraud_ml.postprocess`), for each model in ``postprocess.models``.

Every model is also scored separately on transactions whose client key was
seen in the training range (``known``) and on new ones.

Name each run after the change it tests (for example ``m3-features``) so
:mod:`fraud_ml.compare` can show each step's effect.

Both contain only aggregates, never rows (dataset card, terms of use), so
they are committed. The test range is used once per reported result; tune on
validation only.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from fraud_ml import manifest, metrics
from fraud_ml.config import Params, load_params
from fraud_ml.data import LABEL, TIME
from fraud_ml.postprocess import SEGMENTS, client_average, client_segments
from fraud_ml.preprocess import Preprocessor
from fraud_ml.train import (
    BASELINE_FILE,
    CATBOOST_FILE,
    LIGHTGBM_FILE,
    MLP_FILE,
    XGBOOST_FILE,
    load_prepared,
    models_hash,
)

RANGES = ("valid", "test")
MODELS = ("baseline", "lightgbm", "mlp")
OPTIONAL_MODELS = ("xgboost", "catboost")
GBDTS = ("lightgbm", "xgboost", "catboost")
ENSEMBLE = "gbdt_mean"


def load_models(params: Params) -> tuple[dict, dict]:
    """Verify and load trained models.

    Returns:
        Models by name (see ``MODELS``) and the models manifest.

    Raises:
        ManifestMismatchError: If the models were trained with other
            parameters or on data files that differ from the current ones.
    """
    out = params.data.models_dir
    trained = manifest.verify(out, expected_params_hash=models_hash(params))
    prepared = json.loads((params.data.processed_dir / manifest.MANIFEST_NAME).read_text())
    for name, digest in trained["inputs"].items():
        if prepared["outputs"].get(name) != digest:
            raise manifest.ManifestMismatchError(f"models were trained on another {name}; retrain")
    models = {
        "baseline": joblib.load(out / BASELINE_FILE),
        "lightgbm": lgb.Booster(model_file=out / LIGHTGBM_FILE),
        "mlp": joblib.load(out / MLP_FILE),
    }
    if params.xgboost.enabled:
        from xgboost import XGBClassifier  # optional dependency (boosting extra)

        models["xgboost"] = XGBClassifier()
        models["xgboost"].load_model(out / XGBOOST_FILE)
    if params.catboost.enabled:
        from catboost import CatBoostClassifier  # optional dependency (boosting extra)

        models["catboost"] = CatBoostClassifier().load_model(str(out / CATBOOST_FILE))
    return models, trained


def score(models: dict, frame: pd.DataFrame, pre: Preprocessor) -> dict:
    """Fraud probabilities from every trained model for one range."""
    features = frame[pre.feature_names]
    return {
        name: model.predict(features)
        if isinstance(model, lgb.Booster)
        else model.predict_proba(features)[:, 1]
        for name, model in models.items()
    }


def score_all(models: dict, frame: pd.DataFrame, pre: Preprocessor, params: Params) -> dict:
    """Trained-model scores plus the derived ``gbdt_mean`` and ``<model>_pp`` scores.

    Raises:
        KeyError: If ``postprocess.models`` names a model that was not scored.
    """
    scores = score(models, frame, pre)
    gbdts = [scores[name] for name in GBDTS if name in scores]
    if len(gbdts) >= 2:
        scores[ENSEMBLE] = np.mean(gbdts, axis=0)
    if params.postprocess.enabled and params.features.client_key:
        key = params.features.client_key
        for name in params.postprocess.models:
            if name not in scores:
                raise KeyError(f"postprocess.models names an unscored model: {name}")
            scores[f"{name}_pp"] = client_average(frame, scores[name], key)
    return scores


def summarize(
    frame: pd.DataFrame, scores: dict, params: Params, segments: np.ndarray | None = None
) -> dict:
    """All metrics for one range, per model; per client segment when ``segments`` is given."""
    y = frame[LABEL].to_numpy()
    settings = params.evaluation
    result = {
        "rows": len(frame),
        "fraud_rate": float(y.mean()),
        "models": {
            name: {
                **metrics.ranking(y, p),
                "at_review_rate": [metrics.at_review_rate(y, p, r) for r in settings.review_rates],
                "calibration": metrics.calibration(y, p, settings.calibration_bins),
                "time_slices": metrics.time_slices(
                    frame[TIME].to_numpy(), y, p, settings.time_slices
                ),
            }
            for name, p in scores.items()
        },
    }
    if segments is not None:
        result["segments"] = {
            segment: {"rows": int(mask.sum()), "fraud_rate": float(y[mask].mean())}
            for segment in SEGMENTS
            if (mask := segments == segment).any()
        }
        for name, p in scores.items():
            result["models"][name]["segments"] = {
                segment: metrics.ranking(y[segments == segment], p[segments == segment])
                for segment in result["segments"]
            }
    return result


def segments_for(params: Params, ranges: dict) -> dict:
    """Known / new client segment per row of each range, or ``None`` without a client key."""
    key = params.features.client_key
    available = set(ranges[next(iter(ranges))].columns)
    if not key or not set(key) <= available:
        return dict.fromkeys(ranges)
    train_keys = pd.read_parquet(params.data.processed_dir / "train.parquet", columns=key)
    return {name: client_segments(train_keys, frame, key) for name, frame in ranges.items()}


def environment() -> dict:
    """Hardware and software facts every reported result must state (AGENTS.md)."""
    try:
        memory_gb = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except ValueError, OSError:
        memory_gb = None
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "memory_gb": memory_gb,
        "python": platform.python_version(),
        "libraries": {
            lib: version(lib)
            for lib in ("lightgbm", "scikit-learn", "pandas", "xgboost", "catboost")
            if _installed(lib)
        },
    }


def _installed(lib: str) -> bool:
    try:
        version(lib)
    except PackageNotFoundError:
        return False
    return True


def render(result: dict) -> str:
    """Markdown report generated from ``metrics.json``; do not edit by hand."""
    lines = [
        f"# Evaluation report: {result['run']}",
        "",
        "Generated by `make evaluate` from `metrics.json`; do not edit by hand.",
        "",
        f"- Code: `{result['code']['commit']}`"
        + (" (dirty tree)" if result["code"]["dirty"] else ""),
        f"- Params hash: `{result['params_hash'][:12]}`",
        f"- Environment: {result['environment']['platform']}, "
        f"{result['environment']['cpu_count']} CPUs, {result['environment']['memory_gb']} GB RAM, "
        f"Python {result['environment']['python']}, "
        + ", ".join(f"{k} {v}" for k, v in result["environment"]["libraries"].items()),
        f"- LightGBM best iteration: {result['training']['lightgbm']['best_iteration']}; "
        f"MLP best epoch: {result['training']['mlp']['best_epoch']} "
        f"of {result['training']['mlp']['epochs_run']} run",
        "- Training time: "
        + ", ".join(f"{name} {t['train_seconds']} s" for name, t in result["training"].items()),
        "",
    ]
    for range_name, data in result["ranges"].items():
        lines += [
            f"## {range_name.capitalize()} range",
            "",
            f"{data['rows']:,} rows, fraud rate {data['fraud_rate']:.2%}.",
            "",
            "| Model | ROC-AUC | PR-AUC | ECE | Brier |",
            "|---|---|---|---|---|",
        ]
        for name, m in data["models"].items():
            cal = m["calibration"]
            lines.append(
                f"| {name} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | "
                f"{cal['ece']:.4f} | {cal['brier']:.4f} |"
            )
        if "segments" in data:
            seg = data["segments"]
            lines += [
                "",
                "Client segments (client key seen in the training range or not; "
                "1st-place known/unknown analysis):",
                "",
                "| Model | "
                + " | ".join(
                    f"{s} PR-AUC ({seg[s]['rows']:,} rows, {seg[s]['fraud_rate']:.2%} fraud)"
                    for s in seg
                )
                + " |",
                "|---|" + "---|" * len(seg),
            ]
            for name, m in data["models"].items():
                lines.append(
                    f"| {name} | "
                    + " | ".join(f"{m['segments'][s]['pr_auc']:.4f}" for s in seg)
                    + " |"
                )
        lines += ["", "Review rate (share of transactions reviewed):", ""]
        lines += ["| Model | Review rate | Precision | Recall |", "|---|---|---|---|"]
        for name, m in data["models"].items():
            for r in m["at_review_rate"]:
                lines.append(
                    f"| {name} | {r['review_rate']:.1%} | "
                    f"{r['precision']:.3f} | {r['recall']:.3f} |"
                )
        lines += ["", "Time slices (equal rows, in time order):", ""]
        lines += ["| Model | Slice | Fraud rate | ROC-AUC | PR-AUC |", "|---|---|---|---|---|"]
        for name, m in data["models"].items():
            for s in m["time_slices"]:
                lines.append(
                    f"| {name} | {s['slice']} | {s['fraud_rate']:.2%} | "
                    f"{s['roc_auc']:.4f} | {s['pr_auc']:.4f} |"
                )
        lines.append("")
    return "\n".join(lines)


def evaluate(params: Params, run: str) -> Path:
    """Run the evaluation stage and return the report path.

    Args:
        params: Loaded pipeline parameters.
        run: Name of the run directory under ``reports/runs``.
    """
    if not run or "/" in run or run.startswith("."):
        raise ValueError(f"invalid run name: {run!r}")
    pre, ranges = load_prepared(params, RANGES)
    models, trained = load_models(params)
    segments = segments_for(params, ranges)
    result = {
        "run": run,
        "code": manifest.code_version(),
        "params_hash": trained["params_hash"],
        "environment": environment(),
        "training": {
            name: trained[name] for name in (*MODELS, *OPTIONAL_MODELS) if name in trained
        },
        "ranges": {
            name: summarize(frame, score_all(models, frame, pre, params), params, segments[name])
            for name, frame in ranges.items()
        },
    }
    out = params.data.reports_dir / "runs" / run
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2, default=_json_default))
    report = out / "evaluation.md"
    report.write_text(render(result))
    return report


def _json_default(value: object) -> object:
    """Convert numpy scalars for JSON output."""
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"not JSON serializable: {type(value)}")


def main() -> None:
    """Command-line entry point: ``python -m fraud_ml.evaluate``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--run", required=True, help="run name, e.g. m3-features")
    args = parser.parse_args()
    print(f"wrote {evaluate(load_params(args.params), args.run)}")


if __name__ == "__main__":
    main()
