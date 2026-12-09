"""Exploratory data analysis: aggregate facts about the raw tables.

Answers the questions that shaped the pipeline, with numbers instead of
assumptions:

* **Volume and time:** rows per week over the whole labelled history, and
  where the train / validation / test cuts fall.
* **Imbalance and drift:** fraud rate per week, **training range only**.
  Label statistics are never computed on the validation or test range here,
  so this stage cannot influence choices with test labels (dataset card,
  leakage rule 4).
* **Missing values:** the share of missing cells per column family, and how
  many distinct missing-value patterns the ``V`` columns have (the basis of
  the 1st-place ``V`` reduction in :mod:`fraud_ml.select`).
* **Amount:** quantiles and a log-scale histogram for fraud and legitimate
  transactions (training range).
* **Categories:** fraud rate per value of a few readable columns, for values
  with at least ``MIN_CELL`` training rows.
* **Clients:** the 1st-place observation that labels belong to cards: for
  client keys (``card1``, ``addr1``, card start day) with two or more
  training transactions, the share that are always legitimate, always fraud,
  or mixed.

Outputs ``reports/eda/eda.json`` and ``eda.md``. Everything is an aggregate
(counts, rates, quantiles); no row of Competition Data is written (dataset
card, terms of use). ``make figures`` draws the EDA figures from the JSON.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_ml import manifest
from fraud_ml.config import Params, load_params
from fraud_ml.data import ID, LABEL, TIME, load_raw, validate
from fraud_ml.evaluate import environment
from fraud_ml.split import time_split

SECONDS_PER_DAY = 86_400
MIN_CELL = 1_000  # smallest group whose fraud rate is reported
CATEGORY_COLUMNS = ("ProductCD", "card4", "card6", "DeviceType")
AMOUNT = "TransactionAmt"
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)

# Column families by name; order is the order of the report.
FAMILIES = {
    "card": r"^card\d$",
    "address and distance": r"^(addr\d|dist\d)$",
    "email domain": r"^[PR]_emaildomain$",
    "counts (C)": r"^C\d+$",
    "time deltas (D)": r"^D\d+$",
    "match flags (M)": r"^M\d$",
    "Vesta features (V)": r"^V\d+$",
    "identity (id, device)": r"^(id_\d+|DeviceType|DeviceInfo)$",
}


def family_of(column: str) -> str | None:
    """The column family a raw column belongs to, or ``None``."""
    for name, pattern in FAMILIES.items():
        if re.match(pattern, column):
            return name
    return None


def weekly(df: pd.DataFrame, valid_start: int, test_start: int) -> list[dict]:
    """Rows per week for all ranges; fraud rate only for weeks fully in the training range."""
    week = (df[TIME] // (7 * SECONDS_PER_DAY)).astype(int)
    rows = []
    for w, frame in df.groupby(week):
        in_train = bool(frame[TIME].max() < valid_start)
        rows.append(
            {
                "week": int(w),
                "rows": len(frame),
                "range": "train"
                if in_train
                else ("test" if frame[TIME].min() >= test_start else "valid"),
                "fraud_rate": float(frame[LABEL].mean()) if in_train else None,
            }
        )
    return rows


def missing(df: pd.DataFrame) -> dict:
    """Missing share per family and the number of distinct ``V`` missing patterns."""
    out = {}
    for name in FAMILIES:
        columns = [c for c in df.columns if family_of(c) == name]
        if columns:
            out[name] = {
                "columns": len(columns),
                "missing_share": float(df[columns].isna().to_numpy().mean()),
            }
    v_columns = [c for c in df.columns if family_of(c) == "Vesta features (V)"]
    patterns = df[v_columns].isna().sum().nunique() if v_columns else 0
    return {"families": out, "v_missing_groups": int(patterns)}


def amount(train: pd.DataFrame) -> dict:
    """Amount quantiles and log10 histogram per class (training range)."""
    edges = np.linspace(-1, 4.5, 23)  # $0.10 to about $31,600
    result = {"bin_edges_log10": edges.round(4).tolist()}
    for label, name in ((0, "legitimate"), (1, "fraud")):
        values = train.loc[train[LABEL] == label, AMOUNT].astype("float64")
        counts, _ = np.histogram(np.log10(values.clip(lower=0.1)), bins=edges)
        result[name] = {
            "rows": len(values),
            "quantiles": {f"{q:g}": float(values.quantile(q)) for q in QUANTILES},
            "histogram_share": (counts / max(counts.sum(), 1)).round(6).tolist(),
        }
    return result


def categories(train: pd.DataFrame) -> dict:
    """Fraud rate per category value with at least ``MIN_CELL`` training rows."""
    out = {}
    for column in CATEGORY_COLUMNS:
        if column not in train.columns:
            continue
        values = train[column].astype("string").fillna("(missing)")
        grouped = train.groupby(values)[LABEL].agg(["size", "mean"])
        grouped = grouped[grouped["size"] >= MIN_CELL].sort_values("mean", ascending=False)
        out[column] = [
            {"value": str(v), "rows": int(r["size"]), "fraud_rate": float(r["mean"])}
            for v, r in grouped.iterrows()
        ]
    return out


def clients(train: pd.DataFrame) -> dict | None:
    """Label purity of client keys with two or more training transactions."""
    if not {"card1", "addr1", "D1"} <= set(train.columns):
        return None
    start = train[TIME] // SECONDS_PER_DAY - train["D1"]
    key = pd.DataFrame({"card1": train["card1"], "addr1": train["addr1"], "start": start})
    has_key = key.notna().all(axis=1)
    labels = (
        train.loc[has_key, LABEL].groupby([key.loc[has_key, c] for c in key]).agg(["size", "mean"])
    )
    repeat = labels[labels["size"] >= 2]
    n = len(repeat)
    return {
        "keys_with_two_or_more": n,
        "always_legitimate": float((repeat["mean"] == 0).sum() / n) if n else None,
        "always_fraud": float((repeat["mean"] == 1).sum() / n) if n else None,
        "mixed": float(((repeat["mean"] > 0) & (repeat["mean"] < 1)).sum() / n) if n else None,
        "transactions_with_key": float(has_key.mean()),
    }


def run_eda(df: pd.DataFrame, params: Params) -> dict:
    """Every EDA aggregate for a validated raw table."""
    split = time_split(df, params.split)
    train = split.train
    identity_columns = [c for c in df.columns if family_of(c) == "identity (id, device)"]
    return {
        "overview": {
            "rows": len(df),
            "columns": df.shape[1] - 3,  # minus ID, time and label
            "days": round(float((df[TIME].max() - df[TIME].min()) / SECONDS_PER_DAY), 1),
            "identity_coverage": float(df[identity_columns].notna().any(axis=1).mean())
            if identity_columns
            else 0.0,
            "train_fraud_rate": float(train[LABEL].mean()),
            "train_rows": len(train),
            "valid_start_day": round(split.valid_start / SECONDS_PER_DAY, 1),
            "test_start_day": round(split.test_start / SECONDS_PER_DAY, 1),
        },
        "weekly": weekly(df, split.valid_start, split.test_start),
        "missing": missing(df),
        "amount": amount(train),
        "categories": categories(train),
        "clients": clients(train),
    }


def render(result: dict) -> str:
    """Markdown report generated from ``eda.json``; do not edit by hand."""
    o = result["overview"]
    lines = [
        "# Exploratory data analysis",
        "",
        "Generated by `make eda`; do not edit by hand. Aggregates only; label statistics use "
        "the training range only.",
        "",
        f"- Code: `{result['code']['commit']}`"
        + (" (dirty tree)" if result["code"]["dirty"] else ""),
        f"- {o['rows']:,} transactions, {o['columns']} raw columns, {o['days']} days; "
        f"{o['identity_coverage']:.1%} have identity data",
        f"- Training range: {o['train_rows']:,} rows, fraud rate {o['train_fraud_rate']:.2%}; "
        f"validation starts on day {o['valid_start_day']}, test on day {o['test_start_day']}",
        "",
        "## Missing values by column family",
        "",
        "| Family | Columns | Missing cells |",
        "|---|---|---|",
    ]
    for name, f in result["missing"]["families"].items():
        lines.append(f"| {name} | {f['columns']} | {f['missing_share']:.1%} |")
    lines += [
        "",
        f"The V columns fall into {result['missing']['v_missing_groups']} groups by number of "
        "missing values; `selection.v_reduce` works within these groups.",
        "",
        "## Amount (training range)",
        "",
        "| Quantile | Legitimate | Fraud |",
        "|---|---|---|",
    ]
    a = result["amount"]
    legit, fraud = a["legitimate"]["quantiles"], a["fraud"]["quantiles"]
    for q in legit:
        lines.append(f"| {q} | ${legit[q]:,.2f} | ${fraud[q]:,.2f} |")
    for column, rows in result["categories"].items():
        lines += ["", f"## Fraud rate by {column} (training range, groups of {MIN_CELL:,}+ rows)"]
        lines += ["", "| Value | Rows | Fraud rate |", "|---|---|---|"]
        lines += [f"| {r['value']} | {r['rows']:,} | {r['fraud_rate']:.2%} |" for r in rows]
    c = result["clients"]
    if c and c["keys_with_two_or_more"]:
        lines += [
            "",
            "## Labels belong to clients (training range)",
            "",
            f"Of {c['keys_with_two_or_more']:,} client keys (card1, addr1, card start day) with "
            f"two or more transactions, {c['always_legitimate']:.1%} are always legitimate, "
            f"{c['always_fraud']:.1%} always fraud and {c['mixed']:.1%} mixed. This motivates "
            "client-level features and per-client score averaging; whether they help is "
            "measured in the evaluation and ablation reports "
            "([first-place adaptation](../../../docs/ml/first-place-adaptation.md)).",
        ]
    return "\n".join(lines) + "\n"


def eda(params: Params) -> Path:
    """Run the EDA on the raw tables and return the report path."""
    df = load_raw(params.data.raw_dir)
    validate(df)
    df = df.sort_values([TIME, ID], kind="stable").reset_index(drop=True)
    result = {
        "code": manifest.code_version(),
        "environment": environment(),
        **run_eda(df, params),
    }
    out = params.data.reports_dir / "eda"
    out.mkdir(parents=True, exist_ok=True)
    (out / "eda.json").write_text(json.dumps(result, indent=2))
    report = out / "eda.md"
    report.write_text(render(result))
    return report


def main() -> None:
    """Command-line entry point: ``python -m fraud_ml.eda``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    args = parser.parse_args()
    print(f"wrote {eda(load_params(args.params))}")


if __name__ == "__main__":
    main()
