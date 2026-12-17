"""Reads a finished training run's output directory into something the UI can plot.

Chemprop writes ``test_predictions.csv`` with the *predicted* values under the target column's own
name, and the observed values stay in the input CSV. ``splits.json`` holds the row indices of each
split, so the two are joined on those.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

MAX_POINTS = 5000


class ResultsError(ValueError):
    """The run did not write what we need to build the plot."""


def _test_indices(output_dir: Path, replicate: int = 0) -> list[int]:
    splits_file = output_dir / "splits.json"
    if not splits_file.exists():
        raise ResultsError("This run did not write splits.json, so observed values cannot be matched")
    splits = json.loads(splits_file.read_text())
    if not isinstance(splits, list) or replicate >= len(splits):
        raise ResultsError("splits.json does not contain this replicate")
    return [int(i) for i in splits[replicate].get("test", [])]


def parity_data(
    output_dir: Path,
    data_path: Path,
    smiles_columns: list[str],
    target_columns: list[str],
    replicate: int = 0,
) -> dict[str, Any]:
    """Observed vs predicted for each target, plus the SMILES for tooltips."""
    pred_files = sorted((output_dir).glob("model_*/test_predictions.csv"))
    if not pred_files:
        raise ResultsError("This run did not write test predictions")

    test_idx = _test_indices(output_dir, replicate)
    if not test_idx:
        raise ResultsError("The test split is empty, so there is nothing to plot")

    source = pd.read_csv(data_path, encoding="utf-8-sig")
    observed = source.iloc[test_idx].reset_index(drop=True)
    predicted = pd.read_csv(pred_files[0], encoding="utf-8-sig")

    if len(observed) != len(predicted):
        raise ResultsError(
            f"The test split has {len(observed)} rows but {len(predicted)} were predicted"
        )

    key = smiles_columns[0] if smiles_columns else None
    if key and key in observed.columns and key in predicted.columns:
        if (observed[key].astype(str) != predicted[key].astype(str)).any():
            # Row order normally matches the test split; never pair rows up by guesswork.
            raise ResultsError(
                "The predicted rows do not line up with the test split, so observed and predicted "
                "values cannot be paired"
            )

    series = []
    for target in target_columns:
        if target not in observed.columns or target not in predicted.columns:
            continue
        pair = pd.DataFrame(
            {
                "observed": pd.to_numeric(observed[target], errors="coerce"),
                "predicted": pd.to_numeric(predicted[target], errors="coerce"),
                "smiles": observed[key].astype(str) if key in observed.columns else "",
            }
        ).dropna(subset=["observed", "predicted"])
        if len(pair) > MAX_POINTS:
            pair = pair.sample(MAX_POINTS, random_state=0).sort_index()
        series.append(
            {
                "target": target,
                "n": int(len(pair)),
                "points": pair.to_dict("records"),
            }
        )

    if not series:
        raise ResultsError("None of the target columns were found in both files")

    return {"n_models": len(pred_files), "series": series}


def residual_histogram(points: list[dict[str, float]], bins: int = 24) -> dict[str, Any]:
    """Binned (predicted - observed), for the error-distribution chart."""
    if not points:
        return {"bins": [], "counts": []}
    residuals = pd.Series([p["predicted"] - p["observed"] for p in points])
    counts, edges = pd.cut(residuals, bins=bins, retbins=True)
    binned = counts.value_counts(sort=False)
    return {
        "bins": [round((edges[i] + edges[i + 1]) / 2, 4) for i in range(len(edges) - 1)],
        "counts": [int(c) for c in binned],
    }


def training_curve(output_dir: Path) -> list[dict[str, Any]]:
    """Per-epoch losses from the Lightning CSV logger, when TensorBoard was unavailable."""
    out: list[dict[str, Any]] = []
    for metrics_file in sorted(output_dir.glob("model_*/trainer_logs/*/metrics.csv")):
        df = pd.read_csv(metrics_file)
        if "epoch" not in df.columns:
            continue
        keep = [c for c in ("train_loss_epoch", "val_loss") if c in df.columns]
        if not keep:
            continue
        rows = (
            df.groupby("epoch")[keep]
            .mean()
            .reset_index()
            .round(6)
            .astype(object)
            .where(lambda d: d.notna(), None)
        )
        out.append(
            {
                "model": metrics_file.parts[-4],
                "epochs": rows.to_dict("records"),
            }
        )
    return out
