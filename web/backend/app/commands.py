"""Turns a validated UI request into a chemprop CLI argument vector.

Everything the UI sends is already constrained by the pydantic schemas (enums for anything that
reaches a ``choices=`` flag, bounded numbers elsewhere), and column names are checked against the
uploaded file's real header before we get here. The argv is passed to ``subprocess`` as a list, so
no shell parses it.
"""

from __future__ import annotations

from pathlib import Path

from .schemas import PredictRequest, TrainRequest

# Metrics that only make sense for some task types; the UI filters too, but the server decides.
# Ordered as a chemist would reach for them, not alphabetically — the UI shows them in this order.
REGRESSION_METRICS = ("rmse", "mae", "mse", "r2", "bounded-rmse", "bounded-mae", "bounded-mse")
BINARY_METRICS = ("roc", "prc", "accuracy", "f1", "binary-mcc")
MULTICLASS_METRICS = ("accuracy", "f1", "multiclass-mcc")

UNCERTAINTY_BY_TASK: dict[str, set[str]] = {
    "regression": {"none", "ensemble", "dropout"},
    "regression-mve": {"none", "mve", "ensemble", "dropout"},
    "regression-evidential": {
        "none",
        "evidential-total",
        "evidential-epistemic",
        "evidential-aleatoric",
        "ensemble",
        "dropout",
    },
    "regression-quantile": {"none", "quantile-regression", "ensemble", "dropout"},
    "classification": {"none", "classification", "ensemble", "dropout"},
    "classification-dirichlet": {"none", "classification-dirichlet", "ensemble", "dropout"},
    "multiclass": {"none", "ensemble", "dropout"},
    "multiclass-dirichlet": {"none", "multiclass-dirichlet", "ensemble", "dropout"},
}


def allowed_metrics(task_type: str) -> tuple[str, ...]:
    if task_type.startswith("regression"):
        return REGRESSION_METRICS
    if task_type.startswith("multiclass"):
        return MULTICLASS_METRICS
    return BINARY_METRICS


def build_train_argv(req: TrainRequest, data_path: Path, output_dir: Path) -> list[str]:
    bad = set(req.metrics) - set(allowed_metrics(req.task_type))
    if bad:
        raise ValueError(f"Metrics {sorted(bad)} are not valid for task type '{req.task_type}'")

    argv: list[str] = [
        "train",
        "--data-path",
        str(data_path),
        "--output-dir",
        str(output_dir),
        "--smiles-columns",
        *req.smiles_columns,
        "--target-columns",
        *req.target_columns,
        "--task-type",
        req.task_type,
        "--message-hidden-dim",
        str(req.message_hidden_dim),
        "--depth",
        str(req.depth),
        "--ffn-hidden-dim",
        str(req.ffn_hidden_dim),
        "--ffn-num-layers",
        str(req.ffn_num_layers),
        "--dropout",
        str(req.dropout),
        "--aggregation",
        req.aggregation,
        "--epochs",
        str(req.epochs),
        "--warmup-epochs",
        str(req.warmup_epochs),
        "--batch-size",
        str(req.batch_size),
        "--init-lr",
        str(req.init_lr),
        "--max-lr",
        str(req.max_lr),
        "--final-lr",
        str(req.final_lr),
        "--ensemble-size",
        str(req.ensemble_size),
        "--split",
        req.split_type,
        "--split-sizes",
        *[str(s) for s in req.split_sizes],
        "--data-seed",
        str(req.data_seed),
        "--num-workers",
        str(req.num_workers),
    ]

    if req.batch_norm:
        argv.append("--batch-norm")
    if req.patience is not None:
        argv += ["--patience", str(req.patience)]
    if req.metrics:
        argv += ["--metrics", *req.metrics]
    if req.task_type.startswith("multiclass"):
        argv += ["--multiclass-num-classes", str(req.multiclass_num_classes)]
    if req.save_test_predictions:
        argv.append("--save-smiles-splits")

    return argv


def build_predict_argv(
    req: PredictRequest,
    test_path: Path,
    model_paths: list[Path],
    output_path: Path,
    task_type: str | None,
) -> list[str]:
    if req.uncertainty_method != "none":
        allowed = UNCERTAINTY_BY_TASK.get(task_type or "", set())
        if allowed and req.uncertainty_method not in allowed:
            raise ValueError(
                f"Uncertainty method '{req.uncertainty_method}' is not available for a "
                f"'{task_type}' model"
            )
        if req.uncertainty_method == "ensemble" and len(model_paths) < 2:
            raise ValueError("Ensemble uncertainty needs a model with at least 2 checkpoints")

    argv: list[str] = [
        "predict",
        "--test-path",
        str(test_path),
        "--output",
        str(output_path),
        "--model-paths",
        *[str(p) for p in model_paths],
        "--smiles-columns",
        *req.smiles_columns,
        "--batch-size",
        str(req.batch_size),
        "--num-workers",
        str(req.num_workers),
    ]
    if req.uncertainty_method != "none":
        argv += ["--uncertainty-method", req.uncertainty_method]
    if req.drop_extra_columns:
        argv.append("--drop-extra-columns")
    return argv
