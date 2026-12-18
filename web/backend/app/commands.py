"""Turns a validated UI request into a chemprop CLI argument vector.

Everything the UI sends is already constrained by the pydantic schemas (enums for anything that
reaches a ``choices=`` flag, bounded numbers elsewhere), and column names are checked against the
uploaded file's real header before we get here. The argv is passed to ``subprocess`` as a list, so
no shell parses it.
"""

from __future__ import annotations

from pathlib import Path

from .schemas import ATTACHMENT_FLAGS, Featurization, HpoptRequest, PredictRequest, TrainRequest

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


# The scaling flags only mean something when the matching input is actually supplied, so each is
# gated on its source rather than emitted whenever the box happens to be ticked.
_SCALING_FLAGS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("no_descriptor_scaling", "--no-descriptor-scaling", ("descriptors",)),
    ("no_atom_feature_scaling", "--no-atom-feature-scaling", ("atom_features",)),
    ("no_atom_descriptor_scaling", "--no-atom-descriptor-scaling", ("atom_descriptors",)),
    ("no_bond_feature_scaling", "--no-bond-feature-scaling", ("bond_features",)),
    ("no_bond_descriptor_scaling", "--no-bond-descriptor-scaling", ("bond_descriptors",)),
)


def build_featurization_argv(
    feat: Featurization, attachment_paths: dict[str, Path], available_columns: list[str] | None = None
) -> list[str]:
    """Flags shared by train, predict and hpopt.

    ``attachment_paths`` maps an attachment kind to the npz file on disk; a kind named in
    ``feat.attachments`` but missing here is a caller bug, so it raises rather than silently
    training a different model than the user asked for.
    """
    if available_columns is not None:
        missing = [c for c in feat.descriptors_columns if c not in available_columns]
        if missing:
            raise ValueError(f"Descriptor columns not in the dataset: {', '.join(missing)}")

    argv: list[str] = []
    if feat.molecule_featurizers:
        argv += ["--molecule-featurizers", *feat.molecule_featurizers]
    if feat.descriptors_columns:
        argv += ["--descriptors-columns", *feat.descriptors_columns]

    for kind in feat.attachments:
        path = attachment_paths.get(kind)
        if path is None:
            raise ValueError(f"No uploaded file was found for the '{kind}' attachment")
        argv += [ATTACHMENT_FLAGS[kind], str(path)]

    for attr, flag, needs in _SCALING_FLAGS:
        if getattr(feat, attr) and any(k in feat.attachments for k in needs):
            argv.append(flag)
    # Molecule featurizers and CSV columns both land in the per-datapoint descriptor block, so
    # they honour --no-descriptor-scaling as well.
    if (
        feat.no_descriptor_scaling
        and "--no-descriptor-scaling" not in argv
        and (feat.molecule_featurizers or feat.descriptors_columns)
    ):
        argv.append("--no-descriptor-scaling")

    return argv


def build_train_argv(
    req: TrainRequest,
    data_path: Path,
    output_dir: Path,
    attachment_paths: dict[str, Path] | None = None,
    available_columns: list[str] | None = None,
) -> list[str]:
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

    argv += build_featurization_argv(
        req.featurization, attachment_paths or {}, available_columns
    )

    return argv


def build_hpopt_argv(
    req: HpoptRequest,
    data_path: Path,
    output_dir: Path,
    attachment_paths: dict[str, Path] | None = None,
    available_columns: list[str] | None = None,
) -> list[str]:
    """``chemprop hpopt`` takes every train flag, plus the search itself."""
    argv = build_train_argv(req, data_path, output_dir, attachment_paths, available_columns)
    argv[0] = "hpopt"
    argv += [
        "--hpopt-save-dir",
        str(output_dir),
        "--search-parameter-keywords",
        *req.search_parameter_keywords,
        "--raytune-num-samples",
        str(req.raytune_num_samples),
        "--raytune-search-algorithm",
        req.raytune_search_algorithm,
        "--raytune-trial-scheduler",
        req.raytune_trial_scheduler,
    ]
    if req.raytune_trial_scheduler == "AsyncHyperBand":
        argv += [
            "--raytune-grace-period",
            str(req.raytune_grace_period),
            "--raytune-reduction-factor",
            str(req.raytune_reduction_factor),
        ]
    if req.raytune_num_cpus is not None:
        argv += ["--raytune-num-cpus", str(req.raytune_num_cpus)]
    if req.raytune_num_gpus is not None:
        argv += ["--raytune-num-gpus", str(req.raytune_num_gpus)]
    if req.raytune_max_concurrent_trials is not None:
        argv += ["--raytune-max-concurrent-trials", str(req.raytune_max_concurrent_trials)]
    if req.raytune_search_algorithm == "hyperopt":
        if req.hyperopt_n_initial_points is not None:
            argv += ["--hyperopt-n-initial-points", str(req.hyperopt_n_initial_points)]
        if req.hyperopt_random_state_seed is not None:
            argv += ["--hyperopt-random-state-seed", str(req.hyperopt_random_state_seed)]
    return argv


def build_predict_argv(
    req: PredictRequest,
    test_path: Path,
    model_paths: list[Path],
    output_path: Path,
    task_type: str | None,
    attachment_paths: dict[str, Path] | None = None,
    available_columns: list[str] | None = None,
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

    argv += build_featurization_argv(
        req.featurization, attachment_paths or {}, available_columns
    )
    return argv
