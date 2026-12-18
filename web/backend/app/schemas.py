"""Request/response models. These mirror a deliberately small subset of the chemprop CLI."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

TaskType = Literal[
    "regression",
    "regression-mve",
    "regression-evidential",
    "regression-quantile",
    "classification",
    "classification-dirichlet",
    "multiclass",
    "multiclass-dirichlet",
]

SplitType = Literal[
    "random",
    "scaffold_balanced",
    "random_with_repeated_smiles",
    "kennard_stone",
    "kmeans",
]

Aggregation = Literal["mean", "sum", "norm"]

Metric = Literal[
    "mse",
    "mae",
    "rmse",
    "bounded-mse",
    "bounded-mae",
    "bounded-rmse",
    "r2",
    "binary-mcc",
    "multiclass-mcc",
    "roc",
    "prc",
    "accuracy",
    "f1",
]

MoleculeFeaturizer = Literal[
    "rdkit_2d",
    "v1_rdkit_2d",
    "v1_rdkit_2d_normalized",
    "morgan_binary",
    "morgan_count",
    "charge",
]

# npz files that can be attached to a dataset. The keys match chemprop's CLI flags.
AttachmentKind = Literal[
    "descriptors",
    "atom_features",
    "atom_descriptors",
    "bond_features",
    "bond_descriptors",
]

ATTACHMENT_FLAGS: dict[str, str] = {
    "descriptors": "--descriptors-path",
    "atom_features": "--atom-features-path",
    "atom_descriptors": "--atom-descriptors-path",
    "bond_features": "--bond-features-path",
    "bond_descriptors": "--bond-descriptors-path",
}

SEARCH_PARAMETER_KEYWORDS = (
    "basic",
    "learning_rate",
    "all",
    "activation",
    "aggregation",
    "aggregation_norm",
    "batch_size",
    "depth",
    "dropout",
    "ffn_hidden_dim",
    "ffn_num_layers",
    "final_lr",
    "final_lr_ratio",
    "init_lr",
    "init_lr_ratio",
    "max_lr",
    "message_hidden_dim",
    "warmup_epochs",
)

SearchParameter = Literal[
    "basic",
    "learning_rate",
    "all",
    "activation",
    "aggregation",
    "aggregation_norm",
    "batch_size",
    "depth",
    "dropout",
    "ffn_hidden_dim",
    "ffn_num_layers",
    "final_lr",
    "final_lr_ratio",
    "init_lr",
    "init_lr_ratio",
    "max_lr",
    "message_hidden_dim",
    "warmup_epochs",
]

SearchAlgorithm = Literal["random", "hyperopt", "optuna"]
TrialScheduler = Literal["FIFO", "AsyncHyperBand"]

UncertaintyMethod = Literal[
    "none",
    "mve",
    "ensemble",
    "classification",
    "evidential-total",
    "evidential-epistemic",
    "evidential-aleatoric",
    "dropout",
    "quantile-regression",
]


class Featurization(BaseModel):
    """Extra descriptors and features layered on top of the learned representation.

    A model must be *used* the way it was trained, so this is stored on the model record and the
    predict form starts from the stored copy rather than from blank defaults.
    """

    molecule_featurizers: list[MoleculeFeaturizer] = Field(default_factory=list)
    # Numeric columns that are already in the uploaded CSV (temperature, % fluorination, ...).
    descriptors_columns: list[str] = Field(default_factory=list)
    # Uploaded .npz files, keyed by the kind of feature they carry: kind -> attachment id.
    attachments: dict[AttachmentKind, str] = Field(default_factory=dict)

    no_descriptor_scaling: bool = False
    no_atom_feature_scaling: bool = False
    no_atom_descriptor_scaling: bool = False
    no_bond_feature_scaling: bool = False
    no_bond_descriptor_scaling: bool = False

    @field_validator("molecule_featurizers", "descriptors_columns")
    @classmethod
    def _no_duplicates(cls, v: list[str]) -> list[str]:
        cleaned = [s.strip() for s in v if s and s.strip()]
        if len(cleaned) != len(set(cleaned)):
            raise ValueError("Duplicate entries")
        return cleaned


class TrainRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    dataset_id: str
    smiles_columns: list[str] = Field(min_length=1)
    target_columns: list[str] = Field(min_length=1)
    task_type: TaskType = "regression"

    # architecture
    message_hidden_dim: int = Field(default=300, ge=8, le=4096)
    depth: int = Field(default=3, ge=1, le=10)
    ffn_hidden_dim: int = Field(default=300, ge=8, le=4096)
    ffn_num_layers: int = Field(default=1, ge=1, le=6)
    dropout: float = Field(default=0.0, ge=0.0, le=0.9)
    aggregation: Aggregation = "mean"
    batch_norm: bool = False

    # optimisation
    epochs: int = Field(default=50, ge=1, le=2000)
    warmup_epochs: int = Field(default=2, ge=0, le=1000)
    batch_size: int = Field(default=64, ge=1, le=4096)
    init_lr: float = Field(default=1e-4, gt=0, le=1.0)
    max_lr: float = Field(default=1e-3, gt=0, le=1.0)
    final_lr: float = Field(default=1e-4, gt=0, le=1.0)
    patience: int | None = Field(default=None, ge=1, le=1000)
    ensemble_size: int = Field(default=1, ge=1, le=10)

    # data splitting
    split_type: SplitType = "random"
    split_sizes: list[float] = Field(default=[0.8, 0.1, 0.1], min_length=3, max_length=3)
    data_seed: int = Field(default=0, ge=0)

    # extras
    multiclass_num_classes: int = Field(default=3, ge=3, le=100)
    metrics: list[Metric] = Field(default_factory=list)
    num_workers: int = Field(default=0, ge=0, le=16)
    save_test_predictions: bool = True

    featurization: Featurization = Field(default_factory=Featurization)

    @model_validator(mode="after")
    def _epochs_exceed_warmup(self) -> "TrainRequest":
        # chemprop rejects this combination itself; catching it here keeps the user in the form.
        if self.epochs <= self.warmup_epochs:
            raise ValueError(
                f"Epochs ({self.epochs}) must be greater than warm-up epochs ({self.warmup_epochs})"
            )
        return self

    @field_validator("split_sizes")
    @classmethod
    def _sizes_sum_to_one(cls, v: list[float]) -> list[float]:
        if any(s < 0 for s in v):
            raise ValueError("Split sizes must not be negative")
        if abs(sum(v) - 1.0) > 1e-6:
            raise ValueError("Split sizes must sum to 1")
        if v[0] <= 0:
            raise ValueError("The training split must be greater than 0")
        return v

    @field_validator("smiles_columns", "target_columns")
    @classmethod
    def _no_blank_names(cls, v: list[str]) -> list[str]:
        cleaned = [s.strip() for s in v if s and s.strip()]
        if len(cleaned) != len(set(cleaned)):
            raise ValueError("Duplicate column names")
        return cleaned


class PredictRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    dataset_id: str
    model_id: str
    smiles_columns: list[str] = Field(min_length=1)
    uncertainty_method: UncertaintyMethod = "none"
    batch_size: int = Field(default=64, ge=1, le=4096)
    num_workers: int = Field(default=0, ge=0, le=16)
    drop_extra_columns: bool = False

    featurization: Featurization = Field(default_factory=Featurization)


class HpoptRequest(TrainRequest):
    """A hyperparameter search. The train fields are the starting point and the fixed parts."""

    search_parameter_keywords: list[SearchParameter] = Field(default=["basic"], min_length=1)
    raytune_num_samples: int = Field(default=10, ge=1, le=1000)
    raytune_search_algorithm: SearchAlgorithm = "hyperopt"
    raytune_trial_scheduler: TrialScheduler = "FIFO"
    raytune_num_cpus: int | None = Field(default=None, ge=1, le=256)
    raytune_num_gpus: int | None = Field(default=None, ge=0, le=16)
    raytune_max_concurrent_trials: int | None = Field(default=None, ge=1, le=64)
    raytune_grace_period: int = Field(default=10, ge=1, le=1000)
    raytune_reduction_factor: int = Field(default=2, ge=2, le=10)
    hyperopt_n_initial_points: int | None = Field(default=None, ge=1, le=1000)
    hyperopt_random_state_seed: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _grace_period_fits_epochs(self) -> "HpoptRequest":
        # AsyncHyperBand stops trials early; a grace period longer than the run never triggers.
        if self.raytune_trial_scheduler == "AsyncHyperBand" and self.raytune_grace_period > self.epochs:
            raise ValueError(
                f"The grace period ({self.raytune_grace_period}) must not exceed the number of "
                f"epochs ({self.epochs})"
            )
        return self


class AttachmentOut(BaseModel):
    id: str
    dataset_id: str
    kind: str
    filename: str
    n_rows: int
    n_features: int | None
    created_at: str


class DatasetOut(BaseModel):
    id: str
    name: str
    filename: str
    n_rows: int
    columns: list[str]
    created_at: str


class ModelOut(BaseModel):
    id: str
    name: str
    source: str
    task_type: str | None
    smiles_columns: list[str]
    target_columns: list[str]
    n_models: int
    featurization: dict[str, Any] | None
    test_metrics: dict[str, float] | None
    train_job_id: str | None
    created_at: str


class JobOut(BaseModel):
    id: str
    kind: str
    name: str
    status: str
    params: dict[str, Any]
    argv: list[str]
    dataset_id: str | None
    model_id: str | None
    error: str | None
    created_at: str
    started_at: str | None
    finished_at: str | None
