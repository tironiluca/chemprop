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
