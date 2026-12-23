"""API tests. These never launch a real training run - the queue is checked, not chemprop itself."""

from __future__ import annotations

import io
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CSV = b"smiles,logP,active\nCCO,-0.31,1\nc1ccccc1,2.13,0\nCC(=O)O,-0.17,1\nFC(F)(F)CO,0.35,0\n"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEMPROP_UI_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CHEMPROP_UI_STATIC_DIR", str(tmp_path / "no-frontend"))
    for mod in [m for m in list(sys.modules) if m.startswith("app")]:
        del sys.modules[mod]
    from app.main import app, runner
    from fastapi.testclient import TestClient

    monkeypatch.setattr(runner, "start", lambda: None)
    monkeypatch.setattr(runner, "shutdown", lambda: None)
    with TestClient(app) as c:
        yield c


def upload(client, content: bytes = CSV, filename: str = "solubility.csv"):
    return client.post(
        "/api/datasets",
        files={"file": (filename, io.BytesIO(content), "text/csv")},
        data={"name": "Solubility"},
    )


def test_healthz(client):
    assert client.get("/healthz").json() == {"status": "ok"}


def test_meta_lists_choices(client):
    meta = client.get("/api/meta").json()
    assert "regression" in meta["task_types"]
    assert "rmse" in meta["metrics_by_task"]["regression"]
    assert "roc" in meta["metrics_by_task"]["classification"]


def test_upload_and_inspect_dataset(client):
    r = upload(client)
    assert r.status_code == 201, r.text
    dataset = r.json()
    assert dataset["columns"] == ["smiles", "logP", "active"]
    assert dataset["n_rows"] == 4

    detail = client.get(f"/api/datasets/{dataset['id']}").json()
    profile = {c["name"]: c for c in detail["profile"]}
    assert profile["smiles"]["looks_like_smiles"] is True
    assert profile["logP"]["kind"] == "numeric"
    assert profile["active"]["kind"] == "binary"
    assert len(detail["preview"]["rows"]) == 4


@pytest.mark.parametrize(
    "content,message",
    [
        (b"", "empty"),
        (b"smiles,logP\n", "no data rows"),
        (b"smiles,smiles\nCCO,CCO\n", "duplicate"),
        (b"smiles;logP\nCCO;1.0\n", "delimiter"),
    ],
)
def test_bad_uploads_are_rejected(client, content, message):
    r = upload(client, content)
    assert r.status_code == 422
    assert message in r.json()["detail"].lower()


def test_train_job_is_queued_with_expected_argv(client):
    dataset = upload(client).json()
    r = client.post(
        "/api/train",
        json={
            "name": "logP baseline",
            "dataset_id": dataset["id"],
            "smiles_columns": ["smiles"],
            "target_columns": ["logP"],
            "task_type": "regression",
            "epochs": 5,
            "metrics": ["rmse", "mae"],
        },
    )
    assert r.status_code == 201, r.text
    job = r.json()
    assert job["status"] == "queued"
    argv = job["argv"]
    assert argv[0] == "train"
    assert argv[argv.index("--target-columns") + 1] == "logP"
    assert argv[argv.index("--epochs") + 1] == "5"
    assert argv[argv.index("--metrics") + 1 : argv.index("--metrics") + 3] == ["rmse", "mae"]
    assert "--multiclass-num-classes" not in argv


def test_train_rejects_unknown_columns(client):
    dataset = upload(client).json()
    r = client.post(
        "/api/train",
        json={
            "name": "bad",
            "dataset_id": dataset["id"],
            "smiles_columns": ["smiles"],
            "target_columns": ["not_a_column"],
        },
    )
    assert r.status_code == 422
    assert "not_a_column" in r.json()["detail"]


def test_train_rejects_metric_that_does_not_fit_the_task(client):
    dataset = upload(client).json()
    r = client.post(
        "/api/train",
        json={
            "name": "bad metric",
            "dataset_id": dataset["id"],
            "smiles_columns": ["smiles"],
            "target_columns": ["active"],
            "task_type": "classification",
            "metrics": ["rmse"],
        },
    )
    assert r.status_code == 422
    assert "rmse" in r.json()["detail"]


def test_train_rejects_split_sizes_that_do_not_sum_to_one(client):
    dataset = upload(client).json()
    r = client.post(
        "/api/train",
        json={
            "name": "bad split",
            "dataset_id": dataset["id"],
            "smiles_columns": ["smiles"],
            "target_columns": ["logP"],
            "split_sizes": [0.9, 0.2, 0.1],
        },
    )
    assert r.status_code == 422


def test_predict_requires_a_known_model(client):
    dataset = upload(client).json()
    r = client.post(
        "/api/predict",
        json={
            "name": "run",
            "dataset_id": dataset["id"],
            "model_id": "does-not-exist",
            "smiles_columns": ["smiles"],
        },
    )
    assert r.status_code == 404


def test_predict_argv_from_an_uploaded_checkpoint(client, tmp_path):
    dataset = upload(client).json()
    model = client.post(
        "/api/models",
        files={
            "file": ("model.pt", io.BytesIO(b"not-a-real-checkpoint"), "application/octet-stream")
        },
        data={
            "name": "logP v1",
            "task_type": "regression-mve",
            "smiles_columns": '["smiles"]',
            "target_columns": '["logP"]',
        },
    ).json()

    r = client.post(
        "/api/predict",
        json={
            "name": "screen",
            "dataset_id": dataset["id"],
            "model_id": model["id"],
            "smiles_columns": ["smiles"],
            "uncertainty_method": "mve",
        },
    )
    assert r.status_code == 201, r.text
    argv = r.json()["argv"]
    assert argv[0] == "predict"
    assert argv[argv.index("--uncertainty-method") + 1] == "mve"

    # the model was trained on one SMILES column, so two is a mismatch
    bad = client.post(
        "/api/predict",
        json={
            "name": "screen",
            "dataset_id": dataset["id"],
            "model_id": model["id"],
            "smiles_columns": ["smiles", "active"],
        },
    )
    assert bad.status_code == 422
    assert "1 SMILES column" in bad.json()["detail"]

    # and evidential uncertainty does not exist for an mve model
    wrong_unc = client.post(
        "/api/predict",
        json={
            "name": "screen",
            "dataset_id": dataset["id"],
            "model_id": model["id"],
            "smiles_columns": ["smiles"],
            "uncertainty_method": "evidential-total",
        },
    )
    assert wrong_unc.status_code == 422
    assert "not available" in wrong_unc.json()["detail"]


def test_cancel_a_queued_job(client):
    dataset = upload(client).json()
    job = client.post(
        "/api/train",
        json={
            "name": "to cancel",
            "dataset_id": dataset["id"],
            "smiles_columns": ["smiles"],
            "target_columns": ["logP"],
        },
    ).json()
    r = client.post(f"/api/jobs/{job['id']}/cancel")
    assert r.status_code == 200
    assert r.json()["status"] == "cancelled"
    assert client.delete(f"/api/jobs/{job['id']}").status_code == 204


def test_deleting_a_dataset_removes_the_file(client):
    dataset = upload(client).json()
    path = Path(dataset["path"])
    assert path.exists()
    assert client.delete(f"/api/datasets/{dataset['id']}").status_code == 204
    assert not path.exists()
    assert client.get(f"/api/datasets/{dataset['id']}").status_code == 404


def test_token_protects_the_api(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEMPROP_UI_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CHEMPROP_UI_STATIC_DIR", str(tmp_path / "no-frontend"))
    monkeypatch.setenv("CHEMPROP_UI_TOKEN", "s3cret")
    for mod in [m for m in list(sys.modules) if m.startswith("app")]:
        del sys.modules[mod]
    from app.main import app, runner
    from fastapi.testclient import TestClient

    monkeypatch.setattr(runner, "start", lambda: None)
    monkeypatch.setattr(runner, "shutdown", lambda: None)
    with TestClient(app) as c:
        assert c.get("/api/datasets").status_code == 401
        assert c.get("/api/auth/status").json() == {"auth_required": True, "authenticated": False}
        assert c.post("/api/auth/login", json={"token": "wrong"}).status_code == 401
        assert c.post("/api/auth/login", json={"token": "s3cret"}).status_code == 200
        assert c.get("/api/datasets").status_code == 200
        assert c.get("/api/auth/status").json()["authenticated"] is True


def test_dry_run_returns_the_command_without_queueing(client):
    dataset = upload(client).json()
    body = {
        "name": "preview",
        "dataset_id": dataset["id"],
        "smiles_columns": ["smiles"],
        "target_columns": ["logP"],
        "epochs": 10,
    }
    r = client.post("/api/train?dry_run=true", json=body)
    assert r.status_code == 201, r.text
    assert r.json()["argv"][0] == "train"
    assert "id" not in r.json()
    assert client.get("/api/jobs").json() == []


def test_dry_run_reports_invalid_combinations(client):
    dataset = upload(client).json()
    r = client.post(
        "/api/train?dry_run=true",
        json={
            "name": "preview",
            "dataset_id": dataset["id"],
            "smiles_columns": ["smiles"],
            "target_columns": ["logP"],
            "epochs": 2,
            "warmup_epochs": 2,
        },
    )
    assert r.status_code == 422
    assert "warm-up" in r.json()["detail"][0]["msg"]
