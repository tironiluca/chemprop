"""API tests. These never launch a real training run - the queue is checked, not chemprop itself."""

from __future__ import annotations

import io
import os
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
    from fastapi.testclient import TestClient

    from app.main import app, runner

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
        files={"file": ("model.pt", io.BytesIO(b"not-a-real-checkpoint"), "application/octet-stream")},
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
    from fastapi.testclient import TestClient

    from app.main import app, runner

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


# --- descriptors and features ----------------------------------------------------------------
def npz_bytes(*arrays) -> bytes:
    import numpy as np

    buf = io.BytesIO()
    np.savez(buf, *arrays)
    return buf.getvalue()


def attach(client, dataset_id: str, content: bytes, kind: str, filename: str = "x.npz"):
    return client.post(
        f"/api/datasets/{dataset_id}/attachments",
        files={"file": (filename, io.BytesIO(content), "application/octet-stream")},
        data={"kind": kind},
    )


def test_meta_lists_featurization_and_search_choices(client):
    meta = client.get("/api/meta").json()
    assert "rdkit_2d" in meta["molecule_featurizers"]
    kinds = {k["kind"]: k for k in meta["attachment_kinds"]}
    assert kinds["descriptors"]["per_datapoint"] is True
    assert kinds["atom_features"]["per_datapoint"] is False
    assert "basic" in meta["search_parameters"]
    assert "random" in meta["search_algorithms"]
    assert isinstance(meta["hpopt_concurrency_cap"], bool)


def test_descriptor_attachment_roundtrip(client):
    import numpy as np

    dataset = upload(client).json()
    r = attach(client, dataset["id"], npz_bytes(np.zeros((4, 3))), "descriptors")
    assert r.status_code == 201, r.text
    attachment = r.json()
    assert (attachment["n_rows"], attachment["n_features"]) == (4, 3)

    detail = client.get(f"/api/datasets/{dataset['id']}").json()
    assert [a["id"] for a in detail["attachments"]] == [attachment["id"]]

    path = Path(attachment["path"])
    assert path.exists()
    assert client.delete(f"/api/attachments/{attachment['id']}").status_code == 204
    assert not path.exists()


def test_attachment_row_count_must_match_dataset(client):
    import numpy as np

    dataset = upload(client).json()
    r = attach(client, dataset["id"], npz_bytes(np.zeros((3, 2))), "descriptors")
    assert r.status_code == 422
    assert "3 datapoints" in r.json()["detail"] and "4 rows" in r.json()["detail"]


def test_atom_features_need_one_array_per_datapoint(client):
    import numpy as np

    dataset = upload(client).json()
    # A single 2D array is the datapoint-descriptor layout, not the atom-feature one.
    r = attach(client, dataset["id"], npz_bytes(np.zeros((4, 3))), "atom_features")
    assert r.status_code == 422
    assert "wrong" in r.json()["detail"]

    ok = attach(client, dataset["id"], npz_bytes(*[np.zeros((5, 2))] * 4), "atom_features")
    assert ok.status_code == 201, ok.text
    assert ok.json()["n_features"] == 2


def test_attachment_rejects_ragged_feature_widths(client):
    import numpy as np

    dataset = upload(client).json()
    arrays = [np.zeros((5, 2)), np.zeros((4, 3)), np.zeros((6, 2)), np.zeros((3, 2))]
    r = attach(client, dataset["id"], npz_bytes(*arrays), "bond_features")
    assert r.status_code == 422
    assert "same number of features" in r.json()["detail"]


def test_attachment_rejects_non_npz(client):
    dataset = upload(client).json()
    r = attach(client, dataset["id"], b"not an archive", "descriptors", filename="x.npz")
    assert r.status_code == 422
    assert ".npz" in r.json()["detail"]

    wrong_suffix = attach(client, dataset["id"], npz_bytes(), "descriptors", filename="x.csv")
    assert wrong_suffix.status_code == 422


def train_body(dataset_id: str, **extra):
    return {
        "name": "run",
        "dataset_id": dataset_id,
        "smiles_columns": ["smiles"],
        "target_columns": ["logP"],
        "epochs": 5,
        **extra,
    }


def test_train_argv_includes_featurization(client):
    import numpy as np

    dataset = upload(client).json()
    attachment = attach(client, dataset["id"], npz_bytes(np.zeros((4, 3))), "descriptors").json()
    r = client.post(
        "/api/train?dry_run=true",
        json=train_body(
            dataset["id"],
            featurization={
                "molecule_featurizers": ["rdkit_2d", "charge"],
                "descriptors_columns": ["active"],
                "attachments": {"descriptors": attachment["id"]},
                "no_descriptor_scaling": True,
            },
        ),
    )
    assert r.status_code == 201, r.text
    argv = r.json()["argv"]
    assert argv[argv.index("--molecule-featurizers") + 1 : argv.index("--molecule-featurizers") + 3] == [
        "rdkit_2d",
        "charge",
    ]
    assert argv[argv.index("--descriptors-columns") + 1] == "active"
    assert argv[argv.index("--descriptors-path") + 1] == attachment["path"]
    assert "--no-descriptor-scaling" in argv


def test_scaling_flag_is_dropped_without_a_matching_input(client):
    dataset = upload(client).json()
    r = client.post(
        "/api/train?dry_run=true",
        json=train_body(dataset["id"], featurization={"no_atom_feature_scaling": True}),
    )
    assert r.status_code == 201, r.text
    assert "--no-atom-feature-scaling" not in r.json()["argv"]


def test_train_rejects_unknown_descriptor_column(client):
    dataset = upload(client).json()
    r = client.post(
        "/api/train?dry_run=true",
        json=train_body(dataset["id"], featurization={"descriptors_columns": ["pressure"]}),
    )
    assert r.status_code == 422
    assert "pressure" in r.json()["detail"]


def test_train_rejects_an_attachment_from_another_dataset(client):
    import numpy as np

    first = upload(client).json()
    second = upload(client, filename="other.csv").json()
    attachment = attach(client, second["id"], npz_bytes(np.zeros((4, 3))), "descriptors").json()
    r = client.post(
        "/api/train?dry_run=true",
        json=train_body(
            first["id"], featurization={"attachments": {"descriptors": attachment["id"]}}
        ),
    )
    assert r.status_code == 422
    assert "different dataset" in r.json()["detail"]


# --- hyperparameter search --------------------------------------------------------------------
def test_hpopt_argv(client):
    dataset = upload(client).json()
    r = client.post(
        "/api/hpopt?dry_run=true",
        json=train_body(
            dataset["id"],
            search_parameter_keywords=["depth", "dropout"],
            raytune_num_samples=6,
            raytune_search_algorithm="random",
        ),
    )
    if r.status_code == 503:
        pytest.skip("Ray Tune is not installed")
    assert r.status_code == 201, r.text
    argv = r.json()["argv"]
    assert argv[0] == "hpopt"
    start = argv.index("--search-parameter-keywords") + 1
    assert argv[start : start + 2] == ["depth", "dropout"]
    assert "--hpopt-save-dir" in argv
    assert argv[argv.index("--raytune-num-samples") + 1] == "6"
    assert argv[argv.index("--raytune-search-algorithm") + 1] == "random"
    # the trial cap is only sent when asked for
    assert "--raytune-max-concurrent-trials" not in argv
    # hyperopt-only flags stay off when another algorithm is chosen
    assert "--hyperopt-n-initial-points" not in argv


def test_trial_cap_is_sent_when_chemprop_honours_it(client, monkeypatch):
    from app import main

    monkeypatch.setattr(main, "_hpopt_concurrency_cap_supported", lambda: True)
    dataset = upload(client).json()
    r = client.post(
        "/api/hpopt?dry_run=true",
        json=train_body(dataset["id"], raytune_max_concurrent_trials=2),
    )
    if r.status_code == 503:
        pytest.skip("Ray Tune is not installed")
    assert r.status_code == 201, r.text
    argv = r.json()["argv"]
    assert argv[argv.index("--raytune-max-concurrent-trials") + 1] == "2"


def test_trial_cap_alone_is_refused_when_chemprop_ignores_it(client, monkeypatch):
    """Queuing a search that silently drops the cap would be worse than saying so (chemprop#1402)."""
    from app import main

    monkeypatch.setattr(main, "_hpopt_concurrency_cap_supported", lambda: False)
    dataset = upload(client).json()
    r = client.post(
        "/api/hpopt?dry_run=true",
        json=train_body(dataset["id"], raytune_max_concurrent_trials=2),
    )
    assert r.status_code == 503
    assert "1402" in str(r.json()["detail"])

    # ... but with a CPU budget it still divides the resources, which is worth keeping
    r = client.post(
        "/api/hpopt?dry_run=true",
        json=train_body(dataset["id"], raytune_max_concurrent_trials=2, raytune_num_cpus=8),
    )
    if r.status_code == 503:
        pytest.skip("Ray Tune is not installed")
    assert r.status_code == 201, r.text
    assert "--raytune-max-concurrent-trials" in r.json()["argv"]

    # ... and a search that does not ask for a cap is unaffected
    r = client.post("/api/hpopt?dry_run=true", json=train_body(dataset["id"]))
    assert r.status_code == 201, r.text


def test_hpopt_grace_period_cannot_exceed_epochs(client):
    dataset = upload(client).json()
    r = client.post(
        "/api/hpopt?dry_run=true",
        json=train_body(
            dataset["id"],
            epochs=5,
            raytune_trial_scheduler="AsyncHyperBand",
            raytune_grace_period=10,
        ),
    )
    assert r.status_code == 422
    assert "grace period" in str(r.json()["detail"])


def test_hpopt_queues_a_job_of_its_own_kind(client):
    dataset = upload(client).json()
    r = client.post("/api/hpopt", json=train_body(dataset["id"], raytune_num_samples=2))
    if r.status_code == 503:
        pytest.skip("Ray Tune is not installed")
    assert r.status_code == 201, r.text
    job = r.json()
    assert job["kind"] == "hpopt" and job["status"] == "queued"
    assert [j["id"] for j in client.get("/api/jobs?kind=hpopt").json()] == [job["id"]]


def test_hpopt_results_need_a_finished_search(client):
    dataset = upload(client).json()
    r = client.post("/api/hpopt", json=train_body(dataset["id"]))
    if r.status_code == 503:
        pytest.skip("Ray Tune is not installed")
    job_id = r.json()["id"]
    assert client.get(f"/api/jobs/{job_id}/hpopt").status_code == 409


# --- predicting with a featurized model ---------------------------------------------------------
def test_predict_must_repeat_the_training_featurization(client, tmp_path):
    dataset = upload(client).json()
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"not a real checkpoint")
    model = client.post(
        "/api/models",
        files={"file": ("best.pt", io.BytesIO(checkpoint.read_bytes()), "application/octet-stream")},
        data={
            "name": "Trained elsewhere",
            "task_type": "regression",
            "smiles_columns": '["smiles"]',
            "target_columns": '["logP"]',
        },
    ).json()
    # An uploaded model carries no featurization, so asking for extras is refused ...
    mismatch = client.post(
        "/api/predict?dry_run=true",
        json={
            "name": "p",
            "dataset_id": dataset["id"],
            "model_id": model["id"],
            "smiles_columns": ["smiles"],
            "featurization": {"molecule_featurizers": ["rdkit_2d"]},
        },
    )
    assert mismatch.status_code == 422
    assert "molecule featurizers" in mismatch.json()["detail"]

    # ... and leaving them off is fine.
    plain = client.post(
        "/api/predict?dry_run=true",
        json={
            "name": "p",
            "dataset_id": dataset["id"],
            "model_id": model["id"],
            "smiles_columns": ["smiles"],
        },
    )
    assert plain.status_code == 201, plain.text
    assert "--molecule-featurizers" not in plain.json()["argv"]


def test_a_finished_search_registers_its_best_checkpoint(client, tmp_path):
    """The hook that turns a finished run into a model, exercised without running chemprop."""
    from app.db import new_id, now
    from app.main import db, on_job_finish

    dataset = upload(client).json()
    job_id = new_id()
    work_dir = tmp_path / "search"
    output = work_dir / "output"
    output.mkdir(parents=True)
    (output / "best_checkpoint.ckpt").write_bytes(b"checkpoint")
    (work_dir / "job.log").write_text("test/rmse: 0.4210\ntest/mae: tensor(0.3100)\n")

    db.insert(
        "jobs",
        {
            "id": job_id,
            "kind": "hpopt",
            "name": "Search",
            "status": "succeeded",
            "params": {
                "task_type": "regression",
                "smiles_columns": ["smiles"],
                "target_columns": ["logP"],
                "featurization": {
                    "molecule_featurizers": ["rdkit_2d"],
                    "descriptors_columns": [],
                    "attachments": {},
                },
            },
            "argv": ["hpopt"],
            "work_dir": str(work_dir),
            "dataset_id": dataset["id"],
            "model_id": None,
            "error": None,
            "created_at": now(),
            "started_at": now(),
            "finished_at": now(),
        },
    )
    on_job_finish(db.get("jobs", job_id), 0)

    model = next(m for m in client.get("/api/models").json() if m["train_job_id"] == job_id)
    assert model["source"] == "hpopt"
    assert model["path"].endswith("best_checkpoint.ckpt")
    assert model["test_metrics"] == {"test/rmse": 0.421, "test/mae": 0.31}
    assert model["featurization"]["molecule_featurizers"] == ["rdkit_2d"]
    # And the job is still a success: nothing was marked failed along the way.
    assert client.get(f"/api/jobs/{job_id}").json()["error"] is None


def test_a_search_without_a_checkpoint_is_marked_failed(client, tmp_path):
    from app.db import new_id, now
    from app.main import db, on_job_finish

    job_id = new_id()
    work_dir = tmp_path / "empty-search"
    (work_dir / "output").mkdir(parents=True)
    db.insert(
        "jobs",
        {
            "id": job_id,
            "kind": "hpopt",
            "name": "Search",
            "status": "succeeded",
            "params": {"task_type": "regression"},
            "argv": ["hpopt"],
            "work_dir": str(work_dir),
            "dataset_id": None,
            "model_id": None,
            "error": None,
            "created_at": now(),
            "started_at": now(),
            "finished_at": now(),
        },
    )
    on_job_finish(db.get("jobs", job_id), 0)

    job = client.get(f"/api/jobs/{job_id}").json()
    assert job["status"] == "failed"
    assert "best_checkpoint.ckpt" in job["error"]
