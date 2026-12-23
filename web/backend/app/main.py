"""FastAPI application: datasets, models, jobs, and the static Angular bundle."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
import re
import secrets
import shutil
from typing import Any

from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
)
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import datasets as ds
from . import results as rs
from .commands import UNCERTAINTY_BY_TASK, allowed_metrics, build_predict_argv, build_train_argv
from .config import Settings
from .db import Database, new_id, now
from .runner import JobRunner
from .schemas import PredictRequest, TrainRequest

logger = logging.getLogger(__name__)

settings = Settings()
settings.ensure_dirs()
db = Database(settings.db_path)

COOKIE_NAME = "chemprop_ui_token"
SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
# "test/rmse: tensor(0.8123)" or "test/rmse: 0.8123", as chemprop logs it
METRIC_LINE = re.compile(r"test/([\w.\-/]+):\s*(?:tensor\()?(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")


def safe_filename(name: str, fallback: str = "upload.csv") -> str:
    cleaned = SAFE_NAME.sub("_", Path(name or "").name).strip("._")
    return cleaned[:120] or fallback


def on_job_finish(job: dict[str, Any], returncode: int) -> None:
    """Register a model after a successful training run."""
    if job["kind"] != "train" or job["status"] != "succeeded":
        return
    work_dir = Path(job["work_dir"])
    out_dir = work_dir / "output"
    checkpoints = sorted(out_dir.rglob("best.pt"))
    if not checkpoints:
        db.update(
            "jobs",
            job["id"],
            status="failed",
            error="Training finished but no best.pt checkpoint was written",
        )
        return

    log_text = JobRunner.read_log(work_dir, tail=0)
    metrics = {f"test/{k}": float(v) for k, v in METRIC_LINE.findall(log_text)}
    params = job["params"]
    db.insert(
        "models",
        {
            "id": new_id(),
            "name": job["name"],
            "path": str(out_dir),
            "source": "trained",
            "task_type": params.get("task_type"),
            "smiles_columns": params.get("smiles_columns", []),
            "target_columns": params.get("target_columns", []),
            "n_models": len(checkpoints),
            "test_metrics": metrics or None,
            "train_job_id": job["id"],
            "created_at": now(),
        },
    )


runner = JobRunner(db, max_concurrent=settings.max_concurrent_jobs, on_finish=on_job_finish)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logger.info("Data directory: %s", settings.data_dir.resolve())
    logger.info("Job slots: %d", settings.max_concurrent_jobs)
    if settings.token is None:
        logger.warning(
            "CHEMPROP_UI_TOKEN is not set: the API is open to anyone who can reach this port"
        )
    runner.start()
    try:
        yield
    finally:
        runner.shutdown()


app = FastAPI(title="Chemprop UI", version="0.1.0", lifespan=lifespan)


# --- auth ------------------------------------------------------------------------------------
def require_auth(request: Request) -> None:
    """A single shared token. Enough for a self-hosted instance behind a VPN or reverse proxy."""
    if settings.token is None:
        return
    header = request.headers.get("authorization", "")
    presented = (
        header[7:] if header.lower().startswith("bearer ") else request.cookies.get(COOKIE_NAME, "")
    )
    if not secrets.compare_digest(presented, settings.token):
        raise HTTPException(status_code=401, detail="Invalid or missing token")


# Everything under /api needs the token; the three auth routes below are the exception.
api = APIRouter(prefix="/api", dependencies=[Depends(require_auth)])
auth = APIRouter(prefix="/api/auth")


@auth.post("/login")
async def login(response: Response, payload: dict[str, str]) -> dict[str, bool]:
    if settings.token is None:
        return {"ok": True}
    if not secrets.compare_digest(payload.get("token", ""), settings.token):
        raise HTTPException(status_code=401, detail="Invalid token")
    response.set_cookie(
        COOKIE_NAME, settings.token, httponly=True, samesite="strict", max_age=30 * 24 * 3600
    )
    return {"ok": True}


@auth.post("/logout")
async def logout(response: Response) -> dict[str, bool]:
    response.delete_cookie(COOKIE_NAME)
    return {"ok": True}


@auth.get("/status")
async def auth_status(request: Request) -> dict[str, bool]:
    if settings.token is None:
        return {"auth_required": False, "authenticated": True}
    try:
        require_auth(request)
    except HTTPException:
        return {"auth_required": True, "authenticated": False}
    return {"auth_required": True, "authenticated": True}


# --- meta ------------------------------------------------------------------------------------
@api.get("/meta")
async def meta() -> dict[str, Any]:
    import chemprop

    return {
        "chemprop_version": chemprop.__version__,
        "task_types": list(UNCERTAINTY_BY_TASK),
        "metrics_by_task": {t: list(allowed_metrics(t)) for t in UNCERTAINTY_BY_TASK},
        "uncertainty_by_task": {t: sorted(v) for t, v in UNCERTAINTY_BY_TASK.items()},
        "split_types": [
            "random",
            "scaffold_balanced",
            "random_with_repeated_smiles",
            "kennard_stone",
            "kmeans",
        ],
        "aggregations": ["mean", "sum", "norm"],
        "max_upload_mb": settings.max_upload_mb,
        "job_slots": settings.max_concurrent_jobs,
    }


@api.get("/stats")
async def stats() -> dict[str, int]:
    return db.stats()


# --- datasets --------------------------------------------------------------------------------
@api.get("/datasets")
async def list_datasets() -> list[dict[str, Any]]:
    return db.list("datasets")


@api.post("/datasets", status_code=201)
async def upload_dataset(file: UploadFile = File(...), name: str = Form("")) -> dict[str, Any]:
    dataset_id = new_id()
    filename = safe_filename(file.filename or "", "dataset.csv")
    if not filename.lower().endswith(".csv"):
        filename += ".csv"
    dest_dir = settings.datasets_dir / dataset_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / filename

    limit = settings.max_upload_mb * 1024 * 1024
    written = 0
    try:
        with dest.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > limit:
                    raise HTTPException(
                        status_code=413, detail=f"File is larger than {settings.max_upload_mb} MB"
                    )
                out.write(chunk)
        columns, n_rows = ds.inspect_csv(dest)
    except ds.DatasetError as e:
        shutil.rmtree(dest_dir, ignore_errors=True)
        raise HTTPException(status_code=422, detail=str(e)) from e
    except HTTPException:
        shutil.rmtree(dest_dir, ignore_errors=True)
        raise
    except Exception:
        shutil.rmtree(dest_dir, ignore_errors=True)
        raise

    return db.insert(
        "datasets",
        {
            "id": dataset_id,
            "name": (name.strip() or Path(filename).stem)[:120],
            "filename": filename,
            "path": str(dest),
            "n_rows": n_rows,
            "columns": columns,
            "created_at": now(),
        },
    )


@api.get("/datasets/{dataset_id}")
async def get_dataset(dataset_id: str) -> dict[str, Any]:
    dataset = db.get("datasets", dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    path = Path(dataset["path"])
    if not path.exists():
        raise HTTPException(status_code=410, detail="The dataset file is missing from disk")
    return {**dataset, "preview": ds.preview(path), "profile": ds.profile_columns(path)}


@api.delete("/datasets/{dataset_id}", status_code=204)
async def delete_dataset(dataset_id: str) -> Response:
    dataset = db.get("datasets", dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    shutil.rmtree(Path(dataset["path"]).parent, ignore_errors=True)
    db.delete("datasets", dataset_id)
    return Response(status_code=204)


# --- models ----------------------------------------------------------------------------------
@api.get("/models")
async def list_models() -> list[dict[str, Any]]:
    return db.list("models")


@api.post("/models", status_code=201)
async def upload_model(
    file: UploadFile = File(...),
    name: str = Form(""),
    task_type: str = Form("regression"),
    smiles_columns: str = Form("[]"),
    target_columns: str = Form("[]"),
) -> dict[str, Any]:
    filename = safe_filename(file.filename or "", "model.pt")
    if Path(filename).suffix not in {".pt", ".ckpt"}:
        raise HTTPException(status_code=422, detail="Expected a .pt or .ckpt checkpoint")
    if task_type not in UNCERTAINTY_BY_TASK:
        raise HTTPException(status_code=422, detail=f"Unknown task type '{task_type}'")
    try:
        smiles_cols = json.loads(smiles_columns)
        target_cols = json.loads(target_columns)
        if not isinstance(smiles_cols, list) or not isinstance(target_cols, list):
            raise ValueError
    except ValueError as e:
        raise HTTPException(status_code=422, detail="Column lists must be JSON arrays") from e

    model_id = new_id()
    dest_dir = settings.models_dir / model_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / filename
    limit = settings.max_upload_mb * 1024 * 1024
    written = 0
    try:
        with dest.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > limit:
                    raise HTTPException(
                        status_code=413, detail=f"File is larger than {settings.max_upload_mb} MB"
                    )
                out.write(chunk)
    except Exception:
        shutil.rmtree(dest_dir, ignore_errors=True)
        raise

    return db.insert(
        "models",
        {
            "id": model_id,
            "name": (name.strip() or Path(filename).stem)[:120],
            "path": str(dest),
            "source": "uploaded",
            "task_type": task_type,
            "smiles_columns": [str(c) for c in smiles_cols],
            "target_columns": [str(c) for c in target_cols],
            "n_models": 1,
            "test_metrics": None,
            "train_job_id": None,
            "created_at": now(),
        },
    )


@api.delete("/models/{model_id}", status_code=204)
async def delete_model(model_id: str) -> Response:
    model = db.get("models", model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="Model not found")
    if model["source"] == "uploaded":
        shutil.rmtree(Path(model["path"]).parent, ignore_errors=True)
    # A trained model lives inside its job directory; deleting the job removes the files.
    db.delete("models", model_id)
    return Response(status_code=204)


# --- jobs ------------------------------------------------------------------------------------
@api.get("/jobs")
async def list_jobs(kind: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    limit = max(1, min(limit, 500))
    jobs = db.list("jobs", "kind = ?", (kind,)) if kind else db.list("jobs")
    return jobs[:limit]


@api.get("/jobs/{job_id}")
async def get_job(job_id: str) -> dict[str, Any]:
    job = db.get("jobs", job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@api.get("/jobs/{job_id}/log")
async def job_log(job_id: str, tail: int = 400) -> dict[str, Any]:
    job = db.get("jobs", job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "status": job["status"],
        "log": JobRunner.read_log(Path(job["work_dir"]), tail=max(0, min(tail, 5000))),
        "progress": parse_progress(JobRunner.read_log(Path(job["work_dir"]), tail=200)),
    }


@api.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: str) -> dict[str, Any]:
    job = db.get("jobs", job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["status"] == "queued":
        db.update("jobs", job_id, status="cancelled", finished_at=now())
        return db.get("jobs", job_id)  # type: ignore[return-value]
    if job["status"] != "running":
        raise HTTPException(status_code=409, detail=f"Job is already {job['status']}")
    if not runner.cancel(job_id):
        raise HTTPException(status_code=409, detail="Job is no longer running")
    return db.get("jobs", job_id)  # type: ignore[return-value]


@api.delete("/jobs/{job_id}", status_code=204)
async def delete_job(job_id: str) -> Response:
    job = db.get("jobs", job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["status"] in {"queued", "running"}:
        raise HTTPException(status_code=409, detail="Cancel the job before deleting it")
    shutil.rmtree(Path(job["work_dir"]), ignore_errors=True)
    db.delete("jobs", job_id)
    return Response(status_code=204)


@api.get("/jobs/{job_id}/predictions")
async def job_predictions(job_id: str, download: bool = False) -> Any:
    job = db.get("jobs", job_id)
    if job is None or job["kind"] != "predict":
        raise HTTPException(status_code=404, detail="Prediction job not found")
    path = Path(job["work_dir"]) / "predictions.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail="No predictions file yet")
    if download:
        return FileResponse(path, media_type="text/csv", filename=f"{job['name']}-predictions.csv")
    return {**ds.preview(path, n=100), "n_rows": ds.inspect_csv(path)[1]}


@api.get("/jobs/{job_id}/results")
async def job_results(job_id: str) -> Any:
    """Everything the training-run report needs: metrics, parity points, loss curves."""
    job = db.get("jobs", job_id)
    if job is None or job["kind"] != "train":
        raise HTTPException(status_code=404, detail="Training job not found")
    if job["status"] != "succeeded":
        raise HTTPException(status_code=409, detail=f"The run is {job['status']}")
    dataset = db.get("datasets", job["dataset_id"]) if job["dataset_id"] else None
    if dataset is None:
        raise HTTPException(status_code=410, detail="The training dataset has been deleted")

    params = job["params"]
    output_dir = Path(job["work_dir"]) / "output"
    model = next(iter(db.list("models", "train_job_id = ?", (job_id,))), None)
    try:
        parity = rs.parity_data(
            output_dir,
            Path(dataset["path"]),
            params.get("smiles_columns", []),
            params.get("target_columns", []),
        )
    except rs.ResultsError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e

    for series in parity["series"]:
        series["residuals"] = rs.residual_histogram(series["points"])

    return {
        "job": job,
        "task_type": params.get("task_type"),
        "metrics": (model or {}).get("test_metrics") or {},
        "curves": rs.training_curve(output_dir),
        **parity,
    }


def parse_progress(log_tail: str) -> dict[str, Any]:
    """Best-effort epoch counter pulled from the Lightning log lines."""
    epochs = re.findall(r"[Ee]poch[ =:]+(\d+)", log_tail)
    return {"epoch": int(epochs[-1]) if epochs else None}


# --- job submission --------------------------------------------------------------------------
def _validate_columns(dataset: dict[str, Any], *groups: list[str]) -> None:
    known = set(dataset["columns"])
    for group in groups:
        missing = [c for c in group if c not in known]
        if missing:
            raise HTTPException(
                status_code=422, detail=f"Columns not in '{dataset['name']}': {', '.join(missing)}"
            )


@api.post("/train", status_code=201)
async def submit_train(req: TrainRequest, dry_run: bool = False) -> dict[str, Any]:
    """Queue a training run. With ``dry_run`` only the command is built and returned."""
    dataset = db.get("datasets", req.dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    _validate_columns(dataset, req.smiles_columns, req.target_columns)
    overlap = set(req.smiles_columns) & set(req.target_columns)
    if overlap:
        raise HTTPException(
            status_code=422,
            detail=f"A column cannot be both SMILES and target: {', '.join(overlap)}",
        )

    job_id = new_id()
    work_dir = settings.jobs_dir / job_id
    try:
        argv = build_train_argv(
            req, Path(dataset["path"]).resolve(), (work_dir / "output").resolve()
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    if dry_run:
        return {"argv": argv}
    work_dir.mkdir(parents=True, exist_ok=True)

    return db.insert(
        "jobs",
        {
            "id": job_id,
            "kind": "train",
            "name": req.name.strip(),
            "status": "queued",
            "params": req.model_dump(),
            "argv": argv,
            "work_dir": str(work_dir),
            "dataset_id": dataset["id"],
            "model_id": None,
            "error": None,
            "created_at": now(),
            "started_at": None,
            "finished_at": None,
        },
    )


@api.post("/predict", status_code=201)
async def submit_predict(req: PredictRequest, dry_run: bool = False) -> dict[str, Any]:
    """Queue a prediction run. With ``dry_run`` only the command is built and returned."""
    dataset = db.get("datasets", req.dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    model = db.get("models", req.model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="Model not found")
    _validate_columns(dataset, req.smiles_columns)

    model_path = Path(model["path"])
    if not model_path.exists():
        raise HTTPException(status_code=410, detail="The model file is missing from disk")
    checkpoints = sorted(model_path.rglob("*.pt")) if model_path.is_dir() else [model_path]
    if not checkpoints:
        raise HTTPException(status_code=410, detail="No checkpoints found for this model")

    expected = len(model["smiles_columns"])
    if expected and len(req.smiles_columns) != expected:
        raise HTTPException(
            status_code=422,
            detail=f"This model expects {expected} SMILES column(s), got {len(req.smiles_columns)}",
        )

    job_id = new_id()
    work_dir = settings.jobs_dir / job_id
    try:
        argv = build_predict_argv(
            req,
            Path(dataset["path"]).resolve(),
            [p.resolve() for p in checkpoints],
            (work_dir / "predictions.csv").resolve(),
            model["task_type"],
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    if dry_run:
        return {"argv": argv}
    work_dir.mkdir(parents=True, exist_ok=True)

    return db.insert(
        "jobs",
        {
            "id": job_id,
            "kind": "predict",
            "name": req.name.strip(),
            "status": "queued",
            "params": req.model_dump(),
            "argv": argv,
            "work_dir": str(work_dir),
            "dataset_id": dataset["id"],
            "model_id": model["id"],
            "error": None,
            "created_at": now(),
            "started_at": None,
            "finished_at": None,
        },
    )


app.include_router(auth)
app.include_router(api)


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


# --- static frontend -------------------------------------------------------------------------
class SpaStaticFiles(StaticFiles):
    """Serve the built Angular app, falling back to index.html so client-side routes resolve."""

    async def get_response(self, path: str, scope):  # type: ignore[override]
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as e:
            if e.status_code == 404 and "." not in Path(path).name:
                return await super().get_response("index.html", scope)
            raise


if settings.static_dir.is_dir():
    app.mount("/", SpaStaticFiles(directory=settings.static_dir, html=True), name="frontend")
else:  # dev: `ng serve` proxies /api here, so the root is only a hint

    @app.get("/")
    async def no_frontend() -> JSONResponse:
        return JSONResponse(
            {
                "detail": "No built frontend found. Run `npm run build` in web/frontend, "
                "or use `ng serve` for development.",
                "static_dir": str(settings.static_dir),
            },
            status_code=404,
        )
