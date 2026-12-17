# Chemprop UI

A self-hostable web interface for Chemprop v2: upload a CSV, train a model, inspect the test-set
fit, and score new molecules — without writing a command line.

It is a thin layer over the existing CLI. Every run is executed as a real `chemprop train` or
`chemprop predict` subprocess, and the exact command is shown in the UI before you start it and
stored with the run afterwards, so anything done here can be reproduced on a cluster by copying one
line.

```
web/
├── backend/     FastAPI service: uploads, a job queue, and the run history (SQLite)
└── frontend/    Angular single-page app
```

## Quick start (Docker)

From the repository root:

```bash
docker compose -f web/docker-compose.yml up --build
```

Open <http://localhost:8000>. Datasets, models and run logs live in the `chemprop-ui-data` volume.

The image is CPU-only, like the project's own `Dockerfile`. For GPU training, install the CUDA
build of `torch` in the runtime stage and start the container with `--gpus all`.

## Running it directly

The backend needs chemprop importable and the `chemprop` command on `PATH`:

```bash
pip install -e .                       # from the repository root
pip install -r web/backend/requirements.txt

cd web/frontend && npm ci && npm run build && cd ../..

cd web/backend
CHEMPROP_UI_DATA_DIR=../../chemprop-ui-data uvicorn app.main:app --port 8000
```

### Development

Run the API and the dev server separately; `ng serve` proxies `/api` to port 8000.

```bash
cd web/backend && uvicorn app.main:app --reload --port 8000
cd web/frontend && npm start        # http://localhost:4200
```

Tests:

```bash
cd web/backend && python -m pytest
```

## Configuration

All settings are environment variables; none are required.

| Variable | Default | Meaning |
| --- | --- | --- |
| `CHEMPROP_UI_DATA_DIR` | `./chemprop-ui-data` | Where uploads, models, run logs and the SQLite database are kept |
| `CHEMPROP_UI_TOKEN` | unset | When set, every API call needs this token. Unset means no authentication |
| `CHEMPROP_UI_MAX_JOBS` | `1` | How many chemprop processes may run at once |
| `CHEMPROP_UI_MAX_UPLOAD_MB` | `200` | Upload size limit |
| `CHEMPROP_UI_STATIC_DIR` | `web/frontend/dist/frontend/browser` | The built Angular app to serve at `/` |

### Security

`CHEMPROP_UI_TOKEN` is a single shared token, checked on every `/api` call and kept in an
HttpOnly cookie after sign-in. That is enough for a lab server behind a VPN or a reverse proxy; it
is not multi-user authentication, and there are no per-user permissions. Anyone who can reach the
port can start jobs that consume the machine's CPU, GPU and disk, so do not expose an instance to
the public internet.

## What it covers

| Area | Supported |
| --- | --- |
| Task types | regression (plain, MVE, evidential, quantile), binary and multiclass classification, both with Dirichlet |
| Data | single- and multi-component SMILES, multi-task targets, random / scaffold / repeated-SMILES / Kennard-Stone / k-means splits |
| Training | depth, hidden sizes, FFN layers, dropout, aggregation, batch norm, epochs, warm-up, learning-rate schedule, early stopping, ensembles |
| Results | test metrics, observed-vs-predicted parity plot, error distribution, loss curves, live log |
| Prediction | any registered or uploaded checkpoint, with the uncertainty methods that model supports; CSV download |

Not yet exposed: hyperparameter optimisation (`chemprop hpopt`), extra atom/bond/molecule
descriptors, reaction (`>>`) columns, transfer learning from a checkpoint, and multi-replicate runs.
The backend builds argument vectors in `backend/app/commands.py`, which is where those would go.

## How it works

- **Jobs are subprocesses.** `backend/app/runner.py` runs the `chemprop` CLI in its own process
  group with the log streamed to a file. A run that is killed by the OOM killer, or a crash inside
  torch, fails that job rather than the web server. Cancelling signals the whole group.
- **The queue is the database.** `claim_next_job` moves one queued row to `running` inside a single
  `BEGIN IMMEDIATE` transaction, so the worker threads cannot pick up the same job. Jobs left
  `running` by a killed server are marked failed at the next start.
- **Validation happens twice.** The UI blocks obviously invalid combinations before the request,
  and the server re-checks every one of them: column names against the uploaded file's real header,
  metrics against the task type, uncertainty methods against the model, split sizes, and
  `epochs > warmup_epochs`. Options that reach a `choices=` flag are enums in `schemas.py`, and the
  argument vector is passed to `subprocess` as a list — no shell parses it.
- **Results are read from the run directory.** Chemprop writes predicted values under the target
  column's own name, so the parity plot joins `test_predictions.csv` with the input CSV through the
  row indices in `splits.json`, and refuses to pair rows up if they do not line up.
