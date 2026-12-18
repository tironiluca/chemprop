# Chemprop UI

A self-hostable web interface for Chemprop v2: upload a CSV, train a model, inspect the test-set
fit, and score new molecules — without writing a command line.

It is a thin layer over the existing CLI. Every run is executed as a real `chemprop train`,
`chemprop predict` or `chemprop hpopt` subprocess, and the exact command is shown in the UI before
you start it and stored with the run afterwards, so anything done here can be reproduced on a
cluster by copying one line.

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

The image includes the `hpopt` extras (Ray Tune, hyperopt, optuna). To leave them out and drop a
few hundred megabytes, build with `--build-arg INSTALL_HPOPT=false`; the UI then hides the search
mode instead of failing at submit time.

## Running it directly

The backend needs chemprop importable and the `chemprop` command on `PATH`:

```bash
pip install -e ".[hpopt]"              # from the repository root; drop [hpopt] to skip Ray Tune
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
| Featurization | molecule featurizers (RDKit 2D, Morgan, charge), extra descriptor columns from the CSV, and uploaded `.npz` datapoint / atom / bond features, with the per-block scaling switches |
| Hyperparameter search | `chemprop hpopt` with any search-parameter keyword, random / hyperopt / optuna, FIFO or AsyncHyperBand, and a ranked trials view |
| Results | test metrics, observed-vs-predicted parity plot, error distribution, loss curves, live log |
| Prediction | any registered or uploaded checkpoint, with the uncertainty methods that model supports; CSV download |

Not yet exposed: reaction (`>>`) columns, transfer learning from a checkpoint, atom- and
bond-level targets with constraints, and multi-replicate runs. The backend builds argument vectors
in `backend/app/commands.py`, which is where those would go.

## Featurization

Extra inputs are chosen on the training form and stored with the model, because a model can only
be used on inputs built the way it was trained. The predict form therefore shows the model's
featurization read-only and asks only for the matching files for the new dataset; a mismatch is
refused by the server, not just by the form.

Three sources, in rising order of effort:

1. **Molecule featurizers** — `rdkit_2d`, `morgan_binary`, `morgan_count`, `charge` and the v1
   variants. Computed from the SMILES, nothing to upload.
2. **Descriptor columns** — numeric columns already in the uploaded CSV (temperature, pressure, a
   process parameter). Any numeric column not already used as SMILES or target can be picked.
3. **`.npz` feature files** — attached to a dataset on its detail page or from the training form,
   and validated against that dataset's row count at upload:

   | Kind | Flag | Layout |
   | --- | --- | --- |
   | Datapoint descriptors | `--descriptors-path` | one 2D array under `arr_0`, `n_rows × n_descriptors` — `np.savez(f, X_d)` |
   | Atom / bond features and descriptors | `--atom-features-path` and friends | one 2D array per row, `arr_0 … arr_{n-1}` — `np.savez(f, *arrays)` |

   The archive is opened with `allow_pickle=False` and rejected unless every array is 2D, numeric
   and the same width, so a wrong file is caught in the upload dialog rather than deep inside
   featurization.

## Hyperparameter search

"Search for hyperparameters" on the training form runs `chemprop hpopt`: the fields above it
become the fixed starting point, and the parameters you tick are the ones Ray Tune varies. When
the search finishes, the best trial's `best_checkpoint.ckpt` is registered as a model you can
predict with, and the run page shows the winning configuration, every trial ranked by validation
loss, and the full `best_config.toml`.

A few things worth knowing before starting a long search:

- **Every trial is a full training run.** Ten trials of fifty epochs is ten times the work of one
  training run, on the same machine.
- **Whether the trial cap works depends on your chemprop.** Up to and including 2.3.1,
  `--raytune-max-concurrent-trials` is not passed to Ray's `TuneConfig` despite its help text;
  `chemprop/cli/hpopt.py` uses it only to divide the CPU budget across `ScalingConfig`'s workers,
  and only when `--raytune-num-cpus` or `--raytune-num-gpus` is given as well. Ray therefore starts
  as many trials as it thinks fit. Reported upstream as chemprop/chemprop#1402.

  The backend checks for the fix at startup — it looks for the keyword argument in `tune_model` and
  reports the answer as `hpopt_concurrency_cap` on `/api/meta`. Where the fix is present the search
  form offers **Trials at once**, a real cap; where it is not, the same field is labelled **Trials
  to size CPUs for** and says what it actually does, and the API refuses a cap set without a CPU or
  GPU budget rather than queueing a search that silently ignores it.

  Note that `--raytune-num-cpus 1` is not a workaround on an unfixed chemprop: the Train controller
  takes that CPU and the worker never gets scheduled, so the run hangs.
- **So a search can finish with fewer trials than you asked for.** Concurrent trials share a
  Lightning checkpoint directory under `/tmp` and the losers fail with a `FileNotFoundError`. The
  run page reports how many trials finished out of how many were requested rather than quietly
  showing a shorter table, and the best of the ones that did finish is still registered as a model.
  On a small machine, ask for fewer trials.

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
  row indices in `splits.json`, and refuses to pair rows up if they do not line up. A search's
  `best_config.toml` is not strictly valid TOML — chemprop writes paths and enum values unquoted —
  so it is parsed leniently, line by line, after `tomllib` refuses it.
