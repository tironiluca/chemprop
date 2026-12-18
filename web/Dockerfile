# Chemprop UI — a self-hostable web interface for Chemprop v2.
#
# Build from the repository root so the chemprop sources are in the build context:
#   docker build -f web/Dockerfile -t chemprop-ui:latest .
#
# Run it, keeping uploads, models and run logs in a named volume:
#   docker run -p 8000:8000 -v chemprop-ui-data:/data chemprop-ui:latest
#
# CPU only. For GPU training, install the CUDA build of torch in the runtime stage and start the
# container with `--gpus all`.
#
# Hyperparameter search needs Ray Tune, which is a large dependency. It is installed by default;
# leave it out with `--build-arg INSTALL_HPOPT=false` and the UI hides the search mode.

# --- stage 1: build the Angular bundle -------------------------------------------------------
FROM node:22-slim AS frontend

WORKDIR /build
COPY web/frontend/package.json web/frontend/package-lock.json ./
RUN npm ci
COPY web/frontend/ ./
RUN npm run build

# --- stage 2: python runtime -----------------------------------------------------------------
FROM python:3.12-slim AS runtime

# libxrender1 and libxext6 are needed by RDKit
RUN apt-get update \
    && apt-get install -y --no-install-recommends libxrender1 libxext6 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CHEMPROP_UI_DATA_DIR=/data \
    CHEMPROP_UI_STATIC_DIR=/app/static

WORKDIR /app

# The CPU wheel of torch is a fraction of the default CUDA one.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

COPY web/backend/requirements.txt ./requirements.txt
RUN pip install -r requirements.txt

# Install chemprop itself from this checkout, so the UI and the CLI are always the same version.
ARG INSTALL_HPOPT=true
COPY pyproject.toml README.md LICENSE.txt ./chemprop-src/
COPY chemprop ./chemprop-src/chemprop
RUN if [ "$INSTALL_HPOPT" = "true" ]; then \
        pip install "./chemprop-src[hpopt]"; \
    else \
        pip install ./chemprop-src; \
    fi

COPY web/backend/app ./app
COPY --from=frontend /build/dist/frontend/browser ./static

RUN useradd --create-home --uid 10001 chemprop \
    && mkdir -p /data \
    && chown -R chemprop:chemprop /data /app
USER chemprop

VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
