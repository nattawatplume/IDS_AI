# Stage 1: build the demo data and train the bundles. configs/default.yaml's AI layer is
# ai.iforest (scikit-learn), so the image skips the `train` dependency group. To train an
# autoencoder config, do it locally (`uv sync` installs that group by default).
FROM python:3.13-slim AS build

COPY --from=ghcr.io/astral-sh/uv:0.11.29 /uv /usr/local/bin/uv
ENV UV_NO_CACHE=1

RUN useradd -m -u 1000 user && mkdir -p /home/user/app && chown user:user /home/user/app
USER user
WORKDIR /home/user/app

COPY --chown=user pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-group train --no-install-project

COPY --chown=user . .
RUN uv sync --frozen --no-dev --no-group train

ENV PATH=/home/user/app/.venv/bin:$PATH
# Render's build box has many cores: each polars/BLAS thread adds ~90 MB to `train --profile live`
# (16 threads 1.76 GB vs 1 thread 0.37 GB locally, same time), so an unbounded pool ran past the
# 8 GB build limit. One thread per pool, as at runtime; results unchanged.
ENV POLARS_MAX_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# Sapienza labels only (hu_pd_logs.tsv is never in the image), then train the demo bundle
# and the live bundle (BTC, SOL, DOGE, PEPE; the last published days). A failed live step does not
# fail the build: with no models/live/bundle.json, start.sh falls back to replay.
RUN idsai labels && idsai demo-pack && mkdir -p models \
    && { { idsai download --split live && idsai train --profile live; } \
         || echo "คำเตือน: สร้างโมเดล live ไม่สำเร็จ เว็บจะเปิดโหมด replay แทน" >&2; } \
    && python deploy/check_no_hu.py data

# Stage 2: runtime (no `train` group either).
FROM python:3.13-slim AS runtime

COPY --from=ghcr.io/astral-sh/uv:0.11.29 /uv /usr/local/bin/uv
ENV UV_NO_CACHE=1

RUN useradd -m -u 1000 user && mkdir -p /home/user/app && chown user:user /home/user/app
USER user
WORKDIR /home/user/app

COPY --chown=user pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-group train --no-install-project

COPY --chown=user . .
RUN uv sync --frozen --no-dev --no-group train

RUN mkdir -p data
COPY --from=build --chown=user /home/user/app/data /home/user/app/data
RUN test -w data && test -w data/app.duckdb
COPY --from=build --chown=user /home/user/app/models /home/user/app/models

ENV PATH=/home/user/app/.venv/bin:$PATH
# 0.1 CPU box: one thread per pool avoids throttling; results unchanged.
ENV POLARS_MAX_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

EXPOSE 7860
CMD ["sh", "deploy/start.sh"]
