####################################################################################################
# Stage: deps
ARG UV_VERSION=0.8.22
FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv
# cu128-matched runtime; driver floor >=570.26 (CUDA 12.8 GA). Weights load in-process.
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04 AS deps

COPY --from=uv /uv /usr/local/bin/uv

ENV PYTHONUNBUFFERED=1
ENV DEBIAN_FRONTEND=noninteractive

# Python 3.12 + libs for opencv-headless and ffmpeg-backed video decode (torchcodec/decord/av).
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
    python3.12 python3.12-venv python3.12-dev python3-pip \
    libglib2.0-0 ffmpeg \
    build-essential linux-libc-dev \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

####################################################################################################
# Stage: dev
FROM deps AS dev

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl iputils-ping vim-tiny wget \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# target /packages so the pyproject path sources "../packages/<name>" resolve from /workspace
COPY --from=packages pipeline-configs /packages/pipeline-configs
COPY --from=packages pipeline-wire /packages/pipeline-wire

COPY pyproject.toml pyproject.toml
COPY uv.lock uv.lock

RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen

COPY --from=packages pipeline-wire/proto proto
COPY src src
COPY entrypoint.sh entrypoint.sh

RUN uv run python -m grpc_tools.protoc -I proto \
    --python_out=src --grpc_python_out=src proto/inference.proto

ARG BUILD_CREATED
ARG BUILD_TARGET
ARG BUILD_VERSION
ARG GIT_COMMIT
LABEL \
    de.franka.image.build-target=$BUILD_TARGET \
    de.franka.image.created=$BUILD_CREATED \
    de.franka.image.git-commit=$GIT_COMMIT \
    de.franka.image.title="LeRobot Sidecar" \
    de.franka.image.version=$BUILD_VERSION \
    de.franka.service.name="lerobot"
ENV BUILD_CREATED=$BUILD_CREATED
ENV BUILD_TARGET=$BUILD_TARGET
ENV BUILD_VERSION=$BUILD_VERSION
ENV GIT_COMMIT=$GIT_COMMIT

ENV PYTHONPATH="/workspace/src"
CMD ["./entrypoint.sh"]

####################################################################################################
# Stage: prod
FROM deps AS prod

WORKDIR /workspace

ENV UV_COMPILE_BYTECODE=1

COPY --from=packages pipeline-configs /packages/pipeline-configs
COPY --from=packages pipeline-wire /packages/pipeline-wire

COPY uv.lock uv.lock
COPY pyproject.toml pyproject.toml

RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-install-project --no-dev

COPY --from=packages pipeline-wire/proto proto
COPY src src

RUN --mount=type=cache,target=/root/.cache/uv \
    uv run --no-dev --with grpcio-tools python -m grpc_tools.protoc -I proto \
    --python_out=src --grpc_python_out=src proto/inference.proto

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

COPY entrypoint.sh entrypoint.sh

ARG BUILD_CREATED
ARG BUILD_TARGET
ARG BUILD_VERSION
ARG GIT_COMMIT
LABEL \
    de.franka.image.build-target=$BUILD_TARGET \
    de.franka.image.created=$BUILD_CREATED \
    de.franka.image.git-commit=$GIT_COMMIT \
    de.franka.image.title="LeRobot Sidecar" \
    de.franka.image.version=$BUILD_VERSION \
    de.franka.service.name="lerobot"
ENV BUILD_CREATED=$BUILD_CREATED
ENV BUILD_TARGET=$BUILD_TARGET
ENV BUILD_VERSION=$BUILD_VERSION
ENV GIT_COMMIT=$GIT_COMMIT

ENV PYTHONPATH="/workspace/src"
CMD ["./entrypoint.sh"]
