ARG UV_VERSION=0.8.22
FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv
FROM python:3.12-slim AS base

COPY --from=uv /uv /usr/local/bin/uv
RUN apt-get update \
    && apt-get install -y --no-install-recommends docker-cli \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*
ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1
WORKDIR /workspace

COPY --from=packages pipeline-artifacts /packages/pipeline-artifacts
COPY --from=packages pipeline-configs /packages/pipeline-configs
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --no-install-project

COPY src src
COPY examples examples
COPY entrypoint.sh entrypoint.sh
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev

ARG BUILD_CREATED
ARG BUILD_TARGET
ARG BUILD_VERSION
ARG GIT_COMMIT
LABEL de.franka.image.build-target=$BUILD_TARGET \
    de.franka.image.created=$BUILD_CREATED \
    de.franka.image.git-commit=$GIT_COMMIT \
    de.franka.image.title="Training" \
    de.franka.image.version=$BUILD_VERSION \
    de.franka.service.name="training"
ENV SERVICE_SHA=$GIT_COMMIT

CMD ["./entrypoint.sh"]

FROM base AS dev
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen

FROM base AS prod
