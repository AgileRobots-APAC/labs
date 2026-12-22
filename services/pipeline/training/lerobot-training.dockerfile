ARG LEROBOT_BASE_IMAGE=registry.localhost/labs/lerobot:latest
FROM ${LEROBOT_BASE_IMAGE}

# Training gets its own venv, with its own lockfile lerobot's already-resolved venv untouched
WORKDIR /opt/labs-training/training
COPY --from=packages pipeline-artifacts /opt/labs-training/packages/pipeline-artifacts
COPY --from=packages pipeline-configs /opt/labs-training/packages/pipeline-configs
COPY pyproject.toml uv.lock README.md ./
RUN UV_PROJECT_ENVIRONMENT=/opt/labs-training/training/.venv \
	uv sync --frozen --no-dev --no-install-project

COPY src src
RUN UV_PROJECT_ENVIRONMENT=/opt/labs-training/training/.venv \
	uv sync --frozen --no-dev

# The base image ships the sidecar's pyproject and lock, so the trainer resolves from the commit that serves it
RUN uv sync --project /workspace --frozen --no-dev --group trainer

ENV PATH="/workspace/.venv/bin:/opt/labs-training/training/.venv/bin:${PATH}"

RUN command -v accelerate && command -v lerobot-train

ENTRYPOINT ["/opt/labs-training/training/.venv/bin/python3", "-m", "training.container_entrypoint"]
