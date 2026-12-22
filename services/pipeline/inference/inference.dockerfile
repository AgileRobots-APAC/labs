####################################################################################################
# Stage: deps
ARG UV_VERSION=0.8.22
FROM ghcr.io/astral-sh/uv:${UV_VERSION} as uv
FROM ros:jazzy-ros-base AS deps

COPY --from=uv /uv /usr/local/bin/uv

ENV PYTHONPATH="/opt/ros/jazzy/lib/python3.12/site-packages:${PYTHONPATH}"
ENV PYTHONUNBUFFERED=1

# CycloneDDS + cv_bridge (image decode); no GPU/CUDA and no torch in the engine.
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ros-jazzy-rmw-cyclonedds-cpp \
    ros-jazzy-cv-bridge \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# ROS env for interactive `docker exec` shells
RUN echo "source /opt/ros/jazzy/setup.bash" >> /root/.bashrc

WORKDIR /workspace

####################################################################################################
# Stage: dev
FROM deps AS dev

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends curl iputils-ping vim-tiny wget \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

ENV PYTHONPATH="/opt/ros/jazzy/lib/python3.12/site-packages:${PYTHONPATH}"

# target /packages so the pyproject path sources "../packages/<name>" resolve from /workspace
COPY --from=packages pipeline-configs /packages/pipeline-configs
COPY --from=packages pipeline-artifacts /packages/pipeline-artifacts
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

# Generate gRPC stubs into src/ (top-level modules) so inference_pb2_grpc can
# import inference_pb2 as a sibling. grpcio-tools is in the dev group.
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
    de.franka.image.title="Inference" \
    de.franka.image.version=$BUILD_VERSION \
    de.franka.service.name="inference"
ENV BUILD_CREATED=$BUILD_CREATED
ENV BUILD_TARGET=$BUILD_TARGET
ENV BUILD_VERSION=$BUILD_VERSION
ENV GIT_COMMIT=$GIT_COMMIT

ENV PYTHONPATH="/workspace/src:${PYTHONPATH}"
CMD ["./entrypoint.sh"]

####################################################################################################
# Stage: prod
FROM deps AS prod

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends curl iputils-ping vim-tiny wget \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

ENV UV_COMPILE_BYTECODE=1

# target /packages so the pyproject path sources "../packages/<name>" resolve from /workspace
COPY --from=packages pipeline-configs /packages/pipeline-configs
COPY --from=packages pipeline-artifacts /packages/pipeline-artifacts
COPY --from=packages pipeline-wire /packages/pipeline-wire

COPY uv.lock uv.lock
COPY pyproject.toml pyproject.toml

RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-install-project --no-dev

COPY --from=packages pipeline-wire/proto proto
COPY src src

# grpcio-tools is a dev-only dep; pull it ephemerally to codegen without it in prod.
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
    de.franka.image.title="Inference" \
    de.franka.image.version=$BUILD_VERSION \
    de.franka.service.name="inference"
ENV BUILD_CREATED=$BUILD_CREATED
ENV BUILD_TARGET=$BUILD_TARGET
ENV BUILD_VERSION=$BUILD_VERSION
ENV GIT_COMMIT=$GIT_COMMIT

ENV PYTHONPATH="/workspace/src:${PYTHONPATH}"
CMD ["./entrypoint.sh"]
