from __future__ import annotations

import os
import sys
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from pipeline_configs.cors import CORSConfig, load_cors_config

from configs.inference import InferenceConfig, InferenceDisabledError
from configs.logger import LoggerConfig, load_logger_config
from dependencies import get_config, get_engine
from handlers import health, inference
from handlers.disabled import inference_disabled_response
from helpers.logging import setup_logging
from helpers.rclpy_guard import is_initialized, safe_init, safe_shutdown


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialize rclpy + engine on startup; tear down on shutdown."""
    try:
        # Forward CLI args (e.g. entrypoint.sh's --ros-args --log-level ...) to rclpy;
        # uvicorn never sees rclpy's own flags since it takes host/port from config.
        safe_init(sys.argv)
        logger.info(f"rclpy initialized at startup: {is_initialized()}")
    except Exception as e:
        logger.error(f"Failed to initialize rclpy: {e}")
        raise

    config: InferenceConfig = get_config()
    if config.enabled:
        # Builds the ROS 2 node + spins it
        engine = get_engine()
        # Sidecars outlive this container; clear any session a prior crash/restart left loaded
        engine.unload_all_sidecars()
        logger.info(f"Inference engine ready in state {engine.state.value}")
    else:
        logger.warning("Inference service disabled via config (enabled: false)")

    try:
        yield
    finally:
        if config.enabled:
            logger.info("Shutting down inference engine")
            try:
                get_engine().shutdown()
            except Exception as e:
                logger.error(f"Error shutting down engine: {e}")
        try:
            safe_shutdown()
        except Exception as e:
            logger.error(f"Error shutting down rclpy: {e}")


app: FastAPI = FastAPI(
    title="Inference",
    description="Robotic foundation model inference pipeline",
    version="0.1.0",
    lifespan=lifespan,
)

# Load CORS configuration
cors_config: CORSConfig = load_cors_config()
logger.info(f"Loaded CORS configuration: {cors_config}")

# Add CORS middleware with explicit configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_config.allow_origins,
    allow_credentials=cors_config.allow_credentials,
    allow_methods=cors_config.allow_methods,
    allow_headers=cors_config.allow_headers,
    expose_headers=cors_config.expose_headers,
    max_age=cors_config.max_age,
)

app.add_exception_handler(InferenceDisabledError, inference_disabled_response)  # type: ignore[arg-type]

# Include routers for different handlers
app.include_router(health.router, tags=["Health"])
app.include_router(inference.router, tags=["Inference"])


@app.get("/", tags=["Root"])
def read_root() -> dict[str, str]:
    """Root endpoint with basic service info."""
    return {"service": "Inference", "version": "0.1.0", "status": "operational"}


if __name__ == "__main__":
    # Load environment variables
    load_dotenv()

    # Load configuration
    config: InferenceConfig = get_config()
    logger.info(f"Loaded inference config: {config}")
    logger_config: LoggerConfig = load_logger_config()
    logger.info(f"Loaded logger config: {logger_config}")

    # Setup logging with loguru
    setup_logging(logger_config)
    logger.info("Logging is set up")

    # Run the app
    uvicorn.run(
        "main:app",
        host=config.url.rsplit(":", 1)[0],
        port=int(config.url.rsplit(":", 1)[1]),
        reload=os.getenv("RELOAD", "false").lower() == "true",
        access_log=False,
    )
