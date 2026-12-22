#!/bin/bash

# exec so Docker's SIGTERM reaches the server as PID 1 (serve() stops gRPC gracefully); the image build already synced the env
exec uv run --no-sync src/server.py
