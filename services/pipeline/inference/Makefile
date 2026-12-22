.PHONY: proto

# Generate the gRPC stubs into src/ so they import as top-level siblings
# (inference_pb2_grpc imports inference_pb2 by bare name). Mirrors the build-time
# codegen in inference.dockerfile; stubs are gitignored, not checked in.
proto:
	uv run --with grpcio-tools python -m grpc_tools.protoc -I ../packages/pipeline-wire/proto \
		--python_out=src --pyi_out=src --grpc_python_out=src ../packages/pipeline-wire/proto/inference.proto
