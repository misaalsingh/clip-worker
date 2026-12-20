#!/bin/bash
# Regenerate Python gRPC stubs from Waldo's vecdb.proto
# Run this if Waldo's proto file changes
#
# Requires: pip install grpcio-tools
# Usage: ./generate_proto.sh /path/to/Waldo/VecDB/proto

PROTO_DIR="${1:?Usage: ./generate_proto.sh /path/to/Waldo/VecDB/proto}"

python3 -m grpc_tools.protoc \
  -I"$PROTO_DIR" \
  --python_out=. \
  --grpc_python_out=. \
  "$PROTO_DIR/vecdb.proto"

echo "Generated vecdb_pb2.py and vecdb_pb2_grpc.py"
