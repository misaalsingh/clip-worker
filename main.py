"""CLIP embedding worker.

Polls Redis for image upload events, generates CLIP embeddings,
and stores them in Waldo vector DB via SQL over gRPC.

Waldo's gRPC API is SQL-based:
  - Execute(QueryRequest{sql: "..."}) → QueryResponse{result, is_error}
  - Vectors are inserted as literal arrays: [0.12, -0.45, ...]
  - Search uses: SELECT ... WHERE col SIMILAR([vector]) LIMIT n
"""

import json
import logging
import os
import sys
import time

import grpc
import open_clip
import redis
import torch
from PIL import Image

# Generated from Waldo's vecdb.proto — see generate_proto.sh
import vecdb_pb2
import vecdb_pb2_grpc

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger(__name__)

# --- Configuration ---
REDIS_URL = os.environ.get("REDIS_URL", "redis://redis.redis.svc.cluster.local:6379")
WALDO_ADDR = os.environ.get("WALDO_ADDR", "waldo.waldo.svc.cluster.local:50051")
CLIP_MODEL = os.environ.get("CLIP_MODEL", "ViT-B-32")
CLIP_PRETRAINED = os.environ.get("CLIP_PRETRAINED", "openai")
QUEUE_NAME = os.environ.get("QUEUE_NAME", "clip:jobs")
MEDIA_DIR = os.environ.get("MEDIA_DIR", "/app/uploaded_images")
POLL_INTERVAL = int(os.environ.get("POLL_INTERVAL", "2"))
WALDO_TABLE = os.environ.get("WALDO_TABLE", "photos")

# CLIP ViT-B/32 produces 512-dim vectors
VECTOR_DIMS = 512


def load_clip_model():
    """Load CLIP model and preprocessing transform."""
    log.info("Loading CLIP model: %s (pretrained=%s)", CLIP_MODEL, CLIP_PRETRAINED)
    model, _, preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL, pretrained=CLIP_PRETRAINED
    )
    model.eval()
    log.info("CLIP model loaded successfully")
    return model, preprocess


def encode_image(model, preprocess, image_path: str) -> list[float]:
    """Generate CLIP embedding for an image file."""
    image = preprocess(Image.open(image_path).convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        embedding = model.encode_image(image)
        embedding = embedding / embedding.norm(dim=-1, keepdim=True)
    return embedding.squeeze().tolist()


def format_vector(vec: list[float]) -> str:
    """Format a vector as a Waldo SQL literal: [0.12,-0.45,...]"""
    return "[" + ",".join(f"{v:.6f}" for v in vec) + "]"


def waldo_execute(stub, sql: str) -> str:
    """Execute a SQL statement on Waldo. Raises on error."""
    resp = stub.Execute(vecdb_pb2.QueryRequest(sql=sql), timeout=30)
    if resp.is_error:
        raise RuntimeError(f"Waldo SQL error: {resp.result}")
    return resp.result


def ensure_table(stub):
    """Create the photos table in Waldo if it doesn't exist."""
    sql = (
        f"CREATE TABLE IF NOT EXISTS {WALDO_TABLE} ("
        f"id INT PRIMARY KEY, "
        f"room_id VARCHAR(100), "
        f"file_path TEXT, "
        f"embedding VECTOR({VECTOR_DIMS})"
        f")"
    )
    try:
        waldo_execute(stub, sql)
        log.info("Ensured table '%s' exists in Waldo", WALDO_TABLE)
    except RuntimeError as e:
        # Table may already exist — log and continue
        if "already exists" in str(e).lower():
            log.info("Table '%s' already exists", WALDO_TABLE)
        else:
            raise


def store_in_waldo(stub, image_id: int, room_id: str, file_path: str, vector: list[float]):
    """Insert an image embedding into Waldo via SQL."""
    vec_literal = format_vector(vector)
    # Escape single quotes in file_path
    safe_path = file_path.replace("'", "''")
    safe_room = room_id.replace("'", "''")

    sql = (
        f"INSERT INTO {WALDO_TABLE} VALUES ("
        f"{image_id}, '{safe_room}', '{safe_path}', {vec_literal}"
        f")"
    )
    waldo_execute(stub, sql)
    log.info("Stored embedding for image_id=%d in Waldo", image_id)


def process_job(model, preprocess, stub, job_data: dict):
    """Process a single embedding job from Redis."""
    image_id = int(job_data["image_id"])
    file_path = job_data["file_path"]
    room_id = job_data.get("room_id", "")

    # Resolve full path
    full_path = os.path.join(MEDIA_DIR, file_path) if not os.path.isabs(file_path) else file_path

    if not os.path.exists(full_path):
        log.error("Image not found: %s (image_id=%d)", full_path, image_id)
        return

    log.info("Processing image_id=%d, path=%s", image_id, full_path)

    # Generate CLIP embedding
    vector = encode_image(model, preprocess, full_path)
    log.info("Generated %d-dim embedding for image_id=%d", len(vector), image_id)

    # Store in Waldo
    store_in_waldo(stub, image_id, room_id, file_path, vector)


def main():
    """Main worker loop: poll Redis, process jobs, store in Waldo."""
    log.info("Starting CLIP worker")
    log.info("Redis: %s | Waldo: %s | Queue: %s", REDIS_URL, WALDO_ADDR, QUEUE_NAME)

    # Load model
    model, preprocess = load_clip_model()

    # Connect to Redis
    r = redis.from_url(REDIS_URL, decode_responses=True)
    r.ping()
    log.info("Connected to Redis")

    # Connect to Waldo
    channel = grpc.insecure_channel(WALDO_ADDR)
    stub = vecdb_pb2_grpc.VecDBStub(channel)
    log.info("Connected to Waldo at %s", WALDO_ADDR)

    # Ensure table exists
    ensure_table(stub)

    # Poll loop
    log.info("Polling queue '%s' every %ds...", QUEUE_NAME, POLL_INTERVAL)
    while True:
        try:
            result = r.brpop(QUEUE_NAME, timeout=POLL_INTERVAL)
            if result is None:
                continue

            _, raw = result
            job_data = json.loads(raw)
            process_job(model, preprocess, stub, job_data)

        except redis.ConnectionError:
            log.warning("Redis connection lost, reconnecting in %ds...", POLL_INTERVAL)
            time.sleep(POLL_INTERVAL)
            r = redis.from_url(REDIS_URL, decode_responses=True)
        except json.JSONDecodeError as e:
            log.error("Invalid job JSON: %s", e)
        except grpc.RpcError as e:
            log.error("Waldo gRPC error: %s", e)
            time.sleep(1)
        except Exception:
            log.exception("Unexpected error processing job")
            time.sleep(1)


if __name__ == "__main__":
    main()
