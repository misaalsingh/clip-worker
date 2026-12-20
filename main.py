"""CLIP embedding worker.

Polls Redis for image upload events, generates CLIP embeddings,
and stores them in Waldo vector DB via gRPC.
"""

import json
import logging
import os
import struct
import sys
import time

import grpc
import open_clip
import redis
import torch
from PIL import Image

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
        # Normalize to unit vector for cosine similarity
        embedding = embedding / embedding.norm(dim=-1, keepdim=True)
    return embedding.squeeze().tolist()


def encode_text(model, text: str) -> list[float]:
    """Generate CLIP embedding for a text query."""
    tokenizer = open_clip.get_tokenizer(CLIP_MODEL)
    tokens = tokenizer([text])
    with torch.no_grad():
        embedding = model.encode_text(tokens)
        embedding = embedding / embedding.norm(dim=-1, keepdim=True)
    return embedding.squeeze().tolist()


def pack_vector(vec: list[float]) -> bytes:
    """Pack a float vector into bytes for Waldo gRPC."""
    return struct.pack(f"{len(vec)}f", *vec)


def store_in_waldo(waldo_channel, image_id: str, vector: list[float], metadata: dict):
    """Store embedding in Waldo via gRPC.

    Waldo's gRPC API:
      - Insert(id, vector_bytes, metadata_json)
    Adjust the RPC call to match Waldo's actual proto definition.
    """
    try:
        # Import generated proto stubs
        # These will be generated from Waldo's .proto file
        from waldo_pb2 import InsertRequest
        from waldo_pb2_grpc import WaldoStub

        stub = WaldoStub(waldo_channel)
        request = InsertRequest(
            id=image_id,
            vector=pack_vector(vector),
            metadata=json.dumps(metadata),
        )
        stub.Insert(request, timeout=10)
        log.info("Stored embedding for image_id=%s in Waldo", image_id)
    except ImportError:
        # Fallback: raw gRPC call if proto stubs not yet generated
        log.warning(
            "Waldo proto stubs not found — skipping store for image_id=%s. "
            "Generate stubs from Waldo's .proto file.",
            image_id,
        )
    except grpc.RpcError as e:
        log.error("Waldo gRPC error for image_id=%s: %s", image_id, e)
        raise


def process_job(model, preprocess, waldo_channel, job_data: dict):
    """Process a single embedding job from Redis."""
    image_id = job_data["image_id"]
    file_path = job_data["file_path"]
    room_id = job_data.get("room_id", "")

    # Resolve full path
    full_path = os.path.join(MEDIA_DIR, file_path) if not os.path.isabs(file_path) else file_path

    if not os.path.exists(full_path):
        log.error("Image not found: %s (image_id=%s)", full_path, image_id)
        return

    log.info("Processing image_id=%s, path=%s", image_id, full_path)

    # Generate CLIP embedding
    vector = encode_image(model, preprocess, full_path)
    log.info("Generated %d-dim embedding for image_id=%s", len(vector), image_id)

    # Store in Waldo
    metadata = {
        "image_id": image_id,
        "file_path": file_path,
        "room_id": room_id,
    }
    store_in_waldo(waldo_channel, image_id, vector, metadata)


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

    # Open persistent gRPC channel to Waldo
    waldo_channel = grpc.insecure_channel(WALDO_ADDR)
    log.info("Waldo gRPC channel opened")

    # Poll loop
    log.info("Polling queue '%s' every %ds...", QUEUE_NAME, POLL_INTERVAL)
    while True:
        try:
            # BRPOP with timeout for blocking pop
            result = r.brpop(QUEUE_NAME, timeout=POLL_INTERVAL)
            if result is None:
                continue

            _, raw = result
            job_data = json.loads(raw)
            process_job(model, preprocess, waldo_channel, job_data)

        except redis.ConnectionError:
            log.warning("Redis connection lost, reconnecting in %ds...", POLL_INTERVAL)
            time.sleep(POLL_INTERVAL)
            r = redis.from_url(REDIS_URL, decode_responses=True)
        except json.JSONDecodeError as e:
            log.error("Invalid job JSON: %s", e)
        except Exception:
            log.exception("Unexpected error processing job")
            time.sleep(1)


if __name__ == "__main__":
    main()
