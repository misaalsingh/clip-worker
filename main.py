"""CLIP embedding worker.

Two functions in one process, sharing one model:
  1. Redis poll loop — consumes image upload jobs, encodes images, stores in Waldo
  2. HTTP server — encodes text queries for the backend's search endpoint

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
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler

import grpc
import open_clip
import redis
import torch
from PIL import Image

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
HTTP_PORT = int(os.environ.get("HTTP_PORT", "8080"))

VECTOR_DIMS = 512  # CLIP ViT-B/32

# --- Shared model (set in main, used by both Redis loop and HTTP server) ---
_model = None
_preprocess = None
_tokenizer = None


def load_clip_model():
    global _model, _preprocess, _tokenizer
    log.info("Loading CLIP model: %s (pretrained=%s)", CLIP_MODEL, CLIP_PRETRAINED)
    _model, _, _preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL, pretrained=CLIP_PRETRAINED
    )
    _model.eval()
    _tokenizer = open_clip.get_tokenizer(CLIP_MODEL)
    log.info("CLIP model loaded successfully")


def encode_image(image_path: str) -> list[float]:
    image = _preprocess(Image.open(image_path).convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        embedding = _model.encode_image(image)
        embedding = embedding / embedding.norm(dim=-1, keepdim=True)
    return embedding.squeeze().tolist()


def encode_text(text: str) -> list[float]:
    tokens = _tokenizer([text])
    with torch.no_grad():
        embedding = _model.encode_text(tokens)
        embedding = embedding / embedding.norm(dim=-1, keepdim=True)
    return embedding.squeeze().tolist()


def format_vector(vec: list[float]) -> str:
    return "[" + ",".join(f"{v:.6f}" for v in vec) + "]"


def waldo_execute(stub, sql: str) -> str:
    resp = stub.Execute(vecdb_pb2.QueryRequest(sql=sql), timeout=30)
    if resp.is_error:
        raise RuntimeError(f"Waldo SQL error: {resp.result}")
    return resp.result


def ensure_table(stub):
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
        if "already exists" in str(e).lower():
            log.info("Table '%s' already exists", WALDO_TABLE)
        else:
            raise


def store_in_waldo(stub, image_id: int, room_id: str, file_path: str, vector: list[float]):
    vec_literal = format_vector(vector)
    safe_path = file_path.replace("'", "''")
    safe_room = room_id.replace("'", "''")
    sql = (
        f"INSERT INTO {WALDO_TABLE} VALUES ("
        f"{image_id}, '{safe_room}', '{safe_path}', {vec_literal}"
        f")"
    )
    waldo_execute(stub, sql)
    log.info("Stored embedding for image_id=%d in Waldo", image_id)


def process_job(stub, job_data: dict):
    image_id = int(job_data["image_id"])
    file_path = job_data["file_path"]
    room_id = job_data.get("room_id", "")

    full_path = os.path.join(MEDIA_DIR, file_path) if not os.path.isabs(file_path) else file_path

    if not os.path.exists(full_path):
        log.error("Image not found: %s (image_id=%d)", full_path, image_id)
        return

    log.info("Processing image_id=%d, path=%s", image_id, full_path)
    vector = encode_image(full_path)
    log.info("Generated %d-dim embedding for image_id=%d", len(vector), image_id)
    store_in_waldo(stub, image_id, room_id, file_path, vector)


# --- HTTP server for text encoding ---

class TextEncodeHandler(BaseHTTPRequestHandler):
    """Handles POST /encode-text with JSON body {"text": "query string"}."""

    def do_POST(self):
        if self.path != "/encode-text":
            self.send_error(404)
            return

        content_length = int(self.headers.get("Content-Length", 0))
        if content_length == 0:
            self.send_error(400, "Empty body")
            return

        body = json.loads(self.rfile.read(content_length))
        text = body.get("text", "").strip()
        if not text:
            self.send_error(400, "Missing 'text' field")
            return

        vector = encode_text(text)
        response = json.dumps({"vector": vector})

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(response.encode())

    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')
            return
        self.send_error(404)

    def log_message(self, format, *args):
        log.info("HTTP %s", format % args)


def start_http_server():
    server = HTTPServer(("0.0.0.0", HTTP_PORT), TextEncodeHandler)
    log.info("HTTP server listening on port %d", HTTP_PORT)
    server.serve_forever()


# --- Main ---

def main():
    log.info("Starting CLIP worker")
    log.info("Redis: %s | Waldo: %s | Queue: %s | HTTP: %d", REDIS_URL, WALDO_ADDR, QUEUE_NAME, HTTP_PORT)

    load_clip_model()

    # Start HTTP server in background thread
    http_thread = threading.Thread(target=start_http_server, daemon=True)
    http_thread.start()

    # Connect to Redis
    r = redis.from_url(REDIS_URL, decode_responses=True)
    r.ping()
    log.info("Connected to Redis")

    # Connect to Waldo
    channel = grpc.insecure_channel(WALDO_ADDR)
    stub = vecdb_pb2_grpc.VecDBStub(channel)
    log.info("Connected to Waldo at %s", WALDO_ADDR)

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
            process_job(stub, job_data)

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
