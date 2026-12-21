FROM python:3.12-slim

WORKDIR /app

# Install system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps (CPU-only torch from PyTorch index)
COPY requirements.txt .
RUN pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.txt

COPY . .

# Pre-download CLIP model weights at build time (avoids runtime internet dependency)
RUN python -c "import open_clip; open_clip.create_model('ViT-B-32', pretrained='openai')"

CMD ["python", "main.py"]
