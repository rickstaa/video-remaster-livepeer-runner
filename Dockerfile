# video-remaster app: RIFE interpolation + Real-ESRGAN upscaling on CUDA.
#
# Base is plain python-slim rather than nvidia/cuda: the torch cu124 wheels ship
# the CUDA runtime libraries themselves, and the nvidia container runtime injects
# the driver. That keeps the image far smaller and matches the other example apps.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg curl unzip ca-certificates git \
    && rm -rf /var/lib/apt/lists/*

# Torch first, from the CUDA index, so the layer caches independently of the app.
RUN pip install --index-url https://download.pytorch.org/whl/cu124 "torch>=2.5"
RUN pip install \
        "aiohttp>=3.10" "numpy>=2.0" "spandrel>=0.4.2" \
        "livepeer-gateway @ git+https://github.com/livepeer/livepeer-python-gateway@rs/live-runner-payments"

WORKDIR /app

# Weights are baked in: a cold start must never wait on a download, and the
# runtime container has no egress at all (see compose.yml).
COPY scripts/fetch_weights.sh scripts/
RUN bash scripts/fetch_weights.sh /app/weights

COPY video_remaster/ video_remaster/
COPY model/ model/
COPY runner.py client.py ./

EXPOSE 8989

ENTRYPOINT ["python", "runner.py"]
