FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    NEPTUNE_MODE=offline \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    patch \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --upgrade pip

RUN python -m pip install \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.15.0 \
    torchvision==0.29.2

COPY requirements-docker.txt .

RUN python -m pip install -r requirements-docker.txt

COPY . .

ENTRYPOINT ["python", "-m", "spai"]
