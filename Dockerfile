# CPU image: the whole pipeline (data, training, closed-loop evaluation) runs
# without a GPU at this model size. For GPU training, swap the base image for
# pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime and keep everything else.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    WANDB_MODE=offline \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -e .

COPY configs ./configs
COPY scripts ./scripts
COPY tests ./tests

# default: the smoke pipeline, which needs no network and finishes in ~1 minute
CMD ["sh", "-c", "vla train -c configs/fast.yaml && vla eval -c configs/fast.yaml"]
