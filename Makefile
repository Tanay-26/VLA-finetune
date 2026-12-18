.PHONY: help install dev data inspect pretrain finetune ablate report all fast test lint format clean docker-build docker-run wandb-sync

PY ?= python3
VENV ?= .venv
BIN := $(VENV)/bin
SEEDS ?= 0,1

help:                   ## show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

$(BIN)/python:
	$(PY) -m venv $(VENV)

install: $(BIN)/python  ## create the venv and install the package
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -e .

dev: $(BIN)/python      ## install with the test/lint extras
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -e ".[dev]"

data: ## generate the LIBERO-format demonstration dataset
	$(BIN)/vla data -c configs/pretrain.yaml
	$(BIN)/vla data -c configs/finetune.yaml

inspect: ## dataset statistics: episode lengths, action ranges, instructions
	$(BIN)/vla inspect -c configs/finetune.yaml

pretrain: ## stage 1: train the base VLA on the pre-training task distribution
	$(BIN)/vla pretrain -c configs/pretrain.yaml

finetune: ## fine-tune one configuration (LoRA by default)
	$(BIN)/vla train -c configs/finetune.yaml

ablate: ## stage 2: LoRA-versus-baseline sweep across seeds
	$(BIN)/vla ablate -c configs/finetune.yaml --seeds $(SEEDS) --report

report: ## re-render figures and report.html from ablations.json
	$(BIN)/vla report -c configs/finetune.yaml

all: ## pretrain -> ablate -> report (the full experiment)
	$(BIN)/vla all -c configs/finetune.yaml --pretrain-config configs/pretrain.yaml --seeds $(SEEDS)

fast: ## smoke test: every stage end to end on a tiny config (~1 min)
	$(BIN)/vla train -c configs/fast.yaml
	$(BIN)/vla eval -c configs/fast.yaml

test: ## run the test suite
	$(BIN)/pytest tests -q

lint: ## ruff check
	$(BIN)/ruff check src tests scripts

format: ## ruff format
	$(BIN)/ruff format src tests scripts

wandb-sync: ## upload offline W&B runs (needs WANDB_API_KEY)
	$(BIN)/wandb sync runs/wandb/wandb/offline-run-*

clean: ## delete generated datasets, runs and caches
	$(BIN)/python scripts/clean.py

docker-build: ## build the container image
	docker build -t vla-finetune-libero .

docker-run: ## run the smoke pipeline in the container
	docker run --rm -v "$$(pwd)/runs:/app/runs" -v "$$(pwd)/data:/app/data" vla-finetune-libero
