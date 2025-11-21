# Image Name
IMAGE_NAME = dino
TAG = latest
CONTAINER_NAME = forensic_container

# Data paths
DATA_DIR = /hdd/dias/kaggle
CODE_DIR = $(shell pwd)

# Auto-detect WandB Key from host environment
# Usage: export WANDB_API_KEY=your_key_here in your terminal before running make
WANDB_KEY ?= $(WANDB_API_KEY)

.PHONY: build run train clean help stop

help:
	@echo "Usage:"
	@echo "  make build   - Build the Docker image"
	@echo "  make run     - Start interactive shell (supports Tmux & WandB)"
	@echo "  make train   - Run the training script directly"
	@echo "  make stop    - Stop the running container"
	@echo "  make clean   - Remove the Docker image"

build:
	docker build -t $(IMAGE_NAME):$(TAG) .

# Interactive mode (Best for Tmux usage)
# - Maps host terminal colors for Tmux
# - Passes WandB key
# - Names the container so you can re-attach later if needed
run:
	@if [ -z "$(WANDB_KEY)" ]; then echo "WARNING: WANDB_API_KEY is not set. WandB logging may fail."; fi
	docker run --gpus all -it --rm \
		--name $(CONTAINER_NAME) \
		--shm-size=64g \
		--ipc=host \
		-e TERM=xterm-256color \
		-e WANDB_API_KEY=$(WANDB_KEY) \
		-v $(CODE_DIR):/workspace \
		-v $(DATA_DIR):/hdd/dias/kaggle \
		$(IMAGE_NAME):$(TAG)

# Non-interactive training
train:
	@if [ -z "$(WANDB_KEY)" ]; then echo "ERROR: WANDB_API_KEY is missing."; exit 1; fi
	docker run --gpus all --rm \
		--shm-size=64g \
		--ipc=host \
		-e WANDB_API_KEY=$(WANDB_KEY) \
		-v $(CODE_DIR):/workspace \
		-v $(DATA_DIR):/hdd/dias/kaggle \
		$(IMAGE_NAME):$(TAG) \
		python train_staged_a100.py

stop:
	docker stop $(CONTAINER_NAME)

clean:
	docker rmi $(IMAGE_NAME):$(TAG)