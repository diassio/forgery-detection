# Biomedical Copy-Move Forgery Detection

A DINOv2-based segmentation model optimized for A100 GPUs. This pipeline detects and segments forged regions in biomedical images using a staged training approach (Warmup → Fine-tuning).

## 1. Quick Start (Docker)

We use Docker to handle CUDA dependencies and data mounting.

**Build the environment:**
```bash
make build
make run
```

## 2. Training
The training script (train_staged_a100.py) automatically handles:

    Stage 1 (Warmup): Trains decoder only (5 epochs).

    Stage 2 (Fine-tune): Unfreezes DINOv2 encoder (15 epochs).

Logging: Tracks Loss/F1 in Weights & Biases.

**Run command (inside container):**

```bash
python main.py
```