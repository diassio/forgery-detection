# Biomedical Copy-Move Forgery Detection

A DINOv2-based segmentation model optimized for A100 GPUs. This pipeline detects and segments forged regions in biomedical images using a staged training approach (Warmup → Fine-tuning).

## Kaggle DINOv2 Backbone Support

You can load the official DINOv2 weights from Kaggle Models using the `kagglehub` integration.

### 1. Install Dependencies
Torch >= 2.6.0 is required by recent `transformers` security checks:
```bash
pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install kagglehub
```

### 2. Kaggle Credentials
Create `~/.kaggle/kaggle.json` from your Kaggle Account settings (API section):
```bash
mkdir -p ~/.kaggle
chmod 700 ~/.kaggle
echo '{"username":"YOUR_USERNAME","key":"YOUR_KEY"}' > ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```
Never commit this file.

### 3. Configure Backbone
In `config.yaml`:
```yaml
model:
    backbone: kaggle:metaresearch/dinov2/pyTorch/base
```
Or revert to HuggingFace:
```yaml
model:
    backbone: facebook/dinov2-base
```

### 4. How Loading Works
If the string starts with `kaggle:`, the code runs:
```python
download_dir = kagglehub.model_download("metaresearch/dinov2/pyTorch/base")
AutoModel.from_pretrained(download_dir)
```
Weights are cached under `~/.cache/kagglehub/`.

### 5. Legacy Script Example
`legacy_train.py` sets:
```python
DINO_PATH = "kaggle:metaresearch/dinov2/pyTorch/base"
```

### 6. Troubleshooting
- Torch version errors: upgrade as shown above.
- Credential errors: check file permissions (600) and path.
- First run slow: one-time 300MB download.
- Multi-GPU: DataParallel works unchanged.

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