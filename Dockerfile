# Use the official PyTorch image with CUDA 12.4 support for A100 optimization
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

# Prevent interactive prompts during package installation
ENV DEBIAN_FRONTEND=noninteractive

# 1. Set terminal type for Tmux
# Without this, tmux and other CLI tools may look colorless or break in Docker
ENV TERM=xterm-256color

# 2. Install system dependencies
# Added 'git-lfs' (often needed for HuggingFace/WandB artifacts) 
# Added 'htop' and 'vim' (useful companions when using tmux)
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    git \
    git-lfs \
    wget \
    unzip \
    tmux \
    vim \
    htop \
    && rm -rf /var/lib/apt/lists/*

# Set the working directory inside the container
WORKDIR /workspace

# 3. Install Python dependencies
# Added 'wandb' here. 
# Using 'opencv-python-headless' is correct for server/docker environments.
RUN pip install --no-cache-dir \
    opencv-python-headless \
    pandas \
    numpy \
    scikit-learn \
    transformers \
    tqdm \
    albumentations \
    matplotlib \
    Pillow \
    accelerate \
    wandb

# (Optional) Pre-download DINOv2 model to cache it in the image
RUN python -c "from transformers import AutoModel, AutoImageProcessor; \
    AutoModel.from_pretrained('facebook/dinov2-base'); \
    AutoImageProcessor.from_pretrained('facebook/dinov2-base')"

# Default command
CMD ["/bin/bash"]