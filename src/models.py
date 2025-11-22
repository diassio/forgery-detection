import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel
try:
    import kagglehub  # lightweight; only used when kaggle backbone requested
except ImportError:
    kagglehub = None

class LightweightCNNDecoder(nn.Module):
    def __init__(self, in_ch=768):
        super().__init__()
        self.project = nn.Sequential(
            nn.Conv2d(in_ch, 64, kernel_size=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        self.layer1 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        self.out_layer = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, f, target_size):
        x = self.project(f)
        x = F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
        x = self.layer1(x)
        return self.out_layer(x)

class DinoHybrid(nn.Module):
    def __init__(self, dino_path: str):
        """Hybrid segmentation model using DINOv2 encoder.

        dino_path can be either:
        - HuggingFace repo id (e.g. 'facebook/dinov2-base')
        - Local directory containing a transformer model
        - A Kaggle model spec in the form 'kaggle:metaresearch/dinov2/pyTorch/base'
        """
        super().__init__()
        if dino_path.startswith("kaggle:"):
            if kagglehub is None:
                raise ImportError("kagglehub not installed. Install with `pip install kagglehub`." )
            kaggle_spec = dino_path.split("kaggle:", 1)[1]
            download_dir = kagglehub.model_download(kaggle_spec)
            self.encoder = AutoModel.from_pretrained(download_dir)
        else:
            self.encoder = AutoModel.from_pretrained(dino_path)
        self.decoder = LightweightCNNDecoder()

    def set_grad_state(self, unfreeze: bool):
        # Default: freeze all
        for p in self.encoder.parameters():
            p.requires_grad = False
        if unfreeze:
            print("Unfreezing top DINOv2 layers...")
            for p in self.encoder.encoder.layer[-2:].parameters():
                p.requires_grad = True
            for p in self.encoder.layernorm.parameters():
                p.requires_grad = True
        else:
            print("DINOv2 encoder frozen.")

    def forward(self, x: torch.Tensor):
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        outputs = self.encoder(pixel_values=(x - mean) / std)
        patch_tokens = outputs.last_hidden_state[:, 1:, :]
        B, N, C = patch_tokens.shape
        H_grid = int(math.sqrt(N))
        features = patch_tokens.permute(0, 2, 1).reshape(B, C, H_grid, H_grid)
        return self.decoder(features, (x.shape[2], x.shape[3]))
