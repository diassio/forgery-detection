# Legacy monolithic script preserved after refactor
import os
import cv2
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from pathlib import Path
from PIL import Image
from sklearn.model_selection import train_test_split
from transformers import AutoModel
from tqdm import tqdm
import wandb

BASE_DIR  = "/hdd/dias/kaggle"
AUTH_DIR  = os.path.join(BASE_DIR, "train_images/authentic")
FORG_DIR  = os.path.join(BASE_DIR, "train_images/forged")
MASK_DIR  = os.path.join(BASE_DIR, "train_masks")
TEST_DIR  = os.path.join(BASE_DIR, "test_images")
DINO_PATH = "kaggle:metaresearch/dinov2/pyTorch/base"  # uses kagglehub to download weights
IMG_SIZE = 518
BATCH_SIZE = 64
NUM_WORKERS = 16
EPOCHS = 50
STAGES = [
    {"name": "warmup",   "epochs": 5,  "lr": 1e-3, "unfreeze": False},
    {"name": "finetune", "epochs": 45, "lr": 2e-5, "unfreeze": True}
]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
    def __init__(self, dino_path):
        super().__init__()
        if dino_path.startswith("kaggle:"):
            try:
                import kagglehub
            except ImportError:
                raise ImportError("kagglehub not installed. Install with `pip install kagglehub`.")
            kaggle_spec = dino_path.split("kaggle:", 1)[1]
            download_dir = kagglehub.model_download(kaggle_spec)
            self.encoder = AutoModel.from_pretrained(download_dir)
        else:
            self.encoder = AutoModel.from_pretrained(dino_path)
        self.decoder = LightweightCNNDecoder()
    def set_grad_state(self, unfreeze):
        for p in self.encoder.parameters():
            p.requires_grad = False
        if unfreeze:
            for p in self.encoder.encoder.layer[-2:].parameters():
                p.requires_grad = True
            for p in self.encoder.layernorm.parameters():
                p.requires_grad = True
    def forward(self, x):
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        outputs = self.encoder(pixel_values=(x - mean) / std)
        patch_tokens = outputs.last_hidden_state[:, 1:, :]
        B, N, C = patch_tokens.shape
        H_grid = int(math.sqrt(N))
        features = patch_tokens.permute(0, 2, 1).reshape(B, C, H_grid, H_grid)
        return self.decoder(features, (x.shape[2], x.shape[3]))

class ForgeryDataset(Dataset):
    def __init__(self, auth_paths, forg_paths, mask_dir, img_size=IMG_SIZE):
        self.samples = []
        self.img_size = img_size
        for p in forg_paths:
            m = os.path.join(mask_dir, Path(p).stem + ".npy")
            self.samples.append((p, m if os.path.exists(m) else None, 1))
        for p in auth_paths:
            self.samples.append((p, None, 0))
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        img_path, mask_path, label = self.samples[idx]
        try: img = Image.open(img_path).convert("RGB")
        except: img = Image.new("RGB", (self.img_size, self.img_size))
        img_r = img.resize((self.img_size, self.img_size), resample=Image.BICUBIC)
        img_np = np.array(img_r, dtype=np.float32) / 255.0
        img_t = torch.from_numpy(img_np).permute(2, 0, 1)
        if mask_path is None:
            mask = np.zeros((self.img_size, self.img_size), dtype=np.float32)
        else:
            try:
                m = np.load(mask_path)
                if m.ndim == 3: m = np.max(m, axis=0)
                mask = (m > 0).astype(np.float32)
                mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
            except:
                mask = np.zeros((self.img_size, self.img_size), dtype=np.float32)
        return img_t, torch.from_numpy(mask).unsqueeze(0)

def adaptive_refinement(prob_map):
    if torch.is_tensor(prob_map): prob_map = prob_map.cpu().numpy()
    gx = cv2.Sobel(prob_map, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(prob_map, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx**2 + gy**2)
    grad_norm = grad_mag / (grad_mag.max() + 1e-6)
    enhanced = 0.6 * prob_map + 0.4 * grad_norm
    enhanced = cv2.GaussianBlur(enhanced, (3,3), 0)
    mu = np.mean(enhanced)
    sigma = np.std(enhanced)
    threshold = mu + 0.3 * sigma
    mask = (enhanced > threshold).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    return mask, threshold, mu

def rle_encode(mask):
    pixels = mask.flatten()
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return ' '.join(str(x) for x in runs)

def train_pipeline():
    wandb.init(project="dino-a100-power", config={"img_size": IMG_SIZE, "batch": BATCH_SIZE})
    try:
        all_auth = [os.path.join(AUTH_DIR, f) for f in os.listdir(AUTH_DIR)]
        all_forg = [os.path.join(FORG_DIR, f) for f in os.listdir(FORG_DIR)]
    except: print("Check paths"); return
    train_auth, val_auth = train_test_split(all_auth, test_size=0.1, random_state=42)
    train_forg, val_forg = train_test_split(all_forg, test_size=0.1, random_state=42)
    train_ds = ForgeryDataset(train_auth, train_forg, MASK_DIR)
    val_ds = ForgeryDataset(val_auth, val_forg, MASK_DIR)
    train_targets = [s[2] for s in train_ds.samples]
    weights = 1. / np.bincount(train_targets)
    samples_weights = [weights[t] for t in train_targets]
    sampler = WeightedRandomSampler(samples_weights, len(samples_weights))
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    model = DinoHybrid(DINO_PATH).to(DEVICE)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    criterion = nn.BCEWithLogitsLoss()
    best_f1 = 0.0
    global_step = 0
    for stage in STAGES:
        m = model.module if isinstance(model, nn.DataParallel) else model
        m.set_grad_state(stage['unfreeze'])
        optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=stage['lr'])
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=stage['epochs'])
        for epoch in range(stage['epochs']):
            model.train()
            train_loss = 0
            loop = tqdm(train_loader, desc=f"Ep {epoch+1}")
            for img, mask in loop:
                img, mask = img.to(DEVICE), mask.to(DEVICE)
                optimizer.zero_grad()
                logits = model(img)
                loss = criterion(logits, mask)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
                global_step += 1
                wandb.log({"loss": loss.item()}, step=global_step)
                loop.set_postfix(loss=loss.item())
            scheduler.step()
            model.eval()
            val_f1_accum = 0
            count = 0
            with torch.no_grad():
                for img, mask in val_loader:
                    img, mask = img.to(DEVICE), mask.to(DEVICE)
                    logits = model(img)
                    probs = torch.sigmoid(logits)
                    preds = (probs > 0.5).float()
                    tp = (preds * mask).sum()
                    fp = (preds * (1-mask)).sum()
                    fn = ((1-preds) * mask).sum()
                    f1 = (2*tp) / (2*tp + fp + fn + 1e-6)
                    val_f1_accum += f1.item()
                    count += 1
            avg_f1 = val_f1_accum / count
            wandb.log({"val_f1": avg_f1, "stage": stage['name']})
            if avg_f1 > best_f1:
                best_f1 = avg_f1
                state = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
                torch.save(state, "best_dino_a100.pth")
    return model

def generate_submission(model):
    if isinstance(model, nn.DataParallel): model = model.module
    model.eval()
    if not os.path.exists(TEST_DIR): return
    test_files = sorted([f for f in os.listdir(TEST_DIR) if f.lower().endswith(('.png', '.jpg'))])
    results = []
    for fname in test_files:
        img_path = os.path.join(TEST_DIR, fname)
        try: img = Image.open(img_path).convert("RGB")
        except: continue
        orig_size = img.size
        img_r = img.resize((IMG_SIZE, IMG_SIZE), resample=Image.BICUBIC)
        img_t = torch.from_numpy(np.array(img_r, np.float32)/255.).permute(2,0,1).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            logits = model(img_t)
            prob = torch.sigmoid(logits)[0,0].cpu().numpy()
        mask, thr, mu = adaptive_refinement(prob)
        area = np.sum(mask)
        mean_inside = np.mean(prob[mask==1]) if area > 0 else 0.0
        if area < 400 or mean_inside < 0.35:
            rle = "authentic"
        else:
            mask_orig = cv2.resize(mask, orig_size, interpolation=cv2.INTER_NEAREST)
            rle = rle_encode(mask_orig)
        results.append({"case_id": Path(fname).stem, "annotation": rle})
    pd.DataFrame(results).to_csv("submission.csv", index=False)

if __name__ == "__main__":
    model = train_pipeline()
    if model:
        generate_submission(model)
