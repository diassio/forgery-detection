import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from pathlib import Path
from PIL import Image
import cv2

class ForgeryDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_size: int):
        self.df = df.reset_index(drop=True)
        self.img_size = img_size

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row["image_path"]
        mask_path = row.get("mask_path", None)
        label = int(row.get("label", 0))

        try:
            img = Image.open(img_path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (self.img_size, self.img_size))

        img_r = img.resize((self.img_size, self.img_size), resample=Image.BICUBIC)
        img_np = np.array(img_r, dtype=np.float32) / 255.0
        img_t = torch.from_numpy(img_np).permute(2, 0, 1)

        if not mask_path or not os.path.exists(mask_path):
            mask = np.zeros((self.img_size, self.img_size), dtype=np.float32)
        else:
            try:
                m = np.load(mask_path)
                if m.ndim == 3:
                    m = np.max(m, axis=0)
                mask = (m > 0).astype(np.float32)
                mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
            except Exception:
                mask = np.zeros((self.img_size, self.img_size), dtype=np.float32)

        return img_t, torch.from_numpy(mask).unsqueeze(0), torch.tensor(label, dtype=torch.float32)
