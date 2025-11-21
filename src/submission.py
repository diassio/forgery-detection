import os
import cv2
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
from tqdm import tqdm

from .postprocess import adaptive_refinement, rle_encode
from .utils import get_device


def generate_submission(model, config):
    print("Generating submission...")
    device = get_device()
    if isinstance(model, torch.nn.DataParallel):
        model = model.module
    model.eval()

    base_dir = config['base_dir']
    test_rel = config['paths']['test_dir']
    test_dir = os.path.join(base_dir, test_rel)
    img_size = config['model']['img_size']
    min_area = config['submission']['min_area']
    min_mean_inside = config['submission']['min_mean_inside']

    if not os.path.exists(test_dir):
        print("Test directory not found; skipping submission")
        return

    test_files = sorted([f for f in os.listdir(test_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))])
    results = []
    for fname in tqdm(test_files):
        img_path = os.path.join(test_dir, fname)
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception:
            continue
        orig_size = img.size
        img_r = img.resize((img_size, img_size), resample=Image.BICUBIC)
        img_t = torch.from_numpy(np.array(img_r, np.float32)/255.).permute(2,0,1).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(img_t)
            prob = torch.sigmoid(logits)[0,0].cpu().numpy()
        mask, thr, mu = adaptive_refinement(prob)
        area = np.sum(mask)
        mean_inside = np.mean(prob[mask==1]) if area > 0 else 0.0
        if area < min_area or mean_inside < min_mean_inside:
            rle = "authentic"
        else:
            mask_orig = cv2.resize(mask, orig_size, interpolation=cv2.INTER_NEAREST)
            rle = rle_encode(mask_orig)
        results.append({"case_id": Path(fname).stem, "annotation": rle})
    pd.DataFrame(results).to_csv("submission.csv", index=False)
    print("Submission written to submission.csv")
