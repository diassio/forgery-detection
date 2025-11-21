import os
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

def generate_folds(base_dir: str, auth_rel: str, forg_rel: str, mask_rel: str, val_ratio: float, seed: int, output_dir: str):
    auth_dir = os.path.join(base_dir, auth_rel)
    forg_dir = os.path.join(base_dir, forg_rel)
    mask_dir = os.path.join(base_dir, mask_rel)

    all_auth = [os.path.join(auth_dir, f) for f in os.listdir(auth_dir)] if os.path.exists(auth_dir) else []
    all_forg = [os.path.join(forg_dir, f) for f in os.listdir(forg_dir)] if os.path.exists(forg_dir) else []

    train_auth, val_auth = train_test_split(all_auth, test_size=val_ratio, random_state=seed) if all_auth else ([], [])
    train_forg, val_forg = train_test_split(all_forg, test_size=val_ratio, random_state=seed) if all_forg else ([], [])

    def rows(img_paths, label):
        data = []
        for p in img_paths:
            stem = Path(p).stem
            mask_path = os.path.join(mask_dir, stem + ".npy")
            data.append({"image_path": p, "mask_path": mask_path if os.path.exists(mask_path) else "", "label": label})
        return data

    train_rows = rows(train_auth, 0) + rows(train_forg, 1)
    val_rows = rows(val_auth, 0) + rows(val_forg, 1)

    train_df = pd.DataFrame(train_rows)
    val_df = pd.DataFrame(val_rows)

    os.makedirs(output_dir, exist_ok=True)
    train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(output_dir, "val.csv"), index=False)

    return train_df, val_df
