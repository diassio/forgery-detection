import os
import yaml
import torch
import numpy as np


def load_config(path: str):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_f1(preds: torch.Tensor, mask: torch.Tensor):
    tp = (preds * mask).sum()
    fp = (preds * (1 - mask)).sum()
    fn = ((1 - preds) * mask).sum()
    f1 = (2 * tp) / (2 * tp + fp + fn + 1e-6)
    return f1.item()


def build_sampler(dataset_labels):
    weights = 1.0 / np.bincount(dataset_labels)
    return [weights[t] for t in dataset_labels]
