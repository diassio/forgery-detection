import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm
import wandb
import pandas as pd

from .models import DinoHybrid
from .dataset import ForgeryDataset
from .utils import compute_f1, build_sampler, get_device


def train_model(config):
    device = get_device()
    stages = config['training']['stages']
    img_size = config['model']['img_size']
    batch_size = config['training']['batch_size']
    num_workers = config['training']['num_workers']
    save_path = config['training']['model_save_path']

    wandb.init(project=config['logging']['project'], config={"img_size": img_size, "batch": batch_size})

    train_df = pd.read_csv(os.path.join('folds', 'train.csv'))
    val_df = pd.read_csv(os.path.join('folds', 'val.csv'))

    train_dataset = ForgeryDataset(train_df, img_size)
    val_dataset = ForgeryDataset(val_df, img_size)

    train_labels = [int(l) for l in train_df['label'].tolist()]
    sample_weights = build_sampler(train_labels)
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = DinoHybrid(config['model']['backbone']).to(device)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    criterion = nn.BCEWithLogitsLoss()
    best_f1 = 0.0
    global_step = 0

    for stage in stages:
        print(f"\nStage {stage['name']} | epochs={stage['epochs']} | unfreeze={stage['unfreeze']}")
        m = model.module if isinstance(model, nn.DataParallel) else model
        m.set_grad_state(stage['unfreeze'])

        lr = float(stage['lr'])
        optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(stage['epochs']))

        for epoch in range(stage['epochs']):
            model.train()
            running_loss = 0.0
            loop = tqdm(train_loader, desc=f"Ep {epoch+1}")
            for imgs, masks, labels in loop:
                imgs, masks = imgs.to(device), masks.to(device)
                optimizer.zero_grad()
                logits = model(imgs)
                loss = criterion(logits, masks)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                global_step += 1
                wandb.log({"loss": loss.item()}, step=global_step)
                loop.set_postfix(loss=loss.item())
            scheduler.step()

            model.eval()
            val_f1_sum = 0.0
            batches = 0
            with torch.no_grad():
                for imgs, masks, labels in val_loader:
                    imgs, masks = imgs.to(device), masks.to(device)
                    logits = model(imgs)
                    probs = torch.sigmoid(logits)
                    preds = (probs > 0.5).float()
                    val_f1_sum += compute_f1(preds, masks)
                    batches += 1
            avg_f1 = val_f1_sum / max(batches, 1)
            wandb.log({"val_f1": avg_f1, "stage": stage['name']})
            print(f"Epoch {epoch+1}: loss={running_loss/len(train_loader):.4f} val_f1={avg_f1:.4f}")

            if avg_f1 > best_f1:
                best_f1 = avg_f1
                state = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
                torch.save(state, save_path)
                print("Saved new best model")
    return model
