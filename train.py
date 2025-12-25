# train.py
import argparse
import os
import time
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from model import TabularHRM, TabularHRMConfig
from data_processing import load_datasets


def train_epoch(model, loader, optimizer, device):
    model.train()
    loss_fn = nn.BCEWithLogitsLoss()
    total_loss = 0.0

    for batch in loader:
        batch["num"] = batch["num"].to(device)
        batch["bin"] = batch["bin"].to(device)
        batch["cat"] = [c.to(device) for c in batch["cat"]]
        batch["y"] = batch["y"].to(device)

        optimizer.zero_grad()
        logits = model(batch)["y"].squeeze(1)
        loss = loss_fn(logits, batch["y"])
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(batch["y"])

    return total_loss / len(loader.dataset)


@torch.no_grad()
def eval_epoch(model, loader, device):
    model.eval()
    ys, ps = [], []

    for batch in loader:
        batch["num"] = batch["num"].to(device)
        batch["bin"] = batch["bin"].to(device)
        batch["cat"] = [c.to(device) for c in batch["cat"]]
        batch["y"] = batch["y"].to(device)

        logits = model(batch)["y"].squeeze(1)
        probs = torch.sigmoid(logits)

        ys.append(batch["y"].cpu())
        ps.append(probs.cpu())

    y = torch.cat(ys).numpy()
    p = torch.cat(ps).numpy()
    return roc_auc_score(y, p)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="./dataset")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--patience", type=int, default=4)
    args = parser.parse_args()

    print("=" * 60)
    print("Loan Payback Training")
    print("Start:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print("=" * 60)

    train_ds, val_ds, meta = load_datasets(args.data_dir)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    cfg = TabularHRMConfig(
        numeric_dim=meta["num_dim"],
        binary_dim=meta["bin_dim"],
        cat_vocab_sizes=meta["cat_sizes"],
        cat_emb_dims=meta["cat_emb_dims"],
        hidden_size=128,
        output_heads={"y": 1},
    )

    model = TabularHRM(cfg).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    os.makedirs("checkpoints", exist_ok=True)

    best_auc = 0.0
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, train_loader, optimizer, args.device)
        auc = eval_epoch(model, val_loader, args.device)

        improved = auc > best_auc
        if improved:
            best_auc = auc
            no_improve = 0
            torch.save(model.state_dict(), "checkpoints/best.pt")
            torch.save(meta, "checkpoints/meta.pt")
        else:
            no_improve += 1

        print(f"Epoch {epoch:03d} | Loss {loss:.4f} | AUC {auc:.4f}{' *' if improved else ''}")

        if no_improve >= args.patience:
            print("Early stopping triggered.")
            break

    print("=" * 60)
    print(f"Best Validation AUC: {best_auc:.4f}")
    print("End:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print("=" * 60)


if __name__ == "__main__":
    main()
