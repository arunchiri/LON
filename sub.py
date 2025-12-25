# sub.py
import torch
import pandas as pd
from torch.utils.data import DataLoader

from model import TabularHRM, TabularHRMConfig
from data_processing import TabularDataset


@torch.no_grad()
def main():
    df = pd.read_csv("dataset/test.csv")
    meta = torch.load("checkpoints/meta.pt")

    for c in meta["cat_cols"]:
        df[c] = df[c].astype("category").cat.codes

    ds = TabularDataset(
        df,
        meta["num_cols"],
        meta["bin_cols"],
        meta["cat_cols"],
        meta["scaler"],
        train=False,
    )

    loader = DataLoader(ds, batch_size=512)

    cfg = TabularHRMConfig(
        numeric_dim=meta["num_dim"],
        binary_dim=meta["bin_dim"],
        cat_vocab_sizes=meta["cat_sizes"],
        cat_emb_dims=meta["cat_emb_dims"],
        hidden_size=128,
        output_heads={"y": 1},
    )

    model = TabularHRM(cfg)
    model.load_state_dict(torch.load("checkpoints/best.pt", map_location="cpu"))
    model.eval()

    preds = []
    for batch in loader:
        logits = model(batch)["y"].squeeze(1)
        preds.append(torch.sigmoid(logits))

    preds = torch.cat(preds).numpy()

    submission = pd.DataFrame({
        "id": df["id"],
        "loan_paid_back": preds
    })

    submission.to_csv("submission.csv", index=False)
    print("submission.csv created")


if __name__ == "__main__":
    main()
