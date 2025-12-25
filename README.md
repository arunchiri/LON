# Loan Payback Prediction (TabularHRM)

This repository contains a PyTorch-based tabular model for predicting loan payback (binary target).

## Contents
- `train.py` — training loop, checkpoint saving (`checkpoints/best.pt`, `checkpoints/meta.pt`).
- `model.py` — `TabularHRM` model and `TabularHRMConfig`.
- `data_processing.py` — dataset loading and preprocessing utilities.
- `sub.py` — script to generate submission / inference using saved checkpoints.
- `dataset/` — example CSVs: `train.csv`, `test.csv`, `sample_submission.csv`.

## Requirements
- Python 3.8+
- PyTorch (match your CUDA or CPU environment)
- scikit-learn
- pandas
- numpy
- tqdm

Install (example):

```
pip install torch scikit-learn pandas numpy tqdm
```

Or using conda (recommended if you need CUDA):

```
conda create -n hrm_env python=3.10 -y
conda activate hrm_env
pip install torch scikit-learn pandas numpy tqdm
```

## Quickstart — Training

Place your dataset files in the `dataset/` directory (the repo includes example CSVs).

Train the model with:

```
python train.py --data_dir dataset --epochs 30 --batch_size 256 --lr 1e-3
```

Key outputs are saved in the `checkpoints/` folder:
- `best.pt` — model state dict for the best validation AUC.
- `meta.pt` — dataset meta (numeric dims, categorical vocab sizes/emb dims) used at training time.

## Inference / Submission

Use `sub.py` to run inference and create a submission file. By default `sub.py` reads from `dataset/` and `checkpoints/`.

```
python sub.py
```

Check `submission.csv` (or `dataset/submission.csv`) after running the script.

## Files Overview
- `train.py` — training and evaluation loop (uses BCEWithLogitsLoss and ROC AUC for validation).
- `model.py` — model architecture and config.
- `data_processing.py` — dataset class and helper to load `train.csv` / `test.csv` and build `meta` information.
- `sub.py` — loads saved `meta.pt` and model checkpoint to run predictions on test set.

## Notes
- Adjust `--device` in `train.py` if you want to force CPU/GPU (defaults to CUDA when available).
- Tweak hyperparameters (hidden size, learning rate, batch size) in `train.py` or by passing CLI args.
