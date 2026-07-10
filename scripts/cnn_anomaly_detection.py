#!/usr/bin/env python3
"""
CNN-based Binary Anomaly Detection for Medical Images
=====================================================

Trains a ResNet-18 binary classifier on each medical anomaly detection dataset
independently.  Produces two outputs per dataset:

  1. ``outputs/{dataset_name}_logits.csv``
     Contains image paths, true labels, and logit probabilities
     (P_normal, P_anomaly) for every image in the validation split.

  2. ``outputs/summary_performance.csv``
     Per-dataset summary: accuracy, F1-macro, precision, recall, AUC-ROC,
     and number of train/test samples.

The script leverages the existing ``data_preprocess.py`` infrastructure
(MedicalADDataset, get_preprocessed_data_loaders, ImageNet transforms).

Usage
-----
    python scripts/cnn_anomaly_detection.py

Dependencies
------------
    numpy, pandas, Pillow, torch, torchvision, scikit-learn
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from torchvision import models

# Reuse the existing preprocessing pipeline
from data_preprocess import get_preprocessed_data_loaders

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 32
EPOCHS = 15
LR = 1e-4
WEIGHT_DECAY = 1e-5
SEED = 42

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

# Ensure deterministic behaviour
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# 1. Binary CNN Classifier (ResNet-18 backbone)
# ---------------------------------------------------------------------------

class BinaryAnomalyCNN(nn.Module):
    """ResNet-18 with a 2-class head for normal (0) vs anomaly (1)."""

    def __init__(self, backbone_name: str = "resnet18"):
        super().__init__()
        base = getattr(models, backbone_name)(weights="IMAGENET1K_V1")
        self.feature_dim = base.fc.in_features  # 512
        base.fc = nn.Identity()
        self.backbone = base
        self.classifier = nn.Linear(self.feature_dim, 2)
        nn.init.kaiming_normal_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        return self.classifier(feats)


# ---------------------------------------------------------------------------
# 2. Training & Evaluation Utilities
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
) -> float:
    """Return average training loss."""
    model.train()
    total_loss, n = 0.0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        n += images.size(0)
    return total_loss / n


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
) -> dict:
    """
    Return dict with keys:
        loss,  accuracy,  f1_macro,  precision,  recall,  auc_roc,
        all_logits (N×2),  all_labels (N,),  all_paths (list of str).
    """
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss, n = 0.0, 0
    all_logits, all_probs, all_labels, all_paths = [], [], [], []

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        logits = model(images)
        loss = criterion(logits, labels)

        total_loss += loss.item() * images.size(0)
        n += images.size(0)

        probs = torch.softmax(logits, dim=1)
        all_logits.append(logits.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    all_probs_np = np.concatenate(all_probs, axis=0)    # (N, 2)
    all_labels_np = np.concatenate(all_labels, axis=0)   # (N,)
    preds_np = all_probs_np.argmax(axis=1)

    acc = accuracy_score(all_labels_np, preds_np)
    f1 = f1_score(all_labels_np, preds_np, average="macro", zero_division=0)
    prec = precision_score(all_labels_np, preds_np, average="macro", zero_division=0)
    rec = recall_score(all_labels_np, preds_np, average="macro", zero_division=0)

    # AUC-ROC: use probability of class 1 (anomaly)
    if len(np.unique(all_labels_np)) > 1:
        auc = roc_auc_score(all_labels_np, all_probs_np[:, 1])
    else:
        auc = float("nan")

    return {
        "loss": total_loss / n,
        "accuracy": acc,
        "f1_macro": f1,
        "precision": prec,
        "recall": rec,
        "auc_roc": auc,
        "all_probs": all_probs_np,
        "all_labels": all_labels_np,
    }


# ---------------------------------------------------------------------------
# 3. Train on a Single Dataset
# ---------------------------------------------------------------------------

def train_on_dataset(dataset_name: str) -> dict:
    """Train CNN on *dataset_name*, return evaluation metrics + probabilities."""
    print(f"\n{'=' * 70}")
    print(f"  TRAINING: {dataset_name}")
    print(f"{'=' * 70}")

    # ---- Data loaders (from existing pipeline) -----------------------------
    train_loader, test_loader = get_preprocessed_data_loaders(
        dataset_name,
        batch_size=BATCH_SIZE,
        num_workers=0,
        seed=SEED,
        data_dir=DATA_DIR,
    )

    # ---- Sanity check ------------------------------------------------------
    if hasattr(train_loader.dataset, "get_labels"):
        train_labels = train_loader.dataset.get_labels()
    else:
        train_labels = []
        for _, lbls in train_loader:
            train_labels.extend(lbls.tolist())
    unique = np.unique(train_labels)
    if len(unique) < 2:
        print(f"  ⚠  Only one class in training set: {unique}.  Skipping.")
        return {"status": "skipped", "reason": f"single-class train: {unique}"}

    # ---- Model, optimizer, criterion ---------------------------------------
    model = BinaryAnomalyCNN().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()

    n_train = len(train_loader.dataset)
    n_test = len(test_loader.dataset)
    print(f"  Train samples: {n_train}  |  Test samples: {n_test}")
    print(f"  Device: {DEVICE}  |  Epochs: {EPOCHS}  |  Batch: {BATCH_SIZE}")

    # ---- Training loop -----------------------------------------------------
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion)
        test_metrics = evaluate_model(model, test_loader)

        print(
            f"  Epoch {epoch:>2d}/{EPOCHS}  |  "
            f"train_loss={train_loss:.4f}  |  "
            f"test_acc={test_metrics['accuracy']:.4f}  |  "
            f"test_f1={test_metrics['f1_macro']:.4f}  |  "
            f"test_auc={test_metrics['auc_roc']:.4f}"
        )

    # ---- Final evaluation --------------------------------------------------
    final_metrics = evaluate_model(model, test_loader)
    print(
        f"  FINAL  →  acc={final_metrics['accuracy']:.4f}  "
        f"f1={final_metrics['f1_macro']:.4f}  "
        f"auc={final_metrics['auc_roc']:.4f}"
    )

    # ---- Collect image paths for the test split ---------------------------
    # MedicalADDataset stores (Path, label) in self.samples
    test_dataset = test_loader.dataset
    if hasattr(test_dataset, "samples"):
        image_paths = [str(s[0]) for s in test_dataset.samples]
    else:
        image_paths = [f"sample_{i:06d}" for i in range(len(final_metrics["all_labels"]))]

    return {
        "status": "ok",
        "dataset": dataset_name,
        "n_train": n_train,
        "n_test": n_test,
        "accuracy": final_metrics["accuracy"],
        "f1_macro": final_metrics["f1_macro"],
        "precision": final_metrics["precision"],
        "recall": final_metrics["recall"],
        "auc_roc": final_metrics["auc_roc"],
        "all_probs": final_metrics["all_probs"],
        "all_labels": final_metrics["all_labels"],
        "image_paths": image_paths,
    }


# ---------------------------------------------------------------------------
# 4. Main Orchestration
# ---------------------------------------------------------------------------

def main():
    """Discover datasets, train on each, save CSVs, print summary."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- Discover datasets -------------------------------------------------
    all_dirs = sorted(
        d.name for d in DATA_DIR.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    )
    print(f"Datasets found ({len(all_dirs)}): {all_dirs}")

    summary_rows = []

    for ds_name in all_dirs:
        try:
            result = train_on_dataset(ds_name)
        except Exception as exc:
            print(f"  ✗  FAILED on '{ds_name}': {exc}")
            summary_rows.append({
                "dataset": ds_name,
                "status": "failed",
                "error": str(exc),
                "n_train": 0,
                "n_test": 0,
                "accuracy": float("nan"),
                "f1_macro": float("nan"),
                "precision": float("nan"),
                "recall": float("nan"),
                "auc_roc": float("nan"),
            })
            continue

        if result.get("status") == "skipped":
            print(f"  ⊘  SKIPPED '{ds_name}': {result.get('reason', '')}")
            summary_rows.append({
                "dataset": ds_name,
                "status": "skipped",
                "error": result.get("reason", ""),
                "n_train": 0,
                "n_test": 0,
                "accuracy": float("nan"),
                "f1_macro": float("nan"),
                "precision": float("nan"),
                "recall": float("nan"),
                "auc_roc": float("nan"),
            })
            continue

        # ---- Save per-dataset logits CSV -----------------------------------
        logits_csv_path = OUTPUT_DIR / f"{ds_name}_logits.csv"
        probs = result["all_probs"]          # (N, 2) — [P_normal, P_anomaly]
        labels = result["all_labels"]
        paths = result["image_paths"]

        df = pd.DataFrame({
            "image_path": paths,
            "true_label": labels,
            "P_normal": probs[:, 0],
            "P_anomaly": probs[:, 1],
        })
        df.to_csv(logits_csv_path, index=False)
        print(f"  ✔  Logits saved → {logits_csv_path}")

        # ---- Accumulate summary ---------------------------------------------
        summary_rows.append({
            "dataset": ds_name,
            "status": "ok",
            "error": "",
            "n_train": result["n_train"],
            "n_test": result["n_test"],
            "accuracy": round(result["accuracy"], 6),
            "f1_macro": round(result["f1_macro"], 6),
            "precision": round(result["precision"], 6),
            "recall": round(result["recall"], 6),
            "auc_roc": round(result["auc_roc"], 6),
        })

    # ---- Save summary CSV & JSON -------------------------------------------
    summary_df = pd.DataFrame(summary_rows)
    summary_csv_path = OUTPUT_DIR / "summary_performance.csv"
    summary_df.to_csv(summary_csv_path, index=False)
    print(f"\n✔  Summary saved → {summary_csv_path}")

    # Also save as JSON for convenience
    summary_json_path = OUTPUT_DIR / "summary_performance.json"
    with open(summary_json_path, "w") as f:
        json.dump(summary_rows, f, indent=2)
    print(f"✔  Summary JSON → {summary_json_path}")

    # ---- Print formatted summary table -------------------------------------
    print("\n" + "=" * 100)
    print("  FINAL PERFORMANCE SUMMARY — CNN ANOMALY DETECTION")
    print("=" * 100)
    header = (
        f"  {'Dataset':<22s} {'Status':<7s} {'Train':>6s} {'Test':>6s} "
        f"{'Acc':>8s} {'F1':>8s} {'Prec':>8s} {'Rec':>8s} {'AUC':>8s}"
    )
    print(header)
    print("  " + "─" * 96)
    for r in summary_rows:
        status = r["status"]
        if status == "ok":
            line = (
                f"  {r['dataset']:<22s} {status:<7s} "
                f"{r['n_train']:>6d} {r['n_test']:>6d} "
                f"{r['accuracy']:>7.4f} {r['f1_macro']:>7.4f} "
                f"{r['precision']:>7.4f} {r['recall']:>7.4f} "
                f"{r['auc_roc']:>7.4f}"
            )
        else:
            line = (
                f"  {r['dataset']:<22s} {status:<7s} "
                f"{'—':>6s} {'—':>6s} "
                f"{'—':>8s} {'—':>8s} {'—':>8s} {'—':>8s} {'—':>8s}"
            )
        print(line)
    print("=" * 100)

    return summary_rows


if __name__ == "__main__":
    main()