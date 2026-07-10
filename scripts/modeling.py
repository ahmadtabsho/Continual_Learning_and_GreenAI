"""
Continual Learning for Medical Anomaly Detection — Methods Comparison
====================================================================

Implements three continual learning strategies on binary medical anomaly
detection datasets (normal vs. anomaly):

  1. LwF     — Learning without Forgetting (distillation only, no data stored)
  2. iCaRL   — Incremental Classifier and Representation Learning
               (exemplar replay + distillation via herding)
  3. DER++   — Dark Experience Replay++ (replay buffer: images + logits + labels)

Each dataset is treated as a separate task.  The model is a ResNet‑18 with
a shared backbone and per‑task binary classification heads.

At the end a summary table reports:
  - Per‑task accuracy after the final training stage
  - Average Accuracy (AA)
  - Backward Transfer (BWT)

Model checkpoints are saved after every task and at the end of training,
allowing models to be reused later without retraining.
"""

import copy
import random
import json
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import models
from torch.utils.data import DataLoader

from data_preprocess import get_preprocessed_data_loaders, MedicalADDataset
from data_preprocess import get_train_transform, get_test_transform


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Experimental Setup
FULL_TRAINING   = True         # True  → full training  |  False → quick dry‑run
EPOCHS_PER_TASK = 10 if FULL_TRAINING else 1
BATCH_SIZE      = 32
LR              = 1e-4
WEIGHT_DECAY    = 1e-5
NUM_WORKERS     = 0


DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# ---------------------------------------------------------------------------
# Checkpoint directory — models are saved here for later reuse
# ---------------------------------------------------------------------------
CHECKPOINT_DIR = Path(__file__).resolve().parent.parent / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# to generate same results
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True

# --- LwF hyper‑parameters 
LWF_LAMBDA      = 1.0            # weight of distillation loss (λ)
LWF_TEMPERATURE = 2.0            # softens logits (T)

# --- iCaRL hyper‑parameters 
MEMORY_PER_CLASS = 20            # exemplars stored per class
ICARL_TEMPERATURE = 2.0

# --- DER++ hyper‑parameters 
BUFFER_CAPACITY = 500            # total replay buffer size
ALPHA_DERPP     = 1.0            # weight for dark‑knowledge MSE
BETA_DERPP      = 0.5            # weight for hard‑label CE on replayed samples

# ============================================================================
# 1.  Multi‑Head ResNet‑18 (shared backbone + per‑task binary heads)
# ============================================================================

class MultiHeadResNet(nn.Module):
    """
    ResNet‑18 backbone (pretrained on ImageNet) with a separate 2‑class
    linear head for each task.

    Each task is binary classification: 0 = normal, 1 = anomaly.
    """

    def __init__(self, backbone_name: str = "resnet18", pretrained: bool = True):
        super().__init__()
        base = getattr(models, backbone_name)(weights="IMAGENET1K_V1" if pretrained else None)
        # Keep everything except the original fc layer
        self.feature_dim = base.fc.in_features  # 512 for ResNet‑18
        base.fc = nn.Identity()                  # strip the classifier
        self.backbone = base
        self.heads = nn.ModuleDict()             # task_id (str) → Linear(512, 2)

    def add_task_head(self, task_id: int):
        """Create a new binary classification head for *task_id*."""
        key = str(task_id)
        if key in self.heads:
            return
        head = nn.Linear(self.feature_dim, 2)
        nn.init.kaiming_normal_(head.weight)
        nn.init.zeros_(head.bias)
        # Place on the same device as the backbone
        dev = next(self.backbone.parameters()).device
        self.heads[key] = head.to(dev)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract 512‑dim feature vectors (before task‑specific head)."""
        return self.backbone(x)

    def forward(self, x: torch.Tensor, task_id: int) -> torch.Tensor:
        """Forward pass through the head of *task_id*."""
        feats = self.get_features(x)
        return self.heads[str(task_id)](feats)

    def forward_all_heads(self, x: torch.Tensor) -> dict:
        """
        Return a dictionary  {task_id (int): logits_tensor}  for every
        head that currently exists.
        """
        feats = self.get_features(x)
        return {int(k): self.heads[k](feats) for k in self.heads}

    def freeze_old_heads(self, current_task_id: int):
        """
        Freeze heads of all tasks *except* current_task_id.
        This ensures old heads are not updated by the new‑task loss.
        """
        for k, h in self.heads.items():
            for p in h.parameters():
                p.requires_grad = (k == str(current_task_id))

    def unfreeze_all(self):
        """Make all parameters trainable (used cautiously)."""
        for p in self.parameters():
            p.requires_grad = True


def build_model() -> MultiHeadResNet:
    """Factory: create a fresh MultiHeadResNet on the configured DEVICE."""
    return MultiHeadResNet(pretrained=True).to(DEVICE)

# ============================================================================
# 2.  Checkpoint Utilities — save / load models for later reuse
# ============================================================================

def save_checkpoint(model: MultiHeadResNet,
                    optimizer: optim.Optimizer | None,
                    method_name: str,
                    task_id: int,
                    epoch: int | None = None,
                    extra: dict | None = None) -> Path:
    """
    Save a full training checkpoint that can be used to resume training or
    reload the model for inference.

    Parameters
    ----------
    model : MultiHeadResNet
        The model to save.
    optimizer : torch.optim.Optimizer or None
        Current optimizer state (pass None if saving for inference only).
    method_name : str
        e.g. "LwF", "iCaRL", "DER++".
    task_id : int
        Which task this checkpoint corresponds to.
    epoch : int or None
        If provided, the epoch number; if None, treated as "final" post‑task.
    extra : dict or None
        Additional metadata to store (e.g. exemplar counts, buffer size).

    Returns
    -------
    Path — the file path where the checkpoint was written.
    """
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "head_keys": list(model.heads.keys()),
        "feature_dim": model.feature_dim,
        "task_id": task_id,
        "method": method_name,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()

    if extra is not None:
        checkpoint["extra"] = extra

    # Build filename:  method_dataset_task_epoch.pth
    suffix = f"_epoch{epoch}" if epoch is not None else ""
    filename = f"{method_name}_T{task_id}{suffix}.pth"
    filepath = CHECKPOINT_DIR / filename

    torch.save(checkpoint, filepath)
    print(f"  [✓] Checkpoint saved → {filepath}")
    return filepath


def load_checkpoint(method_name: str,
                    task_id: int,
                    epoch: int | None = None,
                    device: torch.device | None = None) -> dict:
    """
    Load a saved checkpoint from disk.

    Parameters
    ----------
    method_name : str
    task_id : int
    epoch : int or None
    device : torch.device or None

    Returns
    -------
    dict — the checkpoint contents (model_state_dict, head_keys, etc.)
           or None if the file does not exist.
    """
    if device is None:
        device = DEVICE
    suffix = f"_epoch{epoch}" if epoch is not None else ""
    filename = f"{method_name}_T{task_id}{suffix}.pth"
    filepath = CHECKPOINT_DIR / filename

    if not filepath.exists():
        print(f"  [!] Checkpoint not found: {filepath}")
        return None

    checkpoint = torch.load(filepath, map_location=device, weights_only=False)
    print(f"  [✓] Checkpoint loaded ← {filepath}")
    return checkpoint


def restore_model_from_checkpoint(checkpoint: dict,
                                  device: torch.device | None = None) -> MultiHeadResNet:
    """
    Reconstruct a MultiHeadResNet from a checkpoint dictionary.

    Parameters
    ----------
    checkpoint : dict
        The dictionary returned by load_checkpoint().
    device : torch.device or None

    Returns
    -------
    MultiHeadResNet — the restored model in eval mode.
    """
    if device is None:
        device = DEVICE

    model = MultiHeadResNet(pretrained=False).to(device)

    # Rebuild task heads before loading the state dict so the keys match
    for key in checkpoint.get("head_keys", []):
        model.add_task_head(int(key))

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


# ============================================================================
# 3.  Shared Utilities
# ============================================================================

@torch.no_grad()
def evaluate(model: MultiHeadResNet,
             dataloader: DataLoader,
             task_id: int) -> dict:
    """
    Evaluate the model on a single task.

    Returns
    -------
    dict with keys  'accuracy' (float), 'f1_macro' (float), 'loss' (float).
    """
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    for images, labels in dataloader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        logits = model(images, task_id)
        loss = criterion(logits, labels)

        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    acc = correct / total if total > 0 else 0.0
    avg_loss = total_loss / total if total > 0 else 0.0

    # Manual macro‑F1 (avoids sklearn dependency)
    all_preds_np = np.array(all_preds)
    all_labels_np = np.array(all_labels)
    f1_scores = []
    for cls in [0, 1]:
        tp = ((all_preds_np == cls) & (all_labels_np == cls)).sum()
        fp = ((all_preds_np == cls) & (all_labels_np != cls)).sum()
        fn = ((all_preds_np != cls) & (all_labels_np == cls)).sum()
        denom = 2 * tp + fp + fn
        f1 = (2 * tp) / denom if denom > 0 else 0.0
        f1_scores.append(f1)
    macro_f1 = float(np.mean(f1_scores))

    return {"accuracy": acc, "f1_macro": macro_f1, "loss": avg_loss}


# ---------------------------------------------------------------------------
# Distillation loss (KL‑divergence, used by LwF and iCaRL)
# ---------------------------------------------------------------------------

def distillation_loss(student_logits: torch.Tensor,
                      teacher_logits: torch.Tensor,
                      temperature: float = 2.0) -> torch.Tensor:
    """
    KL‑divergence between softened student and teacher distributions,
    scaled by T² (standard knowledge‑distillation formula).

    Parameters
    ----------
    student_logits : (B, C) tensor
    teacher_logits : (B, C) tensor
    temperature : float

    Returns
    -------
    Scalar loss tensor.
    """
    T = temperature
    student_ls = F.log_softmax(student_logits / T, dim=1)
    teacher_s  = F.softmax(teacher_logits / T, dim=1)
    return (T ** 2) * F.kl_div(student_ls, teacher_s, reduction="batchmean")


# ---------------------------------------------------------------------------
# Teacher snapshot helper
# ---------------------------------------------------------------------------

def make_teacher(model: MultiHeadResNet) -> MultiHeadResNet:
    """Return a frozen deep‑copy of *model* (used as the teacher in LwF / iCaRL)."""
    teacher = copy.deepcopy(model)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    return teacher


# ---------------------------------------------------------------------------
# Task‑loader factory
# ---------------------------------------------------------------------------

def get_task_loaders(task_id: int,
                     task_names: list,
                     task_train_loaders: list,
                     task_test_loaders: list):
    """Return (train_loader, test_loader) for task *task_id*."""
    return task_train_loaders[task_id], task_test_loaders[task_id]


# ---------------------------------------------------------------------------
# Results formatting
# ---------------------------------------------------------------------------

def print_results_table(method_name: str,
                        results: dict,
                        task_names: list) -> dict:
    """
    Print a per‑task accuracy matrix, compute AA and BWT, and return them.

    Parameters
    ----------
    method_name : str
    results : dict   {after_task_idx: {eval_task_idx: {"accuracy": ...}}}
    task_names : list of str

    Returns
    -------
    dict with keys 'AA', 'BWT', 'matrix'.
    """
    n = len(task_names)
    print(f"\n{'=' * 70}")
    print(f"  {method_name}")
    print(f"{'=' * 70}")

    # Header
    header = "After Task →   " + "  ".join(f"{name[:12]:>12s}" for name in task_names)
    print(header)
    print("─" * 70)

    for i in range(n):
        row = f"  Train T{i} ({task_names[i][:8]:>8s}):   "
        for j in range(n):
            if j in results.get(i, {}):
                acc = results[i][j]["accuracy"] * 100
                row += f"{acc:>10.1f}%  "
            else:
                row += "      ---     "
        print(row)

    # Average Accuracy (AA)
    final = results.get(n - 1, {})
    aa = np.mean([final[j]["accuracy"] for j in range(n) if j in final]) * 100

    # Backward Transfer (BWT)
    bwt_vals = []
    for j in range(n - 1):
        if j in results.get(j, {}) and j in results.get(n - 1, {}):
            bwt_vals.append(results[n - 1][j]["accuracy"] - results[j][j]["accuracy"])
    bwt = np.mean(bwt_vals) * 100 if bwt_vals else float("nan")

    print(f"\n  Average Accuracy (AA)   : {aa:.2f}%")
    label = "forgetting" if bwt < 0 else "positive transfer"
    print(f"  Backward Transfer (BWT) : {bwt:+.2f}%  ({label})")

    return {"AA": aa, "BWT": bwt, "matrix": copy.deepcopy(results)}


def build_summary_table(all_results: dict, task_names: list) -> str:
    """
    Build a plain‑text summary table comparing AA and BWT across all methods.

    Parameters
    ----------
    all_results : dict  {method_name: {"AA": ..., "BWT": ..., "matrix": ...}}
    task_names : list of str

    Returns
    -------
    str — formatted table ready for printing.
    """
    n = len(task_names)
    lines = []
    sep = "=" * 90
    lines.append(sep)
    lines.append("  FINAL COMPARISON — CONTINUAL LEARNING METHODS FOR MEDICAL ANOMALY DETECTION")
    lines.append(sep)

    # Header
    header = f"  {'Method':<15s}"
    for j in range(n):
        header += f"  {'T'+str(j):>8s}"
    header += f"  {'AA (%)':>8s}  {'BWT (%)':>9s}"
    lines.append(header)
    lines.append("─" * 90)

    for method, res in all_results.items():
        final = res["matrix"].get(n - 1, {})
        row = f"  {method:<15s}"
        for j in range(n):
            if j in final:
                row += f"  {final[j]['accuracy']*100:>7.2f}"
            else:
                row += f"  {'---':>7s}"
        row += f"  {res['AA']:>7.2f}  {res['BWT']:>+8.2f}"
        lines.append(row)

    lines.append("─" * 90)
    lines.append(f"  AA  = Average Accuracy across all tasks after final training stage")
    lines.append(f"  BWT = Backward Transfer (negative → forgetting, positive → improvement)")
    lines.append(sep)
    return "\n".join(lines)


# ============================================================================
# 4.  Method Implementations
# ============================================================================

# ---------------------------------------------------------------------------
# 4a.  LwF — Learning without Forgetting
# ---------------------------------------------------------------------------

def run_lwf(task_names: list,
            task_train_loaders: list,
            task_test_loaders: list,
            epochs: int = EPOCHS_PER_TASK,
            lam: float = LWF_LAMBDA,
            temperature: float = LWF_TEMPERATURE) -> dict:
    """
    Train sequentially on each task using LwF.

    Before training on task T:
      1. Snapshot the current model as the frozen *teacher*.
      2. Add a new binary head for task T.
      3. On every batch of task T, add a distillation loss that penalises
         the student for deviating from the teacher on old‑task heads.

    No old data is stored — the teacher is purely a model snapshot.

    Checkpoints are saved after every task so the model can be reused later.

    Returns
    -------
    results dict (as consumed by print_results_table).
    """
    model = build_model()
    teacher = None                     # no teacher for the very first task
    results = {}

    for task_id in range(len(task_names)):
        # ── Snapshot teacher BEFORE adding the new head ─────────────────
        if task_id > 0:
            teacher = make_teacher(model)

        model.add_task_head(task_id)
        train_loader, _ = get_task_loaders(
            task_id, task_names, task_train_loaders, task_test_loaders)
        optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        criterion = nn.CrossEntropyLoss()

        t_start = time.time()
        for epoch in range(1, epochs + 1):
            model.train()
            epoch_loss = 0.0

            for images, labels in train_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()

                # Current‑task classification loss
                logits = model(images, task_id)
                loss = criterion(logits, labels)

                # Distillation from teacher on old heads
                if teacher is not None:
                    with torch.no_grad():
                        t_outs = teacher.forward_all_heads(images)
                    s_outs = model.forward_all_heads(images)
                    for old_tid in range(task_id):
                        if old_tid in t_outs and old_tid in s_outs:
                            loss = loss + lam * distillation_loss(
                                s_outs[old_tid], t_outs[old_tid], temperature)

                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * images.size(0)

            avg_loss = epoch_loss / len(train_loader.dataset)
            print(f"  [LwF] Task {task_id} ({task_names[task_id]}) | "
                  f"Epoch {epoch}/{epochs} | loss={avg_loss:.4f}")

        # ── Evaluate on all seen tasks ──────────────────────────────────
        results[task_id] = {}
        for j in range(task_id + 1):
            _, test_loader = get_task_loaders(
                j, task_names, task_train_loaders, task_test_loaders)
            metrics = evaluate(model, test_loader, j)
            results[task_id][j] = metrics

        elapsed = time.time() - t_start

        # ── Save checkpoint after this task ─────────────────────────────
        extra = {
            "task_names": task_names[:task_id + 1],
            "accuracy": results[task_id][task_id]["accuracy"],
            "f1_macro": results[task_id][task_id]["f1_macro"],
        }
        save_checkpoint(model, optimizer, "LwF", task_id, extra=extra)

        print(f"  → elapsed: {elapsed:.0f}s | "
              f"T{task_id} acc={results[task_id][task_id]['accuracy']*100:.1f}%")

    # ── Save final model ────────────────────────────────────────────────
    save_checkpoint(model, None, "LwF", len(task_names) - 1,
                    extra={"final": True, "task_names": task_names})

    return print_results_table("LwF (Learning without Forgetting)", results, task_names)


# ---------------------------------------------------------------------------
# 4b.  iCaRL — Incremental Classifier and Representation Learning
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_exemplars_herding(model: MultiHeadResNet,
                            train_loader: DataLoader,
                            task_id: int,
                            k: int) -> dict:
    """
    Select *k* exemplar images per class using the iCaRL herding strategy.

    For each class:
      1. Extract feature vectors for all samples of that class.
      2. Compute the class mean in feature space.
      3. Greedily pick the sample whose addition keeps the running mean
         closest to the true class mean.

    Parameters
    ----------
    model : MultiHeadResNet  (in eval mode during feature extraction)
    train_loader : DataLoader  — iterates over task *task_id* training data
    task_id : int
    k : int  — number of exemplars per class

    Returns
    -------
    dict  {class_label: [img_tensor, ...]}
    """
    model.eval()

    class_imgs  = defaultdict(list)
    class_feats = defaultdict(list)

    for images, labels in train_loader:
        feats = model.get_features(images.to(DEVICE)).cpu()
        for i, lbl in enumerate(labels):
            c = lbl.item()
            class_imgs[c].append(images[i])
            class_feats[c].append(feats[i])

    exemplars = {}
    num_classes = 2   # binary: normal (0) and anomaly (1)

    for c in range(num_classes):
        if not class_imgs[c]:
            continue
        feats_c = torch.stack(class_feats[c])          # (N_c, D)
        mu = feats_c.mean(dim=0)                       # true class mean
        k_sel = min(k, len(class_imgs[c]))
        selected, running_sum = [], torch.zeros_like(mu)
        remaining = list(range(len(class_imgs[c])))

        for step in range(k_sel):
            candidates_feat = feats_c[remaining]       # (R, D)
            means_cand = (running_sum + candidates_feat) / (step + 1)
            # Pick the candidate that keeps the running mean closest to mu
            best_local = (means_cand - mu).norm(dim=1).argmin().item()
            best = remaining[best_local]
            selected.append(class_imgs[c][best])
            running_sum += feats_c[best]
            remaining.pop(best_local)

        exemplars[c] = selected

    model.train()
    return exemplars


def run_icarl(task_names: list,
              task_train_loaders: list,
              task_test_loaders: list,
              epochs: int = EPOCHS_PER_TASK,
              mem_per_cls: int = MEMORY_PER_CLASS,
              temperature: float = ICARL_TEMPERATURE) -> dict:
    """
    Train sequentially using iCaRL.

    After each task:
      1. Select exemplar images via herding (or random for anomaly if needed).
      2. During subsequent tasks, replay exemplars with a distillation loss
         computed between the current (student) and frozen (teacher) model.

    Checkpoints are saved after every task so the model can be reused later.

    Returns
    -------
    results dict.
    """
    model = build_model()
    teacher = None
    exemplar_images = []          # flat list of image tensors (CPU)
    results = {}

    for task_id in range(len(task_names)):
        if task_id > 0:
            teacher = make_teacher(model)

        model.add_task_head(task_id)
        train_loader, _ = get_task_loaders(
            task_id, task_names, task_train_loaders, task_test_loaders)
        optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        criterion = nn.CrossEntropyLoss()

        # Build a simple DataLoader over exemplar images (if any exist)
        ex_iter = None
        if exemplar_images:
            ex_tensor = torch.stack(exemplar_images)
            ex_loader = DataLoader(ex_tensor, batch_size=BATCH_SIZE, shuffle=True)
            ex_iter = iter(ex_loader)

        t_start = time.time()
        for epoch in range(1, epochs + 1):
            model.train()
            epoch_loss = 0.0

            for images, labels in train_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()

                # Current‑task loss
                logits = model(images, task_id)
                loss = criterion(logits, labels)

                # Replay exemplars with distillation
                if teacher is not None and ex_iter is not None:
                    try:
                        ex_batch = next(ex_iter).to(DEVICE)
                    except StopIteration:
                        ex_iter = iter(ex_loader)
                        ex_batch = next(ex_iter).to(DEVICE)

                    with torch.no_grad():
                        t_outs = teacher.forward_all_heads(ex_batch)
                    s_outs = model.forward_all_heads(ex_batch)
                    for old_tid in range(task_id):
                        if old_tid in t_outs and old_tid in s_outs:
                            loss = loss + distillation_loss(
                                s_outs[old_tid], t_outs[old_tid], temperature)

                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * images.size(0)

            avg_loss = epoch_loss / len(train_loader.dataset)
            print(f"  [iCaRL] Task {task_id} ({task_names[task_id]}) | "
                  f"Epoch {epoch}/{epochs} | loss={avg_loss:.4f}")

        # ── Update exemplar bank via herding ────────────────────────────
        new_exemplars = build_exemplars_herding(model, train_loader, task_id, mem_per_cls)
        for cls_imgs in new_exemplars.values():
            exemplar_images.extend(cls_imgs)

        # ── Evaluate ───────────────────────────────────────────────────
        results[task_id] = {}
        for j in range(task_id + 1):
            _, test_loader = get_task_loaders(
                j, task_names, task_train_loaders, task_test_loaders)
            metrics = evaluate(model, test_loader, j)
            results[task_id][j] = metrics

        elapsed = time.time() - t_start

        # ── Save checkpoint after this task ─────────────────────────────
        extra = {
            "task_names": task_names[:task_id + 1],
            "accuracy": results[task_id][task_id]["accuracy"],
            "f1_macro": results[task_id][task_id]["f1_macro"],
            "exemplar_count": len(exemplar_images),
        }
        save_checkpoint(model, optimizer, "iCaRL", task_id, extra=extra)

        print(f"  → elapsed: {elapsed:.0f}s | exemplar bank: {len(exemplar_images)} | "
              f"T{task_id} acc={results[task_id][task_id]['accuracy']*100:.1f}%")

    # ── Save final model ────────────────────────────────────────────────
    save_checkpoint(model, None, "iCaRL", len(task_names) - 1,
                    extra={"final": True, "task_names": task_names})

    return print_results_table("iCaRL (Incremental Classifier & Representation Learning)",
                               results, task_names)


# ---------------------------------------------------------------------------
# 4c.  DER++ — Dark Experience Replay++
# ---------------------------------------------------------------------------

class ReplayBuffer:
    """
    Fixed‑capacity replay buffer using reservoir sampling.

    Stores  (image, label, logits_at_storage_time)  triples, organised
    per‑task to avoid shape mismatches when labels / logits dimensions differ.

    Parameters
    ----------
    capacity : int — maximum number of samples stored per task.
    """

    def __init__(self, capacity: int = BUFFER_CAPACITY):
        self.capacity = capacity
        # Per‑task storage: task_id → {"imgs": [], "labels": [], "logits": []}
        self._tasks = {}
        self._n_seen = 0

    def _ensure_task(self, tid: int) -> dict:
        if tid not in self._tasks:
            self._tasks[tid] = {"imgs": [], "labels": [], "logits": []}
        return self._tasks[tid]

    def add_batch(self,
                  images: torch.Tensor,
                  labels: torch.Tensor,
                  logits: torch.Tensor,
                  task_id: int):
        """
        Add a batch to the buffer with reservoir sampling.

        Each sample has probability  capacity / n_seen  of being kept,
        guaranteeing a uniform random subset.
        """
        store = self._ensure_task(task_id)
        imgs_cpu   = images.cpu()
        labels_cpu = labels.cpu()
        logits_cpu = logits.detach().cpu()

        for i in range(len(imgs_cpu)):
            self._n_seen += 1
            if len(store["imgs"]) < self.capacity:
                store["imgs"].append(imgs_cpu[i])
                store["labels"].append(labels_cpu[i])
                store["logits"].append(logits_cpu[i])
            else:
                j = random.randint(0, self._n_seen - 1)
                if j < self.capacity:
                    store["imgs"][j]   = imgs_cpu[i]
                    store["labels"][j] = labels_cpu[i]
                    store["logits"][j] = logits_cpu[i]

    def sample_by_task(self,
                       n_per_task: int = 16) -> dict:
        """
        Sample up to *n_per_task* items from each stored task.

        Returns
        -------
        dict  {task_id: (images_tensor, labels_tensor, logits_tensor)}
        """
        result = {}
        for tid, store in self._tasks.items():
            if not store["imgs"]:
                continue
            k = min(n_per_task, len(store["imgs"]))
            idx = random.sample(range(len(store["imgs"])), k)
            result[tid] = (
                torch.stack([store["imgs"][i]   for i in idx]).to(DEVICE),
                torch.stack([store["labels"][i] for i in idx]).to(DEVICE),
                torch.stack([store["logits"][i] for i in idx]).to(DEVICE),
            )
        return result

    def __len__(self) -> int:
        return sum(len(s["imgs"]) for s in self._tasks.values())


def run_derpp(task_names: list,
              task_train_loaders: list,
              task_test_loaders: list,
              epochs: int = EPOCHS_PER_TASK,
              alpha: float = ALPHA_DERPP,
              beta: float = BETA_DERPP) -> dict:
    """
    Train sequentially using DER++.

    For each batch of the current task:
      1. Compute standard cross‑entropy loss on new data.
      2. Store the batch (images + labels + current logits) in the replay buffer.
      3. Sample from the buffer and add:
            α · MSE(current_logits, stored_logits)   ← dark knowledge
          + β · CE(current_logits, stored_labels)     ← hard label replay

    Checkpoints are saved after every task so the model can be reused later.

    Returns
    -------
    results dict.
    """
    model = build_model()
    buffer = ReplayBuffer(BUFFER_CAPACITY)
    results = {}
    criterion = nn.CrossEntropyLoss()

    for task_id in range(len(task_names)):
        model.add_task_head(task_id)
        train_loader, _ = get_task_loaders(
            task_id, task_names, task_train_loaders, task_test_loaders)
        optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

        t_start = time.time()
        for epoch in range(1, epochs + 1):
            model.train()
            epoch_loss = 0.0

            for images, labels in train_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()

                # ── Current‑task cross‑entropy ─────────────────────────
                logits = model(images, task_id)
                loss = criterion(logits, labels)

                # ── Store in replay buffer (with current logits) ────────
                buffer.add_batch(images, labels, logits, task_id)

                # ── Replay from buffer ──────────────────────────────────
                for btid, (b_imgs, b_labels, b_stored) in buffer.sample_by_task(16).items():
                    cur_logits = model(b_imgs, btid)
                    # Dark knowledge: keep soft decisions consistent
                    loss = loss + alpha * F.mse_loss(cur_logits, b_stored)
                    # Hard labels: reinforce correct classification
                    loss = loss + beta  * criterion(cur_logits, b_labels)

                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * images.size(0)

            avg_loss = epoch_loss / len(train_loader.dataset)
            print(f"  [DER++] Task {task_id} ({task_names[task_id]}) | "
                  f"Epoch {epoch}/{epochs} | loss={avg_loss:.4f} | buffer={len(buffer)}")

        # ── Evaluate ───────────────────────────────────────────────────
        results[task_id] = {}
        for j in range(task_id + 1):
            _, test_loader = get_task_loaders(
                j, task_names, task_train_loaders, task_test_loaders)
            metrics = evaluate(model, test_loader, j)
            results[task_id][j] = metrics

        elapsed = time.time() - t_start

        # ── Save checkpoint after this task ─────────────────────────────
        extra = {
            "task_names": task_names[:task_id + 1],
            "accuracy": results[task_id][task_id]["accuracy"],
            "f1_macro": results[task_id][task_id]["f1_macro"],
            "buffer_size": len(buffer),
        }
        save_checkpoint(model, optimizer, "DER++", task_id, extra=extra)

        print(f"  → elapsed: {elapsed:.0f}s | "
              f"T{task_id} acc={results[task_id][task_id]['accuracy']*100:.1f}%")

    # ── Save final model ────────────────────────────────────────────────
    save_checkpoint(model, None, "DER++", len(task_names) - 1,
                    extra={"final": True, "task_names": task_names})

    return print_results_table("DER++ (Dark Experience Replay++)", results, task_names)


# ============================================================================
# 5.  Main Orchestration
# ============================================================================

def main():
    """Discover datasets, run all three methods, and print the comparison table."""
    # ------------------------------------------------------------------
    # Discover available datasets
    # ------------------------------------------------------------------
    all_dataset_dirs = sorted(
        d.name for d in DATA_DIR.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    )
    print(f"Found {len(all_dataset_dirs)} potential dataset(s): {all_dataset_dirs}")

    # ------------------------------------------------------------------
    # Load data — skip datasets that fail (e.g. ChestXray has no data)
    # ------------------------------------------------------------------
    task_names = []
    task_train_loaders = []
    task_test_loaders = []

    for ds_name in all_dataset_dirs:
        try:
            print(f"\nLoading: {ds_name} ...")
            train_loader, test_loader = get_preprocessed_data_loaders(
                ds_name,
                batch_size=BATCH_SIZE,
                num_workers=NUM_WORKERS,
                seed=SEED,
                data_dir=DATA_DIR,
            )
            task_names.append(ds_name)
            task_train_loaders.append(train_loader)
            task_test_loaders.append(test_loader)
        except Exception as e:
            print(f"  SKIPPING '{ds_name}': {e}")

    if len(task_names) == 0:
        raise RuntimeError("No valid datasets found. Check your data/ directory structure.")

    n_tasks = len(task_names)

    print("\n" + "=" * 70)
    print(f"  CONTINUAL LEARNING — {n_tasks} DATASETS (BINARY ANOMALY DETECTION)")
    print(f"  Tasks       : {task_names}")
    print(f"  Device      : {DEVICE}")
    print(f"  Mode        : {'FULL TRAINING' if FULL_TRAINING else 'DRY‑RUN (1 epoch)'}")
    print(f"  Epochs      : {EPOCHS_PER_TASK}  |  Batch size : {BATCH_SIZE}  |  LR : {LR}")
    print(f"  Checkpoints : {CHECKPOINT_DIR}")
    print("=" * 70)

    # ------------------------------------------------------------------
    # Run all three methods
    # ------------------------------------------------------------------
    all_results = {}

    print("\n" + "▸" * 35 + "  LwF  " + "◂" * 35)
    all_results["LwF"] = run_lwf(task_names, task_train_loaders, task_test_loaders)

    print("\n" + "▸" * 35 + "  iCaRL  " + "◂" * 35)
    all_results["iCaRL"] = run_icarl(task_names, task_train_loaders, task_test_loaders)

    print("\n" + "▸" * 35 + "  DER++  " + "◂" * 35)
    all_results["DER++"] = run_derpp(task_names, task_train_loaders, task_test_loaders)

    # ------------------------------------------------------------------
    # Print final comparison table
    # ------------------------------------------------------------------
    summary = build_summary_table(all_results, task_names)
    print("\n" + summary)

    # ------------------------------------------------------------------
    # Save results to JSON for later inspection
    # ------------------------------------------------------------------
    # Convert numpy values to native Python floats for JSON serialisation
    json_safe = {}
    for method, res in all_results.items():
        json_safe[method] = {
            "AA": float(res["AA"]),
            "BWT": float(res["BWT"]),
            "matrix": {}
        }
        for after_task, evals in res["matrix"].items():
            json_safe[method]["matrix"][str(after_task)] = {}
            for eval_task, metrics in evals.items():
                json_safe[method]["matrix"][str(after_task)][str(eval_task)] = {
                    "accuracy": float(metrics["accuracy"]),
                    "f1_macro": float(metrics["f1_macro"]),
                    "loss": float(metrics["loss"]),
                }

    out_path = Path(__file__).resolve().parent.parent / "results_comparison.json"
    with open(out_path, "w") as f:
        json.dump(json_safe, f, indent=2)
    print(f"\nResults saved to: {out_path}")

    # ------------------------------------------------------------------
    # Print checkpoint summary
    # ------------------------------------------------------------------
    checkpoint_files = sorted(CHECKPOINT_DIR.glob("*.pth"))
    if checkpoint_files:
        print(f"\nAll saved checkpoints ({len(checkpoint_files)} total):")
        for cp in checkpoint_files:
            print(f"  • {cp.name}")
        print(f"\nTo reload a model for inference, use:")
        print(f"    ckpt = load_checkpoint('<method>', <task_id>)")
        print(f"    model = restore_model_from_checkpoint(ckpt)")

    return all_results



if __name__ == "__main__":
    main()