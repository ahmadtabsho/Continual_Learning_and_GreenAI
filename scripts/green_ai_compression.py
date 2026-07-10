#!/usr/bin/env python3
"""
Green AI — Post-training Compression for Continual-Learning Models
===================================================================

Loads the **final checkpoints** produced by ``modeling.py`` (LwF, iCaRL,
DER++ with MultiHeadResNet) and applies the following compression techniques:

  1. FP16  — half-precision (2× smaller, GPU only)
  2. INT8  — dynamic quantisation (CPU-only, quantizes nn.Linear heads)
  3. Prune-30% / 50% / 70% — global L1 unstructured magnitude pruning

For each method × variant the script evaluates **every task** (dataset) and
computes AA (Average Accuracy) and dAA (Δ from the FP32 baseline of that
method).  The output table matches the format:

    Method  Variant  Size (MB)  Latency (ms)  <task_0>  <task_1>  ...  AA  dAA

To reload a model for inference, use::

    ckpt = load_checkpoint('<method>', <task_id>)
    model = restore_model_from_checkpoint(ckpt)

Artifacts saved to ``outputs/``:
  • ``{Method}_{Variant}_T{task_id}_logits.csv``  ← P_normal, P_anomaly
  • ``green_compression_summary.csv``
  • ``green_compression_results.json``

References
----------
GreenAI_Compression_Experiment.ipynb  — notebook that inspired this format
modeling.py                           — MultiHeadResNet & checkpoint utils
"""

import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from torch.utils.data import DataLoader

# ---------------------------------------------------------------------------
# Allow importing `modeling` from the same directory
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from modeling import (                        # noqa: E402
    MultiHeadResNet,
    load_checkpoint,
    restore_model_from_checkpoint,
    evaluate,
    DEVICE,
    BATCH_SIZE,
    NUM_WORKERS,
    SEED,
)
from data_preprocess import (                 # noqa: E402
    get_preprocessed_data_loaders,
    MedicalADDataset,
)

# ─────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────
PRUNE_AMOUNTS = [0.30, 0.50, 0.70]   # 30 %, 50 %, 70 % sparsity

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
CKPT_DIR = BASE_DIR / "checkpoints"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

# ── Which continual-learning methods to compress ──────────────────────
METHODS = ["LwF", "iCaRL", "DER++"]

torch.manual_seed(SEED)
np.random.seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

print(f"Device: {DEVICE}  |  torch {torch.__version__}")
print(f"Checkpoints: {CKPT_DIR}  |  Outputs: {OUTPUT_DIR}")


# ─────────────────────────────────────────────────────────────────
# 1.  Discover the final task_id for a given method
# ─────────────────────────────────────────────────────────────────
def find_final_task_id(method: str) -> Optional[int]:
    """
    Return the highest task_id for which a checkpoint exists for *method*.

    Checkpoints are named ``{method}_T{task_id}.pth``, e.g. ``LwF_T5.pth``.
    Returns None if no checkpoint is found.
    """
    candidates = sorted(CKPT_DIR.glob(f"{method}_T*.pth"))
    if not candidates:
        return None

    # Parse the highest task_id from filenames
    best_id = -1
    for cp in candidates:
        # filename pattern:  Method_T{digits}.pth  (optionally _epochN)
        stem = cp.stem                     # e.g. "LwF_T5" or "LwF_T3_epoch5"
        parts = stem.split("_T")
        if len(parts) < 2:
            continue
        # parts[-1] is "5" or "3_epoch5" — take everything before underscore
        tid_str = parts[-1].split("_")[0]
        try:
            tid = int(tid_str)
            if tid > best_id:
                best_id = tid
        except ValueError:
            continue

    return best_id if best_id >= 0 else None


# ─────────────────────────────────────────────────────────────────
# 2.  Measurement helpers (size, latency)
# ─────────────────────────────────────────────────────────────────
def disk_size_mb(model: nn.Module) -> float:
    """On-disk size of the model's state_dict (MB)."""
    p = OUTPUT_DIR / "_tmp_size.pt"
    torch.save(model.state_dict(), p)
    mb = os.path.getsize(p) / 1e6
    os.remove(p)
    return round(mb, 2)


@torch.no_grad()
def latency_ms(model: nn.Module,
               dev: torch.device,
               dtype: torch.dtype = torch.float32,
               n: int = 50,
               bs: int = 16) -> float:
    """
    Average forward-pass time (ms) on a dummy batch of shape (bs, 3, 224, 224).

    Uses task_id=0 for the forward pass (all heads share the same backbone,
    so latency is near-identical regardless of which head is called).
    """
    model.eval()
    model.to(dev).to(dtype)
    x = torch.randn(bs, 3, 224, 224, device=dev, dtype=dtype)
    for _ in range(5):                     # warm‑up
        model(x, 0)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        model(x, 0)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return round((time.time() - t0) / n * 1000, 4)


# ─────────────────────────────────────────────────────────────────
# 3.  Pruning
# ─────────────────────────────────────────────────────────────────
def prune_copy(model: nn.Module, amount: float) -> nn.Module:
    """
    Return a pruned *copy* with *amount* global L1 unstructured sparsity.
    Masks are made permanent via ``prune.remove``.
    """
    m = copy.deepcopy(model)
    targets = [
        (mod, "weight") for mod in m.modules()
        if isinstance(mod, (nn.Conv2d, nn.Linear))
    ]
    prune.global_unstructured(
        targets, pruning_method=prune.L1Unstructured, amount=amount,
    )
    for mod, name in targets:
        prune.remove(mod, name)
    return m


# ─────────────────────────────────────────────────────────────────
# 4.  Evaluate a variant across all tasks → return per-task accuracy + AA
# ─────────────────────────────────────────────────────────────────
def evaluate_across_tasks(
    model: nn.Module,
    task_test_loaders: List[DataLoader],
    dev: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Dict:
    """
    Evaluate *model* on every task's test loader.

    Returns
    -------
    dict with keys:
      per_task  : list[float]  — accuracy per task
      AA        : float        — average accuracy
      all_probs : list[np.ndarray]  — (N_i, 2) softmax probabilities per task
      all_labels: list[np.ndarray]  — ground-truth labels per task
    """
    model.eval()
    model.to(dev).to(dtype)

    per_task_acc = []
    all_probs = []
    all_labels = []

    for tid, loader in enumerate(task_test_loaders):
        metrics = evaluate(model, loader, tid)
        per_task_acc.append(metrics["accuracy"])

        # Collect logits for CSV export — re-run a lightweight forward
        # to also capture probs here (avoid duplicating evaluate logic).
        probs_batches, label_batches = [], []
        with torch.no_grad():
            for images, labels in loader:
                images = images.to(dev).to(dtype)
                logits = model(images, tid).float().cpu()
                p = torch.softmax(logits, dim=1).numpy()
                probs_batches.append(p)
                label_batches.append(labels.cpu().numpy())
        all_probs.append(np.concatenate(probs_batches, axis=0))
        all_labels.append(np.concatenate(label_batches, axis=0))

    AA = float(np.mean(per_task_acc))
    return {
        "per_task": per_task_acc,
        "AA": AA,
        "all_probs": all_probs,
        "all_labels": all_labels,
    }


# ─────────────────────────────────────────────────────────────────
# 5.  Compress one continual-learning method
# ─────────────────────────────────────────────────────────────────
def compress_one_method(
    method: str,
    task_names: List[str],
    task_test_loaders: List[DataLoader],
) -> Tuple[List[Dict], Optional[float]]:
    """
    Find the final checkpoint for *method* using the modeling.py API,
    load it, apply all compression variants, and return:
      rows     — list of result dicts (one per variant)
      fp32_AA  — baseline AA (needed externally for dAA calculation)
    """
    # ── Find the last task for this method ─────────────────────────
    final_task_id = find_final_task_id(method)
    if final_task_id is None:
        print(f"\n  ✗ No checkpoints found for {method}; skipping.")
        return [], None

    print(f"\n{'─' * 60}\n  METHOD: {method}  ←  {method}_T{final_task_id}.pth\n{'─' * 60}")

    # ── Reload using the official API ──────────────────────────────
    #        ckpt = load_checkpoint('<method>', <task_id>)
    checkpoint = load_checkpoint(method, final_task_id)
    if checkpoint is None:
        print(f"  ✗ Could not load checkpoint for {method}_T{final_task_id}")
        return [], None

    #        model = restore_model_from_checkpoint(ckpt)
    base_model = restore_model_from_checkpoint(checkpoint)
    if base_model is None:
        print(f"  ✗ Could not restore model from checkpoint {method}_T{final_task_id}")
        return [], None

    rows = []
    n_tasks = len(task_names)

    # ── FP32 baseline ───────────────────────────────────────────────
    base_gpu = copy.deepcopy(base_model).to(DEVICE)
    fp32_res = evaluate_across_tasks(base_gpu, task_test_loaders, DEVICE, torch.float32)
    fp32_AA = fp32_res["AA"]
    fp32_size = disk_size_mb(base_model)
    fp32_lat = latency_ms(base_gpu, DEVICE, torch.float32)

    row_fp32 = {
        "Method": method,
        "Variant": "FP32",
        "Size (MB)": fp32_size,
        "Latency (ms)": fp32_lat,
        "AA": round(fp32_AA * 100, 2),
        "dAA": 0.00,
    }
    for i, name in enumerate(task_names):
        row_fp32[name] = round(fp32_res["per_task"][i] * 100, 2)
    row_fp32["_probs"] = fp32_res["all_probs"]
    row_fp32["_labels"] = fp32_res["all_labels"]
    rows.append(row_fp32)
    print(f"  FP32          : AA={fp32_AA*100:.2f}%  "
          f"size={fp32_size} MB  lat={fp32_lat} ms")

    # ── FP16 ────────────────────────────────────────────────────────
    try:
        if DEVICE.type == "cuda":
            half_model = copy.deepcopy(base_model).to(DEVICE).half()
            fp16_res = evaluate_across_tasks(half_model, task_test_loaders,
                                             DEVICE, torch.float16)
            fp16_size = disk_size_mb(half_model)
            fp16_lat = latency_ms(half_model, DEVICE, torch.float16)
            fp16_AA = fp16_res["AA"]
            row_fp16 = {
                "Method": method,
                "Variant": "FP16",
                "Size (MB)": fp16_size,
                "Latency (ms)": fp16_lat,
                "AA": round(fp16_AA * 100, 2),
                "dAA": round((fp16_AA - fp32_AA) * 100, 2),
            }
            for i, name in enumerate(task_names):
                row_fp16[name] = round(fp16_res["per_task"][i] * 100, 2)
            row_fp16["_probs"] = fp16_res["all_probs"]
            row_fp16["_labels"] = fp16_res["all_labels"]
            rows.append(row_fp16)
            print(f"  FP16          : AA={fp16_AA*100:.2f}%  "
                  f"size={fp16_size} MB  lat={fp16_lat} ms")
            del half_model
        else:
            print("  FP16          : skipped (no CUDA)")
    except Exception as exc:
        print(f"  FP16          : ✗ FAILED ({exc})")

    # ── INT8 dynamic quantisation ──────────────────────────────────
    try:
        qmodel = torch.ao.quantization.quantize_dynamic(
            copy.deepcopy(base_model).cpu().eval(),
            {nn.Linear},
            dtype=torch.qint8,
        )
        cpu_dev = torch.device("cpu")
        int8_res = evaluate_across_tasks(qmodel, task_test_loaders,
                                         cpu_dev, torch.float32)
        int8_size = disk_size_mb(qmodel)
        int8_lat = latency_ms(qmodel, cpu_dev, torch.float32, n=10, bs=8)
        int8_AA = int8_res["AA"]
        row_int8 = {
            "Method": method,
            "Variant": "INT8-dynamic",
            "Size (MB)": int8_size,
            "Latency (ms)": int8_lat,
            "AA": round(int8_AA * 100, 2),
            "dAA": round((int8_AA - fp32_AA) * 100, 2),
        }
        for i, name in enumerate(task_names):
            row_int8[name] = round(int8_res["per_task"][i] * 100, 2)
        row_int8["_probs"] = int8_res["all_probs"]
        row_int8["_labels"] = int8_res["all_labels"]
        rows.append(row_int8)
        print(f"  INT8-dynamic  : AA={int8_AA*100:.2f}%  "
              f"size={int8_size} MB  lat={int8_lat} ms (CPU)")
        del qmodel
    except Exception as exc:
        print(f"  INT8-dynamic  : ✗ FAILED ({exc})")

    # ── Magnitude pruning sweep ────────────────────────────────────
    for amt in PRUNE_AMOUNTS:
        key = f"Prune-{int(amt * 100)}%"
        try:
            pm = prune_copy(base_model, amt).to(DEVICE)
            p_res = evaluate_across_tasks(pm, task_test_loaders,
                                          DEVICE, torch.float32)
            p_size = disk_size_mb(pm)
            p_lat = latency_ms(pm, DEVICE, torch.float32)
            p_AA = p_res["AA"]
            row_p = {
                "Method": method,
                "Variant": key,
                "Size (MB)": p_size,
                "Latency (ms)": p_lat,
                "AA": round(p_AA * 100, 2),
                "dAA": round((p_AA - fp32_AA) * 100, 2),
            }
            for i, name in enumerate(task_names):
                row_p[name] = round(p_res["per_task"][i] * 100, 2)
            row_p["_probs"] = p_res["all_probs"]
            row_p["_labels"] = p_res["all_labels"]
            rows.append(row_p)
            print(f"  {key:<12}  : AA={p_AA*100:.2f}%  "
                  f"size={p_size} MB  lat={p_lat} ms")
        except Exception as exc:
            print(f"  {key:<12}  : ✗ FAILED ({exc})")
        finally:
            del pm
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

    del base_gpu
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    return rows, fp32_AA


# ─────────────────────────────────────────────────────────────────
# 6.  Save logits CSV for one variant × task
# ─────────────────────────────────────────────────────────────────
def save_logits_csv(method: str, variant: str,
                    task_id: int, task_name: str,
                    probs: np.ndarray, labels: np.ndarray,
                    image_paths: Optional[List[str]] = None) -> Path:
    """Write P_normal, P_anomaly CSV for a single variant on a single task."""
    safe_var = variant.replace("%", "pct").replace(" ", "_")
    safe_method = method.replace(" ", "_")
    safe_task = task_name.replace(" ", "_")
    csv_path = OUTPUT_DIR / f"{safe_method}_{safe_var}_T{task_id}_{safe_task}_logits.csv"

    n = probs.shape[0]
    if image_paths is None or len(image_paths) != n:
        image_paths = [f"sample_{i:06d}" for i in range(n)]

    df = pd.DataFrame({
        "image_path": image_paths[:n],
        "true_label": labels,
        "P_normal": probs[:, 0],
        "P_anomaly": probs[:, 1],
    })
    df.to_csv(csv_path, index=False)
    return csv_path


# ─────────────────────────────────────────────────────────────────
# 7.  Main
# ─────────────────────────────────────────────────────────────────
def main():
    # ------------------------------------------------------------------
    # Discover datasets (same as modeling.py)
    # ------------------------------------------------------------------
    all_dataset_dirs = sorted(
        d.name for d in DATA_DIR.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    )
    print(f"Datasets found ({len(all_dataset_dirs)}): {all_dataset_dirs}\n")

    # ------------------------------------------------------------------
    # Build test loaders for every dataset (skip ones that fail)
    # ------------------------------------------------------------------
    task_names = []
    task_test_loaders = []
    task_image_paths = []   # per‑task list of image paths for CSV export

    for ds_name in all_dataset_dirs:
        try:
            print(f"Loading test loader: {ds_name} ...")
            train_loader, test_loader = get_preprocessed_data_loaders(
                ds_name,
                batch_size=BATCH_SIZE,
                num_workers=NUM_WORKERS,
                seed=SEED,
                data_dir=DATA_DIR,
            )
            task_names.append(ds_name)
            task_test_loaders.append(test_loader)

            # Gather image paths
            test_dataset = test_loader.dataset
            if hasattr(test_dataset, "samples"):
                paths = [str(s[0]) for s in test_dataset.samples]
            else:
                paths = [f"sample_{i:06d}" for i in range(len(test_dataset))]
            task_image_paths.append(paths)

        except Exception as e:
            print(f"  SKIPPING '{ds_name}': {e}")

    if len(task_names) == 0:
        raise RuntimeError("No valid datasets found. Check data/ directory.")

    n_tasks = len(task_names)
    print(f"\nUsing {n_tasks} task(s): {task_names}\n")

    # ------------------------------------------------------------------
    # For each method: find final task_id → load checkpoint → compress → evaluate
    # ------------------------------------------------------------------
    all_rows = []

    for method in METHODS:
        rows, _fp32_AA = compress_one_method(
            method, task_names, task_test_loaders)

        if not rows:
            continue

        # Save logits CSVs for every variant
        for row in rows:
            variant = row["Variant"]
            probs_list = row.pop("_probs", None)
            labels_list = row.pop("_labels", None)
            if probs_list is None or labels_list is None:
                continue

            csv_paths = []
            for tid, tname in enumerate(task_names):
                cp = save_logits_csv(
                    method, variant, tid, tname,
                    probs_list[tid], labels_list[tid],
                    task_image_paths[tid] if tid < len(task_image_paths) else None,
                )
                csv_paths.append(str(cp))
            row["logits_csvs"] = " ; ".join(csv_paths)

        all_rows.extend(rows)

    if not all_rows:
        print("\nNo results generated.")
        return

    # ------------------------------------------------------------------
    # Build summary DataFrame
    # ------------------------------------------------------------------
    # Columns: Method, Variant, Size (MB), Latency (ms), [task_names], AA, dAA
    base_cols = ["Method", "Variant", "Size (MB)", "Latency (ms)"]
    extra_cols = ["logits_csvs"]
    col_order = base_cols + task_names + ["AA", "dAA"] + extra_cols

    summary_df = pd.DataFrame(all_rows)
    # Ensure all expected columns exist
    for c in col_order:
        if c not in summary_df.columns:
            summary_df[c] = ""
    summary_df = summary_df[col_order]

    # ── Save summary CSV ──────────────────────────────────────────────
    summary_csv = OUTPUT_DIR / "green_compression_summary.csv"
    summary_df.to_csv(summary_csv, index=False)
    print(f"\n✔ Summary CSV → {summary_csv}")

    # ── Save full results JSON ────────────────────────────────────────
    results_json = OUTPUT_DIR / "green_compression_results.json"
    # Convert DataFrame to dict, handling NumPy types
    json_safe = json.loads(summary_df.to_json(orient="records", double_precision=4))
    with open(results_json, "w") as f:
        json.dump(json_safe, f, indent=2)
    print(f"✔ Results JSON → {results_json}")

    # ── Pretty-print the comparison table ─────────────────────────────
    sep = "=" * (80 + len(task_names) * 11)
    print("\n" + sep)
    print("  GREEN AI COMPRESSION — CONTINUAL-LEARNING METHODS")
    print(sep)

    # Header
    header = f"  {'Method':<16s} {'Variant':<14s} {'Size(MB)':>8s} {'Lat(ms)':>8s}"
    for name in task_names:
        header += f"  {name[:10]:>10s}"
    header += f"  {'AA':>7s}  {'dAA':>7s}"
    print(header)
    print("  " + "─" * (78 + len(task_names) * 11))

    # Rows
    for _, r in summary_df.iterrows():
        line = (f"  {r['Method']:<16s} {r['Variant']:<14s} "
                f"{r['Size (MB)']:>8.2f} {r['Latency (ms)']:>8.4f}")
        for name in task_names:
            line += f"  {r[name]:>10.2f}"
        line += f"  {r['AA']:>7.2f}  {r['dAA']:>+7.2f}"
        print(line)

    print(sep)
    print(f"  AA  = Average Accuracy across {n_tasks} tasks (datasets)")
    print(f"  dAA = Δ from method's own FP32 baseline")
    print(sep)

    return all_rows


if __name__ == "__main__":
    main()