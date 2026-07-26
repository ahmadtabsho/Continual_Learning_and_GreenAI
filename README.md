<div align="center">

# Green Continual Learning for Multi-Domain Medical Image Analysis

### Knowledge Distillation, Replay, and Post-Training Compression

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1+cu121-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/Paper-CVPR%20format-b31b1b)](APAI_paper.pdf)

**Advanced Programming for AI — AA 2025/2026 · University of Verona**
Prof. Cigdem Beyan

[Ahmad Tabsho](mailto:ahmad.tabsho@studenti.univr.it) (VR548991) · [Nooreen Amir Jan](mailto:nooreenamir.jan@studenti.univr.it) (VR545645)

[**Paper**](APAI_paper.pdf) · [**Full Report**](report.md) · [**Green AI Report**](GreenAI/GreenAI_Report.md) · [**Method Notes**](docs/LwF_Proposed_Method.md)

</div>

---

## TL;DR

Hospitals get new scanners and new diagnostic tasks over time, but privacy law usually forbids keeping the old patient images around. We benchmark **three continual-learning methods** — **LwF** (zero-storage distillation), **iCaRL** (exemplar replay), and **DER++** (dark experience replay) — on **two cross-modality medical streams**, under one identical Multi-Head ResNet-18 protocol. Then we add a **Green AI axis**: every trained checkpoint is compressed post-training (FP16, INT8, magnitude pruning) and re-evaluated for accuracy, size, latency, and CO₂eq.

Two headline findings:

- **No single method dominates.** DER++ wins the classification stream (AA 74.7%, BWT −3.8%); iCaRL wins the anomaly-detection stream (AA 79.4%, BWT −2.4%). LwF is a close second on *both* while storing **zero patient data**.
- **FP16 is a free win.** Half the model size (44.8 → 22.4 MB), ~1.6× faster GPU inference, and essentially **no accuracy loss** on any method. Pruning is nearly free up to 30% sparsity and collapses at 70%.

---

## Table of Contents

- [The Problem](#the-problem)
- [Benchmarks](#benchmarks)
- [Method](#method)
- [Results](#results)
  - [Benchmark I — Multi-Class Classification](#benchmark-i--multi-class-classification-3-tasks)
  - [Benchmark II — Anomaly Detection](#benchmark-ii--anomaly-detection-6-tasks)
  - [LwF Ablation Study](#lwf-ablation-study)
  - [Green AI — Post-Training Compression](#green-ai--post-training-compression)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Reproducing the Results](#reproducing-the-results)
- [Metrics](#metrics)
- [Citation](#citation)
- [Acknowledgements & License](#acknowledgements--license)

---

## The Problem

**Catastrophic forgetting.** Train a network on task A, then on task B, and its performance on A collapses. In medical imaging this is especially painful for three reasons:

| Challenge | Why it breaks standard continual learning |
|---|---|
| **Privacy** | Legal restrictions forbid storing or replaying past patient images → replay-based methods are often not deployable. |
| **Domain shift** | Consecutive tasks are *different modalities* (dermoscopy → chest X-ray → retina), so new-task data is a poor proxy for the old distribution. |
| **Heterogeneous label spaces** | Tasks mix multi-class (one diagnosis), multi-label (several findings per image), and binary (normal vs. anomaly) → a single softmax head is disqualified. |

On top of that, **deployment cost matters**: training and serving large models burns energy and emits carbon. We therefore treat efficiency as a first-class metric rather than an afterthought.

---

## Benchmarks

### Benchmark I — Multi-Class / Multi-Label Classification (3 tasks)

| Task | Dataset | Modality | Label space | Train | Val | Metric |
|:-:|---|---|---|:-:|:-:|---|
| 0 | **HAM10000** | Dermoscopy (skin lesions) | 7-class | 5,976 | 1,494 | Top-1 accuracy |
| 1 | **CheXpert** (small) | Chest X-ray | 14 **multi-label** | 10,000 (capped) | 234 | Macro AUC |
| 2 | **APTOS 2019** | Retinal fundus (DR grading) | 5-class | 2,930 | 366 | Top-1 accuracy |

### Benchmark II — Binary Anomaly Detection (6 tasks)

Six datasets from the MVFA-AD / MediaBrain suite, each a binary *normal vs. anomaly* task:

`Brain_AD` (MRI) → `Chest_AD` (X-ray) → `Histopathology` → `Liver_AD` (CT) → `Retina_OCT2017` → `Retina_RESC`

**Preprocessing (both benchmarks):** images resized to **224×224**, ImageNet normalization. Training augmentation = RandomCrop + HorizontalFlip + ColorJitter. HAM10000 uses a stratified 80/20 split with deduplication by `lesion_id`; CheXpert uses the **U-Zeros** policy (uncertain `-1` labels → negative); APTOS uses the official competition split.

---

## Method

### Multi-Head ResNet-18

One shared ImageNet-pretrained backbone, one small classification head added **dynamically** per task (expanding-head setting). Total ≈ **11.19M** parameters (backbone 11.18M; all heads < 15K combined).

```
Input (3 × 224 × 224)
        │
        ▼
 ResNet-18 backbone  ← shared, ImageNet-pretrained, fc removed
        │
        ▼
  512-d feature vector
        │
 ┌──────┴──────┬──────────────┬──────────────┐
 ▼             ▼              ▼              ▼
Head 0        Head 1        Head 2         …
HAM10000      CheXpert      APTOS
512 → 7       512 → 14      512 → 5
(CE loss)     (BCE loss)    (CE loss)
```

### Continual-learning methods

| Method | Family | Stores | Core idea |
|---|---|---|---|
| **Fine-tuning** | — | none | Lower bound: sequential training, no protection. |
| **EWC** | Regularisation | Fisher diag. | Penalises changes to weights important for old tasks. |
| **LwF** *(focus)* | Distillation | **none** ✓ | Freeze the previous model as a **teacher**; distil its old-head outputs on *new*-task images. |
| **iCaRL** | Replay | images | ~20 exemplars/class selected by **herding** (closest to class mean in feature space) + distillation. |
| **DER++** | Replay | images + logits | Reservoir buffer of `(image, label, logits_at_insertion)`; CE on new data + MSE on stored logits (α=1.0) + CE on stored labels (β=0.5). |

The paper reports the three main methods (LwF, iCaRL, DER++); Fine-tuning and EWC are included in the code and in [`all_results.json`](all_results.json) as reference points.

### LwF objective

```
L_total = L_new(x_new)  +  λ · Σ_{j<t}  L_distill( f_j^student(x_new), f_j^teacher(x_new) )
```

with `λ = 1.0`, `T = 2.0` by default. No old data is ever touched.

> ### ⚠️ On "our method"
> **LwF is not our invention** — it is Li & Hoiem, *ECCV 2016*. Where LwF is marked "proposed" it means *the method this work focuses on and adapts*, as opposed to the replay baselines. Our actual contributions are the **adaptation** and the **application**:
>
> 1. **MSE-on-sigmoid distillation for multi-label heads.** Softmax-KL is undefined for 14 independent binary findings, so the CheXpert head distils with `MSE(σ(s/T), σ(t/T))` instead.
> 2. **T² gradient scaling** on the KL term (from Hinton et al.'s KD), compensating for the gradient shrinkage temperature introduces.
> 3. **End-to-end training** — we drop the original two-stage frozen-backbone warm-up and train everything with Adam from epoch 1.
> 4. **Cross-modality medical benchmark.** Original LwF assumes new-task data approximates the old domain; here every task is a different modality, which makes the distillation signal noisier and explains LwF's larger BWT.
>
> See [`docs/LwF_Proposed_Method.md`](docs/LwF_Proposed_Method.md) for the full original-vs-ours breakdown.

### Training setup

| Hyperparameter | Value |
|---|---|
| Epochs per task | 10 |
| Batch size | 32 |
| Optimizer | Adam |
| Learning rate | 1e-4 |
| Weight decay | 1e-5 |
| Seed | 42 (deterministic cuDNN) |
| Hardware | NVIDIA RTX 4060 Laptop GPU |

---

## Results

### Benchmark I — Multi-Class Classification (3 tasks)

Per-task performance **after the full 3-task sequence**. HAM10000 / APTOS = accuracy, CheXpert = macro AUC.

| Method | T0 HAM10000 | T1 CheXpert | T2 APTOS | **AA ↑** | **BWT ↑** | Stores |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Fine-tuning | 72.4 | 57.4 | 81.1 | 70.3 | −8.7 | none |
| EWC | 72.4 | 56.8 | 77.9 | 69.0 | −10.3 | Fisher |
| **LwF** *(focus)* | 72.3 | 63.2 | **82.5** | 72.7 | −12.4 | **none ✓** |
| iCaRL | 72.2 | 59.4 | 78.7 | 70.1 | −9.3 | images |
| **DER++** | **79.7** | **67.7** | 76.8 | **74.7** | **−3.8** | img + logits |

**Reading the table:**
- **DER++ wins** on both AA (74.7%) and forgetting (BWT −3.8%) — but it pays for it by storing images *and* logits, which is the least privacy-compatible option.
- **LwF is second on AA (72.7%) and the only method that stores nothing.** Its worse BWT comes almost entirely from CheXpert, whose AUC drops 78.0 → 63.2 once APTOS is learned.
- **iCaRL's herding underperforms here** because class-mean semantics are ill-defined for a 14-label multi-label task.
- **EWC barely beats plain fine-tuning**, a known weakness of diagonal-Fisher regularisation under heavy domain shift.

### Benchmark II — Anomaly Detection (6 tasks)

Final per-task accuracy (%) after all six tasks:

| Method | Brain | Chest | Histo | Liver | OCT | RESC | **AA ↑** | **BWT ↑** |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| **LwF** *(focus)* | 47.0 | 95.3 | 43.2 | **89.8** | **97.5** | **97.4** | 78.4 | −17.0 |
| **iCaRL** | **84.3** | 95.3 | **56.4** | 56.6 | **97.5** | 86.1 | **79.4** | **−2.4** |
| DER++ | 72.3 | **95.6** | 50.0 | 57.8 | 67.5 | 87.8 | 71.8 | −15.4 |

**The ranking flips.** iCaRL is best here (AA 79.4%, BWT −2.4%) — on *binary* tasks its herding exemplars behave far better than on multi-label X-rays. LwF is again essentially tied at the top on AA. **Histopathology and Brain are the hardest to retain**, which drives LwF's forgetting. The practical takeaway: **method ranking is benchmark-dependent**, so single-benchmark continual-learning claims should be read with caution.

### LwF Ablation Study

<div align="center"><img src="ablation_results.png" alt="LwF ablation over temperature, lambda, and backbone" width="90%"></div>

**Temperature T** (λ=1.0, ResNet-18):

| T | HAM10000 | CheXpert | APTOS | AA | BWT |
|:-:|:-:|:-:|:-:|:-:|:-:|
| **1** | 72.3 | 60.7 | 80.3 | **71.1** | −9.5 |
| 2 | 72.5 | 56.7 | 81.4 | 70.2 | −12.3 |
| 4 | 72.0 | 60.6 | 79.5 | 70.7 | −10.8 |
| 8 | 72.3 | 58.3 | 82.0 | 70.9 | −12.8 |

`T=1` is best. The "softer targets transfer more" pattern from single-domain KD **does not reproduce** on a heterogeneous multi-modality stream.

**Distillation weight λ** (T=2.0, ResNet-18):

| λ | HAM10000 | CheXpert | APTOS | AA | BWT |
|:-:|:-:|:-:|:-:|:-:|:-:|
| **0.5** | 72.3 | 67.1 | 79.5 | **73.0** | **−6.5** |
| 1.0 | 72.4 | 61.3 | 83.3 | 72.3 | −11.9 |
| 2.0 | 72.3 | 59.5 | 81.1 | 71.0 | −11.8 |

`λ=0.5` gives the best stability–plasticity trade-off: a weaker distillation pull leaves room for the new task while still protecting the old ones.

**Backbone** (T=2.0, λ=1.0):

| Backbone | Params | HAM10000 | CheXpert | APTOS | AA | BWT | Time |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| **ResNet-18** | 11.2M | 72.8 | 61.4 | 80.9 | **71.7** | **−11.0** | 1,256 s |
| ResNet-50 | 23.5M | 20.3 | 54.7 | 80.3 | 51.8 | −41.2 | 2,453 s |

**ResNet-50 catastrophically failed** — HAM10000 collapsed 84.1% → 53.3% → 20.3% (near chance for 7 classes), BWT −41.2%. Bigger is not better at this data scale under sequential Adam @ 1e-4.

**Best greedy config:** `T=1`, `λ=0.5`, ResNet-18 → **AA 71.1%, BWT −10.3%** (saved as `checkpoints/lwf_best.pth`).

### Green AI — Post-Training Compression

<div align="center"><img src="GreenAI/compression_plot.png" alt="Accuracy / size / latency trade-off across compression techniques" width="90%"></div>

Every technique is applied **post-training, with zero retraining**, to all three checkpoints, with the whole study wrapped in a **CodeCarbon** tracker (total cost: a few grams of CO₂eq).

| Technique | Size (MB) | Latency | ΔAA (across 3 methods) | Verdict |
|---|:-:|:-:|:-:|---|
| FP32 (baseline) | 44.8 | ~9.3 ms (GPU) | — | reference |
| **FP16 (half precision)** | **22.4 (½×)** | **~5.5 ms (GPU)** | −0.08 … +0.07 | 🏆 **free 2× compression + 1.6× speedup** |
| INT8 dynamic | 44.8 (no change) | CPU-only | −0.03 … +0.26 | wrong tool for a conv-net |
| Prune 30% | 44.8 | ~9.3 ms | −0.62 … **+0.57** | safe — LwF/iCaRL even *improve* |
| Prune 50% | 44.8 | ~9.1 ms | −0.9 … −2.7 | borderline |
| Prune 70% | 44.8 | ~9.2 ms | −1.6 … −8.9 | collapses (APTOS hit hardest) |

**Findings:**

- **FP16 is the headline result.** Half the size, ~1.6× faster on GPU, essentially zero accuracy change on *every* method — a genuine "greener deployment for free" argument for clinical deployment.
- **INT8 dynamic quantization gives no size benefit here** because `torch.quantization.quantize_dynamic` only targets `nn.Linear` — i.e. our tiny task heads. The conv-heavy backbone is untouched. Real INT8 gains would need **static PTQ** (calibration + conv quantization).
- **Magnitude pruning degrades gracefully to ~30% sparsity**, is borderline at 50%, and collapses at 70%. Note that *unstructured* pruning zeroes weights but does **not** shrink the file or speed up dense inference — realising those gains needs sparse kernels or **structured** pruning.
- **LwF compresses gracefully**, reinforcing its framing as a lean, privacy-safe, green continual-learning choice.

> **Caveat:** INT8 latency is measured on CPU (where dynamic quantization actually executes), so it is *not* comparable to the GPU numbers. Read that row only as "no size benefit on a conv-net."

---

## Repository Structure

```
APAI_Project/
├── scripts/
│   ├── 01_data_pipeline.ipynb        # Datasets, transforms, ContinualTaskLoader (Benchmark I)
│   ├── data_download.py              # Downloads the 6 anomaly-detection datasets (gdown)
│   ├── data_preprocess.py            # MedicalADDataset + transforms + loader factory (Benchmark II)
│   └── modeling.py                   # Full CL pipeline for Benchmark II (LwF / iCaRL / DER++)
│
├── 02_model.ipynb                    # MultiHeadResNet, losses, checkpoint utilities
├── Methods_Comparision.ipynb         # Benchmark I training — all 5 methods → all_results.json
├── ablation.ipynb                    # LwF ablation over T, λ, backbone → ablation_results.png
├── GreenAI_Compression_Experiment.ipynb  # FP16 / INT8 / pruning on trained checkpoints
│
├── GreenAI/
│   ├── GreenAI_Techniques.ipynb      # Green AI techniques walkthrough
│   ├── GreenAI_Report.md             # Companion write-up
│   ├── compression_results.{json,csv}
│   ├── compression_plot.png
│   └── emissions.csv                 # CodeCarbon log
│
├── checkpoints/                      # lwf_final · lwf_best · icarl_final · derpp_final · ewc_final · finetuning_final
├── datasets/                         # HAM10000 · CheXpert(small) · APTOS-2019 (not tracked)
├── docs/
│   └── LwF_Proposed_Method.{md,tex,pdf}   # Original LwF vs. our variant
│
├── all_results.json                  # Benchmark I — AA / BWT / accuracy matrix per method
├── results_comparison_AD.json        # Benchmark II — AA / BWT / accuracy matrix per method
├── cell_output_AD.txt                # Benchmark II training log (per-task, per-epoch)
├── report.md · Project_Report.html    # Full methodology + results report
├── APAI_paper.pdf                    # Final paper (CVPR format)
└── author-kit-CVPR2026-v1-latex-/    # LaTeX sources (paper lives in overleaf_paper/paper.tex)
```

<sub>The root also contains `03_training copy.ipynb` and `04_ablation copy.ipynb`, which are older snapshots of `Methods_Comparision.ipynb` and `ablation.ipynb` respectively.</sub>

---

## Getting Started

### 1. Environment

```bash
git clone https://github.com/ahmadtabsho/APAI_Project.git
cd APAI_Project

conda create -n ai-clean python=3.10 -y
conda activate ai-clean

# PyTorch with CUDA 12.1 (drop the index-url for a CPU-only install)
pip install torch==2.5.1 torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# extras used by specific experiments
pip install matplotlib jupyter gdown codecarbon
```

Verify the GPU is visible:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### 2. Data

**Benchmark I** — download manually (Kaggle account required) into `datasets/`:

| Dataset | Source | Expected layout |
|---|---|---|
| HAM10000 | [Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) | `datasets/ham10000/{HAM10000_images_part_1,HAM10000_images_part_2,HAM10000_metadata.csv}` |
| CheXpert (small) | [Kaggle](https://www.kaggle.com/datasets/ashery/chexpert) | `datasets/CheXpert(small)/{train,valid,train.csv,valid.csv}` |
| APTOS 2019 | [Kaggle](https://www.kaggle.com/c/aptos2019-blindness-detection/data) | `datasets/APTOS-2019/{train_images,val_images,test_images,train_1.csv,valid.csv,test.csv}` |

**Benchmark II** — scripted download + extraction of the six anomaly-detection datasets into `../data/`:

```bash
cd scripts
python data_download.py
```

> Datasets are **not** tracked in this repository — they are large and subject to their own licences and data-use agreements. Obtain them from the original sources and respect those terms.

---

## Reproducing the Results

### Benchmark I — classification stream

```bash
jupyter notebook
```

Run in order (each notebook is self-contained, so you can also run them independently):

| Step | Notebook | Produces |
|:-:|---|---|
| 1 | `scripts/01_data_pipeline.ipynb` | Verifies the data pipeline, sample grids |
| 2 | `02_model.ipynb` | Model definition sanity checks |
| 3 | `Methods_Comparision.ipynb` | `all_results.json`, `checkpoints/*.pth` |
| 4 | `ablation.ipynb` | `ablation_results.png` |
| 5 | `GreenAI_Compression_Experiment.ipynb` | `GreenAI/compression_results.{json,csv}`, `compression_plot.png`, `emissions.csv` |

### Benchmark II — anomaly-detection stream

```bash
cd scripts
python modeling.py        # runs LwF → iCaRL → DER++ over all discovered datasets
```

Hyperparameters live at the top of `scripts/modeling.py`. Set `FULL_TRAINING = False` for a 1-epoch dry run to validate the pipeline before committing GPU hours. Results are written to `results_comparison_AD.json`.

**Runtime reference (RTX 4060 Laptop):** ~21 min per LwF run on Benchmark I at 10 epochs/task; ResNet-50 roughly doubles that.

---

## Metrics

With `a_{i,j}` = accuracy on task *j* after training through task *i*, over *T* tasks:

**Average Accuracy (AA)** — mean performance across all tasks at the end of the sequence:

```
AA = (1/T) · Σ_j a_{T,j}
```

**Backward Transfer (BWT)** — how much learning later tasks hurt earlier ones. Negative = forgetting; closer to 0 is better:

```
BWT = (1/(T-1)) · Σ_{j<T} ( a_{T,j} − a_{j,j} )
```

Single-label tasks are scored with top-1 accuracy; multi-label CheXpert with macro-averaged AUC; anomaly-detection tasks with accuracy (macro-F1 also logged). The full accuracy matrices `a_{i,j}` are stored in `all_results.json` and `results_comparison_AD.json`.

---

## Key Takeaways

1. **Privacy has a measurable but modest price.** LwF stores nothing and still lands within ~2 AA points of the best replay method on both benchmarks. For clinical settings where retaining patient images is not an option, that trade is very defensible.
2. **Benchmark-dependent rankings are the norm, not the exception.** DER++ and iCaRL swap places between the two streams. Continual-learning results from one benchmark should not be extrapolated.
3. **Distillation hyperparameters do not transfer from single-domain KD.** Higher temperature did not help; a *weaker* distillation weight (λ=0.5) was better than the default λ=1.0.
4. **Capacity is not the bottleneck — stability is.** ResNet-50 forgot catastrophically (BWT −41.2%) where ResNet-18 held together.
5. **Efficiency should be reported alongside accuracy.** FP16 halves the deployment footprint for free; the popular "just quantize it" reflex (INT8 dynamic) does nothing at all for a conv-net.

---

## Citation

```bibtex
@misc{tabsho2026greencl,
  title  = {Green Continual Learning for Multi-Domain Medical Image Analysis:
            Knowledge Distillation, Replay, and Post-Training Compression},
  author = {Tabsho, Ahmad and Amir Jan, Nooreen},
  year   = {2026},
  note   = {Advanced Programming for AI course project, University of Verona},
  url    = {https://github.com/ahmadtabsho/APAI_Project}
}
```

### Methods we build on

| Method | Reference |
|---|---|
| LwF | Li & Hoiem. *Learning without Forgetting.* ECCV 2016 |
| Knowledge Distillation | Hinton et al. *Distilling the Knowledge in a Neural Network.* 2015 |
| EWC | Kirkpatrick et al. *Overcoming catastrophic forgetting in neural networks.* PNAS 2017 |
| iCaRL | Rebuffi et al. *iCaRL: Incremental Classifier and Representation Learning.* CVPR 2017 |
| DER++ | Buzzega et al. *Dark Experience for General Continual Learning.* NeurIPS 2020 |
| Green AI | Schwartz et al. *Green AI.* CACM 2020 |

---

## Acknowledgements & License

Course project for **Advanced Programming for AI (AA 2025/2026)**, University of Verona, supervised by **Prof. Cigdem Beyan**. Thanks to the maintainers of HAM10000, CheXpert, APTOS 2019, and the MVFA-AD / MediaBrain anomaly-detection collections for making their data available.

Code is released under the [MIT License](LICENSE). **Datasets are not covered by this licence** — each is governed by its own terms, and none are redistributed here.

> ⚕️ **Not for clinical use.** This is a research and coursework artifact. Nothing here has been validated for diagnostic or clinical decision-making.

<div align="center"><sub>Both authors contributed equally. Ahmad Tabsho led the continual-learning direction and the classification benchmark; Nooreen Amir Jan led the Green AI perspective and the anomaly-detection benchmark.</sub></div>
