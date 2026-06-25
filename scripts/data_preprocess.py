import numpy as np
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split
import torch
from torchvision import transforms as T
from collections import Counter
import matplotlib.pyplot as plt
import random


# ---------------------------------------------------------------------------
# Make images compatible with ImageNet pretrained models.
# Preserve medical information while reducing domain differences.
# This implements Domain-Incremental Continual Learning for
# Medical Anomaly Detection across multiple organ/disease datasets.
# ---------------------------------------------------------------------------

class MedicalADDataset(Dataset):
    """PyTorch Dataset for Medical Anomaly Detection.

    Expects a root directory with the following MVTec-AD-style layout:
        root_dir/
          good/
            img/          <-- normal (label=0) images
          Ungood/
            img/          <-- anomalous (label=1) images
    """

    SUPPORTED_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.samples = []
        self.class_counts = {0: 0, 1: 0}

        # --- normals (label = 0) ---
        good_img_dir = self.root_dir / "good" / "img"
        if good_img_dir.is_dir():
            for img_path in sorted(good_img_dir.glob("*")):
                if img_path.suffix.lower() in self.SUPPORTED_SUFFIXES:
                    self.samples.append((img_path, 0))
                    self.class_counts[0] += 1

        # --- abnormals (label = 1) ---
        bad_img_dir = self.root_dir / "Ungood" / "img"
        if bad_img_dir.is_dir():
            for img_path in sorted(bad_img_dir.glob("*")):
                if img_path.suffix.lower() in self.SUPPORTED_SUFFIXES:
                    self.samples.append((img_path, 1))
                    self.class_counts[1] += 1

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No images found in {self.root_dir} "
                f"(checked {good_img_dir} and {bad_img_dir})"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

    def get_labels(self):
        """Return list of integer labels for all samples."""
        return [label for _, label in self.samples]

    def summary(self):
        """Return a human-readable summary string."""
        total = len(self.samples)
        return (
            f"MedicalADDataset | total={total} | "
            f"normal={self.class_counts[0]} ({100*self.class_counts[0]/total:.1f}%) | "
            f"anomaly={self.class_counts[1]} ({100*self.class_counts[1]/total:.1f}%)"
        )


# ---------------------------------------------------------------------------
# Default transforms (ImageNet-pretrained compatible)
# ---------------------------------------------------------------------------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
IMG_SIZE      = 224


def get_train_transform(augment=True):
    """Training transform: resize, optional augmentations, tensor, normalize."""
    layers = [T.Resize((IMG_SIZE, IMG_SIZE))]
    if augment:
        layers += [
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(degrees=10),
        ]
    layers += [
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return T.Compose(layers)


def get_test_transform():
    """Validation/test transform: resize, tensor, normalize (no augmentation)."""
    return T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# ---------------------------------------------------------------------------
# Main entry-point for modeling.py
# ---------------------------------------------------------------------------
def get_preprocessed_data_loaders(
    dataset_name,
    train_transform=None,
    test_transform=None,
    batch_size=32,
    num_workers=0,
    seed=42,
    val_split=0.0,
    data_dir="../data",
):
    """Build train (and optional val) DataLoaders for a named dataset.

    Parameters
    ----------
    dataset_name : str
        Subdirectory name under ``data_dir`` (e.g. "Brain_AD").
    train_transform : callable or None
        If None, ``get_train_transform(augment=True)`` is used.
    test_transform : callable or None
        If None, ``get_test_transform()`` is used.
    batch_size : int
    num_workers : int
    seed : int
    val_split : float
        Fraction of the *training* set to hold out as validation (0.0 = no split).
    data_dir : str or Path
        Root folder containing per-dataset subdirectories.

    Returns
    -------
    train_loader : DataLoader
    test_loader  : DataLoader   (or ``val_loader`` if val_split > 0)
    """
    DATA_DIR = Path(data_dir)
    DATA_ROOT = DATA_DIR / dataset_name

    torch.manual_seed(seed)

    # --- Resolve transforms ---
    if train_transform is None:
        train_transform = get_train_transform(augment=True)
    if test_transform is None:
        test_transform = get_test_transform()

    # --- Build datasets ---
    # Note: the original dataset uses "test" as the large training portion
    # and "valid" as the held-out test/validation portion.
    train_dataset = MedicalADDataset(
        DATA_ROOT / "test",
        transform=train_transform,
    )
    test_dataset = MedicalADDataset(
        DATA_ROOT / "valid",
        transform=test_transform,
    )

    # --- Optional validation split from training data ---
    if val_split > 0.0 and val_split < 1.0:
        val_size = int(len(train_dataset) * val_split)
        train_size = len(train_dataset) - val_size
        generator = torch.Generator().manual_seed(seed)
        train_dataset, val_dataset = random_split(
            train_dataset, [train_size, val_size], generator=generator
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        )

    # --- DataLoaders ---
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    # --- Print summary ---
    print(f"Dataset: {dataset_name}")
    print(f"  Train: {len(train_loader.dataset)} samples  |  "
          f"batches: {len(train_loader)}  |  batch_size: {batch_size}")
    print(f"  Test : {len(test_loader.dataset)} samples  |  "
          f"batches: {len(test_loader)}  |  batch_size: {batch_size}")
    if val_split > 0.0 and val_split < 1.0:
        print(f"  Val  : {len(val_loader.dataset)} samples  |  "
              f"batches: {len(val_loader)}  |  batch_size: {batch_size}")
        return train_loader, val_loader, test_loader

    return train_loader, test_loader


# def main():
      
#     DATA_DIR = Path("../data")
#     all_datasets = [d.name for d in DATA_DIR.iterdir() if d.is_dir()]


# ---------------------------------------------------------------------------
# Quick smoke-test entry point (run: python scripts/data_preprocess.py)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    DATA_DIR = Path("../data")
    all_datasets = sorted(
        [d.name for d in DATA_DIR.iterdir() if d.is_dir() and not d.name.startswith(".")]
    )

    # --- Pick the first valid dataset for the visualization demo ---
    demo_dataset_name = None
    for dataset_name in all_datasets:
        print("=" * 70)
        print(f"Processing dataset: {dataset_name}")
        print("-" * 70)
        try:
            train_loader, test_loader = get_preprocessed_data_loaders(
                dataset_name, batch_size=32, num_workers=0, seed=42
            )

            # --- Inspect one batch ---
            images, labels = next(iter(train_loader))
            print(f"  Batch image shape : {tuple(images.shape)}")
            print(f"  Batch label shape : {tuple(labels.shape)}")
            print(f"  Label distribution: {Counter(labels.tolist())}")

            # --- Dataset-level class distribution ---
            if hasattr(train_loader.dataset, "get_labels"):
                train_labels = train_loader.dataset.get_labels()
                print(f"  Train class dist  : {Counter(train_labels)}")
            if hasattr(test_loader.dataset, "get_labels"):
                test_labels = test_loader.dataset.get_labels()
                print(f"  Test  class dist  : {Counter(test_labels)}")

            # Remember the first successful dataset for viz demo
            if demo_dataset_name is None:
                demo_dataset_name = dataset_name

        except Exception as e:
            print(f"  ERROR processing {dataset_name}: {e}")
            continue

    # -----------------------------------------------------------------------
    # Show 2 random images with their labels from the demo dataset
    # -----------------------------------------------------------------------
    if demo_dataset_name is not None:
        print("\n" + "=" * 70)
        print(f"Displaying 2 random samples from: {demo_dataset_name}")
        print("-" * 70)

        # Build a dataset WITHOUT normalization so we can display actual pixel values
        viz_transform = T.Compose([
            T.Resize((IMG_SIZE, IMG_SIZE)),
            T.ToTensor(),
        ])
        viz_dataset = MedicalADDataset(
            DATA_DIR / demo_dataset_name / "test",
            transform=viz_transform,
        )

        # Pick 2 random indices
        idx1, idx2 = random.sample(range(len(viz_dataset)), 2)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        class_names = {0: "Normal", 1: "Anomaly"}

        for ax, idx in zip(axes, [idx1, idx2]):
            img_tensor, label = viz_dataset[idx]

            # Convert C×H×W → H×W×C for matplotlib
            img_np = img_tensor.permute(1, 2, 0).numpy()

            # Clamp to valid range (should already be [0,1] from ToTensor)
            img_np = np.clip(img_np, 0.0, 1.0)

            ax.imshow(img_np)
            ax.set_title(
                f"Label: {label} ({class_names.get(label, 'Unknown')})",
                fontsize=14, fontweight="bold",
                color="green" if label == 0 else "red",
            )
            ax.axis("off")

        plt.suptitle(
            f"{demo_dataset_name} — Random Samples",
            fontsize=16, fontweight="bold", y=1.02,
        )
        plt.tight_layout()
        plt.show()
    else:
        print("\nNo valid dataset available for visualization.")
