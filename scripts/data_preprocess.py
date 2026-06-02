import pandas as pd
import numpy as np
import re
import os
from pathlib import Path
from PIL import Image
import os
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
import torch
from torch.utils.data import DataLoader, random_split
from torchvision.datasets import ImageFolder
from torchvision import transforms as T
from collections import Counter


# Make images compatible with ImageNet pretrained models.
# Preserve medical information while reducing domain differences.
# This is essentially Domain-Incremental Continual Learning for Medical Anomaly Detection.


DATA_DIR = Path("../data")
all_datasets = [d.name for d in DATA_DIR.iterdir() if d.is_dir()]
# all_datasets=["Brain_AD"]


IMG_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 0
SEED = 42

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

torch.manual_seed(SEED)

train_transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.RandomHorizontalFlip(p=0.5),
    T.RandomRotation(10),
    T.ToTensor(),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

test_transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


class MedicalADDataset(Dataset):

    def __init__(self, root_dir, transform=None):

        self.root_dir = Path(root_dir)
        self.transform = transform

        self.samples = []

       # normal
        good_dir = self.root_dir / "good" / "img"

        for img_path in sorted(good_dir.glob("*")):

            if img_path.suffix.lower() in [
                ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"
            ]:
                self.samples.append(
                    (img_path, 0)
                )

       # abnormal
        bad_dir = self.root_dir / "Ungood" / "img"

        for img_path in sorted(bad_dir.glob("*")):

            if img_path.suffix.lower() in [
                ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"
            ]:
                self.samples.append(
                    (img_path, 1)
                )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        img_path, label = self.samples[idx]

        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label



for dataset_name in all_datasets:
    print(f"Processing dataset: {dataset_name}")
    print("_____________________________________________________________________________________")
    try:
        DATA_ROOT = DATA_DIR / dataset_name
        
        train_dataset = MedicalADDataset(
        DATA_ROOT / "test",
        transform=train_transform)

        test_dataset = MedicalADDataset(
        DATA_ROOT / "valid",
        transform=test_transform)
        
        # data loaders
        train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS
        )

        test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
        
        
    
        )
        
        train_labels = [label for _, label in train_dataset.samples]
        test_labels = [label for _, label in test_dataset.samples]


        print("TRAIN DISTRIBUTION")
        print(Counter(train_labels))


        print("TEST DISTRIBUTION")
        print(Counter(test_labels))


        print("TRAIN SIZE:", len(train_dataset))
        print("TEST SIZE :", len(test_dataset))
        
        image, label = train_dataset[0]

        print("Single Image Shape:", image.shape)
        print("Label:", label)

        images, labels = next(iter(train_loader))


        print("Batch Image Shape:", images.shape)
        print("Batch Label Shape:", labels.shape)
                    
            
        #Your dataset is anomaly-majority:
        print(Counter(train_labels))
        print(Counter(test_labels))
    except Exception as e:
        print(f"Error processing dataset {dataset_name}: {e}")
        continue
