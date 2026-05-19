"""
X-Ray Model Trainer — DenseNet-121 on NIH ChestX-ray14
========================================================
Usage:
    python xray_model_trainer.py

Requirements:
    pip install torch torchvision pandas scikit-learn tqdm Pillow

Dataset:
    Place NIH dataset at:
        data/nih_xray/images/            (all 112,120 PNG files)
        data/nih_xray/Data_Entry_2017.csv

Output:
    checkpoints/xray_densenet121.pth

Expected accuracy: 75-85% (medical X-ray multi-label is hard)
Training time:     2-4 hours on GPU, 8-12 hours on CPU
"""

import os
import sys
import time
import pandas as pd
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    import torchvision.models as models
    import torchvision.transforms as T
except ImportError:
    print("ERROR: PyTorch not found. Install with:")
    print("  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu")
    sys.exit(1)

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

# ── CONFIG ────────────────────────────────────────────────────────────────────
DATA_CSV   = os.path.join("data", "nih_xray", "Data_Entry_2017.csv")
IMAGE_DIR  = os.path.join("data", "nih_xray", "images")
CKPT_DIR   = "checkpoints"
CKPT_PATH  = os.path.join(CKPT_DIR, "xray_densenet121.pth")

BATCH_SIZE = 32
NUM_EPOCHS = 10
LR         = 1e-4
IMAGE_SIZE = 224
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

# NIH label → our 5-class mapping
LABEL_MAP = {
    "Pneumonia":          "pneumonia",
    "Consolidation":      "pneumonia",
    "Infiltration":       "pneumonia",
    "Effusion":           "pneumonia",
    "Emphysema":          "copd",
    "Pleural_Thickening": "copd",
    "Fibrosis":           "tuberculosis",
    "No Finding":         "normal",
}
OUR_CLASSES = ["pneumonia", "copd", "tuberculosis", "normal", "other"]
CLASS2IDX   = {c: i for i, c in enumerate(OUR_CLASSES)}


# ── DATASET ───────────────────────────────────────────────────────────────────
class ChestXrayDataset(Dataset):
    def __init__(self, df, image_dir, transform=None):
        self.df        = df.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row      = self.df.iloc[idx]
        img_path = os.path.join(self.image_dir, row["Image Index"])
        img      = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        label = CLASS2IDX[row["our_class"]]
        return img, label


def map_nih_labels(finding_labels_str):
    """Map NIH pipe-separated labels to our 5-class system."""
    labels = finding_labels_str.split("|")
    for lbl in labels:
        mapped = LABEL_MAP.get(lbl.strip())
        if mapped:
            return mapped
    return "other"


# ── TRAINING LOOP ─────────────────────────────────────────────────────────────
def train():
    os.makedirs(CKPT_DIR, exist_ok=True)

    if not os.path.exists(DATA_CSV):
        print(f"ERROR: Dataset not found at {DATA_CSV}")
        print("Please download NIH ChestX-ray14 dataset first.")
        print("See README.md for instructions.")
        sys.exit(1)

    # ── Load & map labels ──────────────────────────────────────────────────────
    print("Loading CSV...")
    df = pd.read_csv(DATA_CSV)
    df["our_class"] = df["Finding Labels"].apply(map_nih_labels)

    # Verify images exist
    df = df[df["Image Index"].apply(lambda f: os.path.exists(os.path.join(IMAGE_DIR, f)))]
    print(f"Valid images found: {len(df)}")
    print("Class distribution:\n", df["our_class"].value_counts())

    # ── Train/Val split ────────────────────────────────────────────────────────
    train_df, val_df = train_test_split(
        df, test_size=0.15, random_state=42, stratify=df["our_class"]
    )

    train_tf = T.Compose([
        T.Resize(256), T.RandomCrop(224),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tf = T.Compose([
        T.Resize(256), T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_loader = DataLoader(
        ChestXrayDataset(train_df, IMAGE_DIR, train_tf),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True
    )
    val_loader = DataLoader(
        ChestXrayDataset(val_df, IMAGE_DIR, val_tf),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=2
    )

    # ── Model ──────────────────────────────────────────────────────────────────
    print(f"Using device: {DEVICE}")
    model = models.densenet121(pretrained=True)
    model.classifier = nn.Linear(model.classifier.in_features, len(OUR_CLASSES))
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

    best_val_acc = 0.0
    best_epoch   = 0

    for epoch in range(1, NUM_EPOCHS + 1):
        # ── Train ──────────────────────────────────────────────────────────────
        model.train()
        total_loss, correct, total = 0, 0, 0
        for imgs, labels in tqdm(train_loader, desc=f"[Epoch {epoch}/{NUM_EPOCHS}] Train"):
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total   += labels.size(0)

        train_acc = 100. * correct / total
        avg_loss  = total_loss / total

        # ── Validate ───────────────────────────────────────────────────────────
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for imgs, labels in tqdm(val_loader, desc=f"[Epoch {epoch}/{NUM_EPOCHS}] Val  "):
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                outputs = model(imgs)
                _, predicted = outputs.max(1)
                val_correct += predicted.eq(labels).sum().item()
                val_total   += labels.size(0)

        val_acc = 100. * val_correct / val_total
        scheduler.step()

        print(f"Epoch {epoch}: Loss={avg_loss:.4f} | Train={train_acc:.2f}% | Val={val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch   = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_acc": val_acc,
                "classes": OUR_CLASSES,
            }, CKPT_PATH)
            print(f"  ✅ Best model saved → {CKPT_PATH}")

    print(f"\nTraining complete! Best val accuracy: {best_val_acc:.2f}% at epoch {best_epoch}")
    print(f"Model saved to: {CKPT_PATH}")


if __name__ == "__main__":
    train()
