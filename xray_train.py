"""
HealthAI — NIH ChestX-ray14 Model Trainer
==========================================
Reference : starter-nih-chest-x-rays Kaggle notebook
Model     : DenseNet-121 (CheXNet architecture, Stanford 2017)
Dataset   : NIH ChestX-ray14 — 112,121 images, 14 disease labels
            Data_Entry_2017.csv + images_001..images_012 folders

EXPECTED FOLDER STRUCTURE (from notebook os.listdir output):
  data/nih_xray/
    ├── Data_Entry_2017.csv        ← 112,121 rows, Finding Labels column
    ├── BBox_List_2017.csv         ← bounding boxes (not used for training)
    ├── train_val_list.txt         ← official train split
    ├── test_list.txt              ← official test split
    ├── images_001/images/*.png
    ├── images_002/images/*.png
    ├── ...
    └── images_012/images/*.png

NIH 14 Labels → Healthfy Disease Mapping:
  Pneumonia, Consolidation, Infiltration,
  Effusion, Atelectasis               → pneumonia
  Emphysema, Pleural_Thickening       → copd
  Fibrosis                            → tuberculosis
  Mass, Nodule                        → lung_lesion
  Pneumothorax                        → pneumothorax
  Cardiomegaly                        → cardiomegaly
  Edema, Hernia                       → other
  No Finding                          → normal

OUTPUT:
  checkpoints/xray_densenet121.pth
  checkpoints/xray_metadata.json
  outputs/xray_confusion_matrix.png
  outputs/xray_training_curves.png

RUN:
  python xray_train.py
"""

import os, json, time, warnings
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T
import torchvision.models as models
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

warnings.filterwarnings("ignore")

# ── PATHS ─────────────────────────────────────────────────────────────────────
BASE     = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data", "nih_xray")
CKPT_DIR = os.path.join(BASE, "checkpoints")
OUT_DIR  = os.path.join(BASE, "outputs")
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(OUT_DIR,  exist_ok=True)

MODEL_PATH = os.path.join(CKPT_DIR, "xray_densenet121.pth")
META_PATH  = os.path.join(CKPT_DIR, "xray_metadata.json")

# ── CONFIG ────────────────────────────────────────────────────────────────────
IMG_SIZE      = 224
BATCH_SIZE    = 32
PHASE1_EPOCHS = 5       # train head only — backbone frozen
PHASE2_EPOCHS = 10      # full fine-tune
LR_P1         = 1e-3
LR_P2         = 1e-4
MAX_PER_CLASS = 12000   # cap to balance classes
NUM_WORKERS   = 4
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── DISEASE MAPPING ───────────────────────────────────────────────────────────
# Maps NIH labels (from Data_Entry_2017.csv Finding Labels column)
# to Healthfy disease classes — matches notebook output exactly

CLASSES = [
    "pneumonia",     # Pneumonia + Consolidation + Infiltration + Effusion + Atelectasis
    "copd",          # Emphysema + Pleural_Thickening
    "tuberculosis",  # Fibrosis
    "lung_lesion",   # Mass + Nodule
    "pneumothorax",  # Pneumothorax
    "cardiomegaly",  # Cardiomegaly
    "other",         # Edema + Hernia
    "normal",        # No Finding
]

CLASS_TO_IDX  = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS  = {i: c for c, i in CLASS_TO_IDX.items()}

DISPLAY_NAMES = {
    "pneumonia"    : "Pneumonia / Lung Infection",
    "copd"         : "COPD / Emphysema",
    "tuberculosis" : "Tuberculosis Pattern",
    "lung_lesion"  : "Lung Mass / Nodule",
    "pneumothorax" : "Pneumothorax",
    "cardiomegaly" : "Cardiomegaly",
    "other"        : "Other Finding",
    "normal"       : "Normal Chest X-Ray",
}

# Priority-based mapping: higher number wins when multiple NIH labels present
NIH_PRIORITY = [
    ("Pneumonia",          "pneumonia",    10),
    ("Consolidation",      "pneumonia",     9),
    ("Infiltration",       "pneumonia",     8),
    ("Effusion",           "pneumonia",     7),
    ("Atelectasis",        "pneumonia",     5),
    ("Emphysema",          "copd",         10),
    ("Pleural_Thickening", "copd",          8),
    ("Fibrosis",           "tuberculosis", 10),
    ("Mass",               "lung_lesion",   9),
    ("Nodule",             "lung_lesion",   8),
    ("Pneumothorax",       "pneumothorax", 10),
    ("Cardiomegaly",       "cardiomegaly", 10),
    ("Edema",              "other",         6),
    ("Hernia",             "other",         5),
    ("No Finding",         "normal",       10),
]


def map_finding_labels(finding_labels: str) -> str:
    """
    Converts NIH pipe-separated findings to single Healthfy class.
    E.g. 'Cardiomegaly|Emphysema' → 'copd' (Emphysema has higher priority)
    Matches Data_Entry_2017.csv Finding Labels format exactly.
    """
    findings = [f.strip() for f in str(finding_labels).split("|")]
    best_cls, best_pri = "other", 0
    for nih_lbl, cls, priority in NIH_PRIORITY:
        for f in findings:
            if nih_lbl in f and priority > best_pri:
                best_cls, best_pri = cls, priority
    return best_cls


# ── IMAGE INDEX ───────────────────────────────────────────────────────────────
def build_image_index(data_dir: str) -> dict:
    """
    Scans images_001/images/ through images_012/images/ folders
    (exactly as shown in notebook os.listdir output).
    Returns dict: filename → full_path
    """
    index = {}
    found_folders = 0
    for entry in sorted(os.listdir(data_dir)):
        if not entry.startswith("images_"):
            continue
        # Try both images_XXX/images/ and images_XXX/ structures
        for sub in [os.path.join(data_dir, entry, "images"),
                    os.path.join(data_dir, entry)]:
            if os.path.isdir(sub):
                for fname in os.listdir(sub):
                    if fname.lower().endswith(".png"):
                        index[fname] = os.path.join(sub, fname)
                found_folders += 1
                break
    print(f"    Scanned {found_folders} image folders → {len(index):,} images")
    return index


# ── DATASET ───────────────────────────────────────────────────────────────────
class NIHXrayDataset(Dataset):
    def __init__(self, df, img_index: dict, transform):
        self.df        = df.reset_index(drop=True)
        self.img_index = img_index
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        fname = row["Image Index"]
        label = CLASS_TO_IDX[row["healthfy_class"]]
        path  = self.img_index.get(fname)
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), 128)
        return self.transform(img), label, fname


# ── TRANSFORMS ────────────────────────────────────────────────────────────────
# Standard ImageNet normalisation (DenseNet-121 was pretrained on ImageNet)
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

train_tfm = T.Compose([
    T.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    T.RandomCrop(IMG_SIZE),
    T.RandomHorizontalFlip(0.5),
    T.RandomRotation(10),
    T.ColorJitter(brightness=0.2, contrast=0.2),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])

val_tfm = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])


# ── MODEL ─────────────────────────────────────────────────────────────────────
def build_densenet121(num_classes: int, freeze_backbone: bool = True) -> nn.Module:
    """
    DenseNet-121 pretrained on ImageNet.
    Replaces final classifier with disease-specific head.
    Architecture: CheXNet (Rajpurkar et al., Stanford 2017)
    """
    net = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
    if freeze_backbone:
        for p in net.parameters():
            p.requires_grad = False
    # Replace 1000-class ImageNet head with our custom head
    in_features = net.classifier.in_features  # 1024 for DenseNet-121
    net.classifier = nn.Sequential(
        nn.Linear(in_features, 512),
        nn.BatchNorm1d(512),
        nn.ReLU(inplace=True),
        nn.Dropout(0.4),
        nn.Linear(512, num_classes),
    )
    return net


# ── TRAINING LOOP ─────────────────────────────────────────────────────────────
def run_epoch(model, loader, optimizer, criterion, is_train: bool):
    model.train() if is_train else model.eval()
    total_loss = correct = total = 0
    all_preds, all_labels = [], []

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for imgs, labels, _ in tqdm(loader,
                                     desc="  TRAIN" if is_train else "  VAL  ",
                                     leave=False, ncols=72):
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            if is_train:
                optimizer.zero_grad()
            out  = model(imgs)
            loss = criterion(out, labels)
            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            preds = out.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += imgs.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return total_loss / total, correct / total, all_preds, all_labels


# ── MAIN ──────────────────────────────────────────────────────────────────────
def main():
    print(f"\n{'='*58}")
    print(f"  HealthAI X-Ray Trainer — NIH ChestX-ray14")
    print(f"  Device : {DEVICE}")
    print(f"{'='*58}\n")

    # ── 1. VALIDATE DATA DIR ──────────────────────────────────────────────────
    csv_path = os.path.join(DATA_DIR, "Data_Entry_2017.csv")
    if not os.path.exists(csv_path):
        print("ERROR: Data_Entry_2017.csv not found!")
        print("\nSETUP INSTRUCTIONS:")
        print("  1. Download: https://www.kaggle.com/datasets/nih-chest-xrays/data")
        print("  2. Extract everything to: data/nih_xray/")
        print("  3. Verify this structure:")
        print("       data/nih_xray/Data_Entry_2017.csv")
        print("       data/nih_xray/train_val_list.txt")
        print("       data/nih_xray/images_001/images/*.png")
        print("       data/nih_xray/images_002/images/*.png  ... images_012/")
        raise SystemExit(1)

    # ── 2. LOAD CSV (Data_Entry_2017.csv) ─────────────────────────────────────
    print("[1] Loading Data_Entry_2017.csv...")
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    print(f"    Total records : {len(df):,}")
    print(f"    Columns       : {list(df.columns)}")

    # Show raw label distribution (matches notebook output)
    from collections import Counter
    all_labels_flat = []
    for fl in df["Finding Labels"]:
        all_labels_flat.extend([x.strip() for x in str(fl).split("|")])
    print("\n    NIH label counts:")
    for lbl, cnt in sorted(Counter(all_labels_flat).items(), key=lambda x:-x[1]):
        print(f"      {lbl:<25} {cnt:>7,}")

    # ── 3. MAP TO HEALTHFY CLASSES ────────────────────────────────────────────
    df["healthfy_class"] = df["Finding Labels"].apply(map_finding_labels)
    print("\n    Healthfy class distribution:")
    print(df["healthfy_class"].value_counts().to_string())

    # ── 4. BUILD IMAGE INDEX ──────────────────────────────────────────────────
    print("\n[2] Scanning image folders (images_001 … images_012)...")
    img_index = build_image_index(DATA_DIR)

    df = df[df["Image Index"].isin(img_index)].reset_index(drop=True)
    print(f"    Matched images: {len(df):,}")

    # ── 5. SPLIT — use official NIH splits if available ───────────────────────
    tr_list = os.path.join(DATA_DIR, "train_val_list.txt")
    te_list = os.path.join(DATA_DIR, "test_list.txt")

    if os.path.exists(tr_list) and os.path.exists(te_list):
        print("\n[3] Using official NIH train/val/test split...")
        with open(tr_list) as f: train_files = set(f.read().splitlines())
        with open(te_list)  as f: test_files  = set(f.read().splitlines())

        train_val_df = df[df["Image Index"].isin(train_files)].copy()
        test_df      = df[df["Image Index"].isin(test_files)].copy()

        train_df, val_df = train_test_split(
            train_val_df, test_size=0.15, random_state=42,
            stratify=train_val_df["healthfy_class"])
    else:
        print("\n[3] Official splits not found — using 70/15/15 random split...")
        tr, tmp = train_test_split(df, test_size=0.30, random_state=42,
                                   stratify=df["healthfy_class"])
        val_df, test_df = train_test_split(tmp, test_size=0.50, random_state=42,
                                            stratify=tmp["healthfy_class"])
        train_df = tr

    # ── 6. BALANCE training set ───────────────────────────────────────────────
    print("\n[4] Balancing classes (cap at {:,} per class)...".format(MAX_PER_CLASS))
    train_df = (train_df
                .groupby("healthfy_class", group_keys=False)
                .apply(lambda x: x.sample(min(len(x), MAX_PER_CLASS), random_state=42))
                .reset_index(drop=True))

    print(f"    Train : {len(train_df):,}")
    print(f"    Val   : {len(val_df):,}")
    print(f"    Test  : {len(test_df):,}")
    print("\n    Balanced training distribution:")
    print(train_df["healthfy_class"].value_counts().to_string())

    # ── 7. DATALOADERS ────────────────────────────────────────────────────────
    train_ds = NIHXrayDataset(train_df, img_index, train_tfm)
    val_ds   = NIHXrayDataset(val_df,   img_index, val_tfm)
    test_ds  = NIHXrayDataset(test_df,  img_index, val_tfm)

    cls_counts     = train_df["healthfy_class"].value_counts()
    sample_weights = train_df["healthfy_class"].map(lambda c: 1.0 / cls_counts[c]).values
    sampler        = WeightedRandomSampler(
        torch.tensor(sample_weights, dtype=torch.float), len(train_ds), replacement=True)

    train_ld = DataLoader(train_ds, BATCH_SIZE, sampler=sampler,
                          num_workers=NUM_WORKERS, pin_memory=True)
    val_ld   = DataLoader(val_ds, BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    test_ld  = DataLoader(test_ds, BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    # ── 8. MODEL ──────────────────────────────────────────────────────────────
    print("\n[5] Building DenseNet-121 (CheXNet architecture)...")
    model = build_densenet121(len(CLASSES), freeze_backbone=True).to(DEVICE)

    total_p   = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"    Total params    : {total_p:,}")
    print(f"    Trainable now   : {trainable:,} (head only — Phase 1)")

    # Class-weighted CrossEntropy to handle imbalance
    cw = torch.tensor(
        [1.0 / cls_counts.get(c, 1) for c in CLASSES], dtype=torch.float).to(DEVICE)
    cw = cw / cw.sum() * len(CLASSES)
    criterion = nn.CrossEntropyLoss(weight=cw)

    history   = {"train_acc":[], "val_acc":[], "train_loss":[], "val_loss":[]}
    best_acc  = 0.0

    # ── PHASE 1: Warm up — head only ─────────────────────────────────────────
    print(f"\n[6] PHASE 1 — Training head only ({PHASE1_EPOCHS} epochs)...")
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR_P1)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)

    for ep in range(1, PHASE1_EPOCHS + 1):
        t0 = time.time()
        tl, ta, _, _ = run_epoch(model, train_ld, optimizer, criterion, True)
        vl, va, _, _ = run_epoch(model, val_ld,   optimizer, criterion, False)
        scheduler.step()
        history["train_acc"].append(ta); history["val_acc"].append(va)
        history["train_loss"].append(tl); history["val_loss"].append(vl)
        print(f"  P1 Ep {ep:02d}/{PHASE1_EPOCHS} | "
              f"Train {ta*100:.1f}% ({tl:.4f}) | "
              f"Val   {va*100:.1f}% ({vl:.4f}) | "
              f"{time.time()-t0:.0f}s")
        if va > best_acc:
            best_acc = va
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"         ✅ Best saved ({va*100:.2f}%)")

    # ── PHASE 2: Full fine-tune ───────────────────────────────────────────────
    print(f"\n[7] PHASE 2 — Full fine-tuning ({PHASE2_EPOCHS} epochs)...")
    for p in model.parameters():
        p.requires_grad = True
    trainable2 = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"    Trainable now: {trainable2:,} (all layers)")

    optimizer = optim.Adam(model.parameters(), lr=LR_P2, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=PHASE2_EPOCHS)

    for ep in range(1, PHASE2_EPOCHS + 1):
        t0 = time.time()
        tl, ta, _, _ = run_epoch(model, train_ld, optimizer, criterion, True)
        vl, va, _, _ = run_epoch(model, val_ld,   optimizer, criterion, False)
        scheduler.step()
        history["train_acc"].append(ta); history["val_acc"].append(va)
        history["train_loss"].append(tl); history["val_loss"].append(vl)
        print(f"  P2 Ep {ep:02d}/{PHASE2_EPOCHS} | "
              f"Train {ta*100:.1f}% ({tl:.4f}) | "
              f"Val   {va*100:.1f}% ({vl:.4f}) | "
              f"{time.time()-t0:.0f}s")
        if va > best_acc:
            best_acc = va
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"         ✅ Best saved ({va*100:.2f}%)")

    # ── 9. FINAL EVALUATION ───────────────────────────────────────────────────
    print("\n[8] Final evaluation on held-out test set...")
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    _, test_acc, preds, true_labels = run_epoch(model, test_ld, None, criterion, False)

    print(f"\n  ✅ Test Accuracy : {test_acc*100:.2f}%")
    print("\n  Per-class report:")
    print(classification_report(true_labels, preds,
                                 target_names=CLASSES, digits=4))

    # Confusion matrix
    cm = confusion_matrix(true_labels, preds)
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
    ax.set_title(f"HealthAI X-Ray — Test Accuracy: {test_acc*100:.2f}%", fontsize=13)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    plt.xticks(rotation=45, ha="right"); plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "xray_confusion_matrix.png"), dpi=150)
    plt.close()

    # Training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    epochs_range = range(1, len(history["train_acc"]) + 1)
    ax1.plot(epochs_range, history["train_acc"], label="Train")
    ax1.plot(epochs_range, history["val_acc"],   label="Val")
    ax1.axvline(PHASE1_EPOCHS, color="grey", linestyle="--", alpha=0.6, label="Phase boundary")
    ax1.set_title("Accuracy"); ax1.legend(); ax1.set_xlabel("Epoch")
    ax2.plot(epochs_range, history["train_loss"], label="Train")
    ax2.plot(epochs_range, history["val_loss"],   label="Val")
    ax2.axvline(PHASE1_EPOCHS, color="grey", linestyle="--", alpha=0.6)
    ax2.set_title("Loss"); ax2.legend(); ax2.set_xlabel("Epoch")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "xray_training_curves.png"), dpi=150)
    plt.close()

    # ── 10. SAVE METADATA ─────────────────────────────────────────────────────
    metadata = {
        "model"          : "DenseNet-121",
        "architecture"   : "CheXNet (Stanford 2017)",
        "dataset"        : "NIH ChestX-ray14",
        "img_size"       : IMG_SIZE,
        "num_classes"    : len(CLASSES),
        "classes"        : CLASSES,
        "class_to_idx"   : CLASS_TO_IDX,
        "idx_to_class"   : {str(k): v for k, v in IDX_TO_CLASS.items()},
        "display_names"  : DISPLAY_NAMES,
        "normalize_mean" : MEAN,
        "normalize_std"  : STD,
        "test_accuracy"  : round(float(test_acc), 4),
        "phase1_epochs"  : PHASE1_EPOCHS,
        "phase2_epochs"  : PHASE2_EPOCHS,
    }
    with open(META_PATH, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n  Model    → {MODEL_PATH}")
    print(f"  Metadata → {META_PATH}")
    print(f"  Plots    → {OUT_DIR}/")
    print(f"\n{'='*58}")
    print(f"  TRAINING COMPLETE")
    print(f"  Test Accuracy : {test_acc*100:.2f}%")
    print(f"  Best Val Acc  : {best_acc*100:.2f}%")
    print(f"{'='*58}\n")


if __name__ == "__main__":
    main()
