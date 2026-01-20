import os
import json
import random
import numpy as np
from tqdm import tqdm
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, datasets, models
import torchvision.transforms.functional as TF
from sklearn.model_selection import StratifiedKFold
from torch.cuda.amp import autocast, GradScaler

# ===================== Config =====================
BASE = r"E:\MLtask_2"
TRAIN_DIR = os.path.join(BASE, r"neu-plant-seedling-classification-num2-2025\dataset-for-task2\train")
TEST_DIR = os.path.join(BASE, r"neu-plant-seedling-classification-num2-2025\dataset-for-task2\test")
OUT_DIR = os.path.join(BASE, "output_task2_effnet_b1_v1")
os.makedirs(OUT_DIR, exist_ok=True)
SUBMISSION = os.path.join(OUT_DIR, "submission-effnet-b1-v1.csv")
LOG_PATH = os.path.join(OUT_DIR, "training_log_b1_v1.json")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===================== Hyperparams =====================
IMG_SIZE = 320
BATCH_SIZE = 24
PHASE1_EPOCHS = 8   # freeze backbone
PHASE2_EPOCHS = 24  # unfreeze backbone
BASE_LR = 1.2e-4
WEIGHT_DECAY = 6e-5
LABEL_SMOOTHING = 0.06
N_SPLITS = 5
CLASS_NAMES = []
NUM_WORKERS = 0


def banner(text):
    bar = "=" * 60
    print(f"\n{bar}\n{text}\n{bar}")


def log_phase(prefix, epoch, total, train_loss, train_acc, val_loss, val_acc):
    print(f"{prefix} Epoch {epoch}/{total} | train_loss: {train_loss:.4f} | train_acc: {train_acc:.4f} | val_loss: {val_loss:.4f} | val_acc: {val_acc:.4f}")

# ===================== Utils =====================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=1.5, reduction="mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce = F.cross_entropy(inputs, targets, reduction="none", weight=self.alpha, label_smoothing=LABEL_SMOOTHING)
        p = torch.exp(-ce)
        loss = (1 - p) ** self.gamma * ce
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss

class GreenChannelSegmentation:
    def __init__(self, threshold=0.35):
        self.threshold = threshold

    def __call__(self, img):
        arr = np.array(img)
        if arr.ndim < 3:
            return img
        r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
        green_index = (g - (r + b) / 2.0 + 255) / 510.0
        mask = (green_index > self.threshold).astype(np.float32)
        if mask.sum() > 0:
            try:
                from scipy import ndimage
                mask = ndimage.binary_dilation(mask, iterations=2).astype(np.float32)
                mask = ndimage.binary_erosion(mask, iterations=1).astype(np.float32)
            except Exception:
                pass
        arr = arr.astype(np.float32) / 255.0
        mask3 = np.stack([mask, mask, mask], axis=-1)
        arr = arr * (mask3 + 0.3 * (1 - mask3))
        arr = np.clip(arr * 255, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

def compute_class_weights(samples, num_classes):
    counts = np.zeros(num_classes)
    for _, y in samples:
        counts[y] += 1
    weights = counts.sum() / (num_classes * counts)
    weights = weights / weights.sum()
    return torch.tensor(weights, dtype=torch.float32, device=device)

def mixup_data(x, y, alpha=0.1, p=0.15):
    if random.random() > p or alpha <= 0:
        return x, y, None, 1.0
    lam = np.random.beta(alpha, alpha)
    index = torch.randperm(x.size(0)).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    return mixed_x, y, y[index], lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

# ===================== Transforms =====================
segmentation = GreenChannelSegmentation(threshold=0.35)

class ApplySegmentation:
    def __init__(self, seg):
        self.seg = seg

    def __call__(self, img):
        return self.seg(img)

def get_train_transform():
    return transforms.Compose([
        ApplySegmentation(segmentation),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(4),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


class PlantDataset(Dataset):
    def __init__(self, samples, classes, transform):
        self.samples = samples
        self.classes = classes
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label

# ===================== Model =====================

def build_model(num_classes):
    try:
        model = models.efficientnet_b1(weights=models.EfficientNet_B1_Weights.IMAGENET1K_V1)
        print("Loaded ImageNet weights")
    except Exception as e:
        print("Warning: preload failed", e)
        model = models.efficientnet_b1(weights=None)
    in_f = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_f, 256),
        nn.BatchNorm1d(256),
        nn.SiLU(),
        nn.Dropout(0.2),
        nn.Linear(256, num_classes)
    )
    return model

# ===================== TTA =====================

def tta_views(img_tensor):
    views = [img_tensor]
    views.append(TF.hflip(img_tensor))
    small = TF.affine(img_tensor, 0, (0, 0), 0.9, 0)
    views.append(small)
    views.append(TF.hflip(small))
    large = TF.affine(img_tensor, 0, (0, 0), 1.1, 0)
    views.append(large)
    views.append(TF.hflip(large))
    views.append(TF.rotate(img_tensor, 4))
    views.append(TF.rotate(img_tensor, -4))
    crop = TF.center_crop(img_tensor, (int(IMG_SIZE * 0.9), int(IMG_SIZE * 0.9)))
    crop = TF.resize(crop, [IMG_SIZE, IMG_SIZE])
    views.append(crop)
    return views

# ===================== Training =====================

def train_one_epoch(model, loader, optimizer, scaler, criterion, epoch, total_epochs):
    model.train()
    running_loss = 0
    correct = 0
    total = 0
    for imgs, labels in tqdm(loader, desc=f"Train {epoch+1}/{total_epochs}", leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        imgs, y_a, y_b, lam = mixup_data(imgs, labels, alpha=0.1, p=0.15)

        optimizer.zero_grad()
        with autocast():
            outputs = model(imgs)
            if y_b is None:
                loss = criterion(outputs, y_a)
            else:
                loss = mixup_criterion(criterion, outputs, y_a, y_b, lam)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * imgs.size(0)
        preds = outputs.argmax(dim=1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)
    return running_loss / total, correct / total

def validate(model, loader, criterion):
    model.eval()
    loss_total = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss_total += loss.item() * imgs.size(0)
            preds = outputs.argmax(dim=1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)
    return loss_total / total, correct / total

def run_fold(fold, train_idx, val_idx, samples, classes, class_weights):
    banner(f"Fold {fold+1} / {N_SPLITS}")
    train_samples = [samples[i] for i in train_idx]
    val_samples = [samples[i] for i in val_idx]

    train_ds = PlantDataset(train_samples, classes, get_train_transform())
    val_ds = PlantDataset(val_samples, classes, val_transform)

    model = build_model(num_classes=len(classes)).to(device)
    criterion = FocalLoss(alpha=class_weights).to(device)
    scaler = GradScaler()

    # Phase 1: 冻结 backbone
    for name, p in model.named_parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=BASE_LR, weight_decay=WEIGHT_DECAY)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    best_acc = 0
    history = []

    for epoch in range(PHASE1_EPOCHS):
        loss_tr, acc_tr = train_one_epoch(model, train_loader, optimizer, scaler, criterion, epoch, PHASE1_EPOCHS)
        loss_val, acc_val = validate(model, val_loader, criterion)
        history.append({"phase": 1, "epoch": epoch+1, "train_acc": acc_tr, "val_acc": acc_val, "train_loss": loss_tr, "val_loss": loss_val})
        log_phase("P1", epoch+1, PHASE1_EPOCHS, loss_tr, acc_tr, loss_val, acc_val)
        if acc_val > best_acc:
            best_acc = acc_val
            torch.save(model.state_dict(), os.path.join(OUT_DIR, f"best_fold{fold+1}.pth"))

    # Phase 2: 解冻 backbone
    for p in model.parameters():
        p.requires_grad = True
    optimizer = optim.AdamW(model.parameters(), lr=BASE_LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=BASE_LR * 3, epochs=PHASE2_EPOCHS, steps_per_epoch=len(train_loader))

    for epoch in range(PHASE2_EPOCHS):
        loss_tr, acc_tr = train_one_epoch(model, train_loader, optimizer, scaler, criterion, epoch, PHASE2_EPOCHS)
        scheduler.step()
        loss_val, acc_val = validate(model, val_loader, criterion)
        history.append({"phase": 2, "epoch": epoch+1, "train_acc": acc_tr, "val_acc": acc_val, "train_loss": loss_tr, "val_loss": loss_val})
        log_phase("P2", epoch+1, PHASE2_EPOCHS, loss_tr, acc_tr, loss_val, acc_val)
        if acc_val > best_acc:
            best_acc = acc_val
            torch.save(model.state_dict(), os.path.join(OUT_DIR, f"best_fold{fold+1}.pth"))

    return history, best_acc

# ===================== Inference =====================
class TestDataset(torch.utils.data.Dataset):
    def __init__(self, test_dir, transform):
        self.transform = transform
        self.files = [f for f in os.listdir(test_dir) if f.endswith('.png')]
        self.paths = [os.path.join(test_dir, f) for f in self.files]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img), self.files[idx]

def predict_tta(model, loader):
    model.eval()
    preds = []
    names = []
    with torch.no_grad():
        for imgs, fnames in tqdm(loader, desc="Infer", leave=False):
            imgs = imgs.to(device)
            # imgs shape: (B, C, H, W)
            batch_preds = torch.zeros((imgs.size(0), len(CLASS_NAMES)), device=device)
            for b in range(imgs.size(0)):
                views = tta_views(imgs[b])
                view_preds = []
                for v in views:
                    v = v.unsqueeze(0).to(device)
                    logits = model(v)
                    view_preds.append(F.softmax(logits, dim=1))
                view_preds = torch.stack(view_preds, dim=0).mean(dim=0)
                batch_preds[b] = view_preds
            preds.append(batch_preds)
            names.extend(fnames)
    preds = torch.cat(preds, dim=0)
    return preds, names

# ===================== Main =====================
if __name__ == "__main__":
    set_seed(SEED)
    banner("EfficientNet-B1 v1 (Conservative Aug)")
    print(f"Device: {device}")
    print(f"IMG_SIZE={IMG_SIZE} | BATCH_SIZE={BATCH_SIZE} | Folds={N_SPLITS} | num_workers={NUM_WORKERS}")
    base_dataset = datasets.ImageFolder(root=TRAIN_DIR)
    samples = base_dataset.samples
    CLASS_NAMES = base_dataset.classes
    print("Classes:", CLASS_NAMES)

    # Stratified K-Fold
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    targets = [s[1] for s in samples]

    all_history = []
    fold_best = []
    class_weights = compute_class_weights(samples, num_classes=len(CLASS_NAMES))

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(targets)), targets)):
        history, best_acc = run_fold(fold, train_idx, val_idx, samples, CLASS_NAMES, class_weights)
        all_history.extend(history)
        fold_best.append(best_acc)

    with open(LOG_PATH, "w", encoding="utf-8") as f:
        json.dump({"history": all_history, "fold_best": fold_best}, f, ensure_ascii=False, indent=2)

    # Inference using best fold model (average logits)
    test_ds = TestDataset(TEST_DIR, val_transform)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    logits_accum = torch.zeros((len(test_ds), len(CLASS_NAMES)), device=device)
    names_ref = None
    used_folds = 0
    for fold in range(N_SPLITS):
        weight_path = os.path.join(OUT_DIR, f"best_fold{fold+1}.pth")
        if not os.path.exists(weight_path):
            continue
        model = build_model(num_classes=len(CLASS_NAMES)).to(device)
        model.load_state_dict(torch.load(weight_path, map_location=device))
        preds, names = predict_tta(model, test_loader)
        logits_accum += preds
        used_folds += 1
        if names_ref is None:
            names_ref = names

    denom = max(1, used_folds)
    probs = logits_accum / denom
    pred_labels = probs.argmax(dim=1).cpu().numpy()

    if names_ref is None:
        names_ref = test_ds.files
    submission = {name: CLASS_NAMES[label] for name, label in zip(names_ref, pred_labels)}
    with open(SUBMISSION, "w", encoding="utf-8") as f:
        f.write("file,species\n")
        for name, label in submission.items():
            f.write(f"{name},{label}\n")

    print(f"Saved submission to {SUBMISSION}")
    print("Fold best accuracies:", fold_best)
