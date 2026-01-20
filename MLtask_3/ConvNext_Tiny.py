# ConvNeXt-Tiny 3-Fold 训练脚本（更稳：tempered sampler + AMP + OneCycleLR + weight_decay）
import os, random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms, models
from sklearn.model_selection import StratifiedKFold
from PIL import Image
from tqdm import tqdm

# ========== Config ==========
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TRAIN_DIR = r"/kaggle/input/task-3/fer_data/fer_data/train"
OUT_DIR   = r"/kaggle/working/"
os.makedirs(OUT_DIR, exist_ok=True)

CLASS_NAMES = ["Angry", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
NUM_CLASSES = len(CLASS_NAMES)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

IMAGE_SIZE  = 192
BATCH_SIZE  = 64
NUM_WORKERS = 2
N_FOLDS     = 3

EPOCHS   = 30
PATIENCE = 7

LR_MAX      = 1e-3   # OneCycle 的 max_lr（ConvNeXt 通常比 2e-4 更吃得动）
WEIGHT_DECAY = 1e-4
LABEL_SMOOTH = 0.05
SAMPLER_ALPHA = 0.5  # tempered sampler：0.5 最稳

GRAD_CLIP = 1.0
USE_AMP = True

# ========== Transform ==========
def get_train_transform():
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.95, 1.05)),
        transforms.RandomApply([transforms.RandomAutocontrast()], p=0.15),
        transforms.RandomApply([transforms.RandomEqualize()], p=0.10),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

def get_val_transform():
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

class ImageEmotionDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    def __len__(self):
        return len(self.image_paths)
    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        x = self.transform(img)
        y = int(self.labels[idx])
        return x, y

# ========== Loss ==========
class LabelSmoothingCE(nn.Module):
    def __init__(self, smoothing=0.05):
        super().__init__()
        self.smoothing = smoothing
    def forward(self, pred, target):
        confidence = 1.0 - self.smoothing
        logprobs = F.log_softmax(pred, dim=-1)
        nll = -logprobs.gather(dim=-1, index=target.unsqueeze(1)).squeeze(1)
        smooth = -logprobs.mean(dim=-1)
        return (confidence * nll + self.smoothing * smooth).mean()

# ========== Model ==========
class ConvNeXtTinyEmotion(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, dropout=0.2):
        super().__init__()
        m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        in_features = m.classifier[2].in_features
        # 显式加入 Dropout（你之前参数才真正生效）
        m.classifier[2] = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes)
        )
        self.model = m
    def forward(self, x):
        return self.model(x)

# ========== Utils ==========
def build_paths_and_labels(train_dir):
    image_paths, labels = [], []
    for idx, cname in enumerate(CLASS_NAMES):
        cdir = os.path.join(train_dir, cname)
        files = [f for f in os.listdir(cdir) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
        for f in files:
            image_paths.append(os.path.join(cdir, f))
            labels.append(idx)
    return image_paths, np.array(labels, dtype=np.int64)

@torch.inference_mode()
def eval_acc(model, loader):
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)
        logits = model(x)
        pred = logits.argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return correct / total

def train_one_fold(fold, train_idx, val_idx, image_paths, labels):
    print(f"\n===== Fold {fold+1} =====")

    train_paths = [image_paths[i] for i in train_idx]
    val_paths   = [image_paths[i] for i in val_idx]
    y_train     = labels[train_idx]
    y_val       = labels[val_idx]

    train_ds = ImageEmotionDataset(train_paths, y_train, transform=get_train_transform())
    val_ds   = ImageEmotionDataset(val_paths,   y_val,   transform=get_val_transform())

    # ----- tempered sampler -----
    counts = np.bincount(y_train, minlength=NUM_CLASSES)
    inv = 1.0 / np.maximum(counts, 1)
    class_w = inv ** SAMPLER_ALPHA
    sample_w = class_w[y_train]
    sampler = WeightedRandomSampler(sample_w, len(sample_w), replacement=True)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, sampler=sampler,
        num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True
    )

    model = ConvNeXtTinyEmotion(dropout=0.2).to(DEVICE)
    criterion = LabelSmoothingCE(LABEL_SMOOTH)

    optimizer = optim.AdamW(model.parameters(), lr=LR_MAX, weight_decay=WEIGHT_DECAY)

    # OneCycleLR（更稳更容易冲上限）
    steps_per_epoch = len(train_loader)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=LR_MAX,
        epochs=EPOCHS,
        steps_per_epoch=steps_per_epoch,
        pct_start=0.2,
        anneal_strategy="cos",
        div_factor=25,
        final_div_factor=1e4,
        three_phase=True
    )

    scaler = torch.cuda.amp.GradScaler(enabled=(USE_AMP and DEVICE.type == "cuda"))

    best_acc = 0.0
    best_state = None
    bad = 0

    for epoch in range(EPOCHS):
        model.train()
        total_loss, total_n = 0.0, 0

        pbar = tqdm(train_loader, desc=f"Fold{fold+1} Train E{epoch+1}", ncols=100)
        for x, y in pbar:
            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16,
                                enabled=(USE_AMP and DEVICE.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += loss.item() * x.size(0)
            total_n += x.size(0)
            pbar.set_postfix(loss=total_loss/max(total_n,1), lr=optimizer.param_groups[0]["lr"])

        val_acc = eval_acc(model, val_loader)
        print(f"Epoch {epoch+1}: val_acc={val_acc*100:.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {
                "model_state_dict": model.state_dict(),
                "best_acc": float(best_acc),
                "epoch": epoch + 1
            }
            bad = 0
        else:
            bad += 1
            if bad >= PATIENCE:
                print("Early stopping!")
                break

    ckpt_path = os.path.join(OUT_DIR, f"best_model_fold{fold+1}_convnext_tiny.pth")
    torch.save(best_state, ckpt_path)
    print(f"Fold {fold+1} best_acc: {best_acc*100:.2f}%  saved: {ckpt_path}")

if __name__ == "__main__":
    image_paths, labels = build_paths_and_labels(TRAIN_DIR)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for fold, (train_idx, val_idx) in enumerate(skf.split(image_paths, labels)):
        train_one_fold(fold, train_idx, val_idx, image_paths, labels)