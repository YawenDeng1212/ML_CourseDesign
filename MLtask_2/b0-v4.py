import os
import random
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image, ImageEnhance, ImageFilter

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms, datasets, models
import torchvision.transforms.functional as TF
from sklearn.model_selection import StratifiedKFold
from torch.cuda.amp import autocast, GradScaler

# ========== Configuration ==========

BASE = r"E:\MLtask_2"
TRAIN_DIR = os.path.join(BASE, r"neu-plant-seedling-classification-num2-2025\dataset-for-task2\train")
TEST_DIR = os.path.join(BASE, r"neu-plant-seedling-classification-num2-2025\dataset-for-task2\test")
OUT_DIR = os.path.join(BASE, "output_task2_effnet_b0_v4")
FOLD_DIR = os.path.join(OUT_DIR, "folds")
os.makedirs(FOLD_DIR, exist_ok=True)

SUBMISSION = os.path.join(OUT_DIR, "submission-effnet-b0-v4.csv")
LOG_PATH = os.path.join(OUT_DIR, "training_log_v4.json")

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {DEVICE}')
print('Model: EfficientNet-B0 v4 (CutMix + EMA + Attention + Segmentation)')

# ========== Hyperparameters ==========

IMG_SIZE = 256
BATCH_SIZE = 32
EPOCHS = 40
N_SPLITS = 5
BASE_LR = 1.5e-4
WEIGHT_DECAY = 1.45e-4
LABEL_SMOOTHING = 0.10
EARLY_STOP_PATIENCE = 7

PHASE1_EPOCHS = 8
PHASE2_EPOCHS = 25

# ========== Hierarchical Layer-wise Learning Rate Multipliers ==========

LAYER_LR_MULTIPLIERS = {
    'features.0-2': 0.05,
    'features.3-4': 0.1,
    'features.5': 0.3,
    'features.6-7': 1.0,
    'classifier': 2.0
}

def get_layer_lr(param_name, base_lr):
    if 'classifier' in param_name:
        return base_lr * LAYER_LR_MULTIPLIERS['classifier']
    elif 'features.6' in param_name or 'features.7' in param_name:
        return base_lr * LAYER_LR_MULTIPLIERS['features.6-7']
    elif 'features.5' in param_name:
        return base_lr * LAYER_LR_MULTIPLIERS['features.5']
    elif 'features.3' in param_name or 'features.4' in param_name:
        return base_lr * LAYER_LR_MULTIPLIERS['features.3-4']
    else:
        return base_lr * LAYER_LR_MULTIPLIERS['features.0-2']

def create_param_groups(model, base_lr, trainable_only=True):
    param_groups = {}
    for name, param in model.named_parameters():
        if trainable_only and not param.requires_grad:
            continue
        lr = get_layer_lr(name, base_lr)
        if lr not in param_groups:
            param_groups[lr] = {'params': [], 'lr': lr}
        param_groups[lr]['params'].append(param)
    return list(param_groups.values())

# ========== Channel SE Attention Block ==========

class ChannelSEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super(ChannelSEBlock, self).__init__()
        self.fc1 = nn.Linear(channels, max(channels // reduction, 4))
        self.fc2 = nn.Linear(max(channels // reduction, 4), channels)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        if len(x.shape) != 4:
            return x
        b, c, h, w = x.size()
        gap = F.adaptive_avg_pool2d(x, 1)
        gap = gap.view(b, c)
        fc = self.fc1(gap)
        fc = self.relu(fc)
        fc = self.fc2(fc)
        se = self.sigmoid(fc).view(b, c, 1, 1)
        return x * se

# ========== Linear SE Block ==========

class LinearSEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super(LinearSEBlock, self).__init__()
        self.fc1 = nn.Linear(channels, max(channels // reduction, 4))
        self.fc2 = nn.Linear(max(channels // reduction, 4), channels)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        fc = self.fc1(x)
        fc = self.relu(fc)
        fc = self.fc2(fc)
        se = self.sigmoid(fc)
        return x * se

# ========== Background Segmentation ==========

class GreenChannelSegmentation:
    def __init__(self, threshold=0.35):
        self.threshold = threshold
    
    def __call__(self, img):
        if isinstance(img, np.ndarray):
            img_np = img
        else:
            img_np = np.array(img)
        if len(img_np.shape) < 3:
            return img
        r, g, b = img_np[..., 0], img_np[..., 1], img_np[..., 2]
        green_index = (g - (r + b) / 2.0 + 255) / 510.0
        green_index = np.clip(green_index, 0, 1)
        mask = (green_index > self.threshold).astype(np.float32)
        try:
            from scipy import ndimage
            mask = ndimage.binary_dilation(mask, iterations=2).astype(np.float32)
            mask = ndimage.binary_erosion(mask, iterations=1).astype(np.float32)
        except Exception:
            pass
        img_np_float = img_np.astype(np.float32) / 255.0
        mask_3d = np.stack([mask, mask, mask], axis=-1)
        img_np_float = img_np_float * (mask_3d + 0.3 * (1 - mask_3d))
        img_np_float = np.clip(img_np_float * 255, 0, 255).astype(np.uint8)
        return Image.fromarray(img_np_float)

# ========== Focal Loss with Label Smoothing ==========

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha, label_smoothing=LABEL_SMOOTHING)
        p = torch.exp(-ce_loss)
        focal_loss = (1 - p) ** self.gamma * ce_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

# ========== PlantFeatureEnhancer ==========

class PlantFeatureEnhancer:
    def __init__(self, p=0.25):
        self.p = p
    
    def __call__(self, img):
        if random.random() > self.p:
            return img
        if isinstance(img, np.ndarray):
            img = Image.fromarray(img)
        choice = random.choice(['texture', 'contrast', 'saturation'])
        if choice == 'texture':
            enhancer = ImageEnhance.Sharpness(img)
            img = enhancer.enhance(random.uniform(1.4, 1.8))
        elif choice == 'contrast':
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(random.uniform(1.1, 1.4))
        else:
            enhancer = ImageEnhance.Color(img)
            img = enhancer.enhance(random.uniform(1.1, 1.4))
        return img

# ========== DynamicAugConfig ==========

class DynamicAugConfig:
    def __init__(self, epoch, total_epochs):
        self.progress = epoch / (total_epochs + 1e-9)
        if self.progress < 0.5:
            self.mixup_prob = 0.19
            self.mixup_alpha = 0.095
            self.cutmix_prob = 0.11
            self.cutout_prob = 0.12
            self.rotation_deg = 5
            self.vflip_prob = 0.015
            self.contrast = 0.22
            self.plant_feature_p = 0.21
        else:
            self.mixup_prob = 0.11
            self.mixup_alpha = 0.075
            self.cutmix_prob = 0.08
            self.cutout_prob = 0.12
            self.rotation_deg = 4
            self.vflip_prob = 0.005
            self.contrast = 0.20
            self.plant_feature_p = 0.13

# ========== Transforms ==========

def get_train_transform(aug_config):
    segmentation = GreenChannelSegmentation(threshold=0.35)
    return transforms.Compose([
        transforms.Lambda(lambda x: segmentation(x)),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(aug_config.rotation_deg),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=aug_config.contrast,
            saturation=0.2,
            hue=0.02
        ),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.1),
        PlantFeatureEnhancer(p=aug_config.plant_feature_p),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=aug_config.cutout_prob, scale=(0.04, 0.12), ratio=(0.5, 2.0))
    ])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ========== Dataset / Classes ==========

full_dataset = datasets.ImageFolder(root=TRAIN_DIR)
CLASS_NAMES = full_dataset.classes
NUM_CLASSES = len(CLASS_NAMES)
print('Classes:', CLASS_NAMES)
print(f'Total samples: {len(full_dataset)}')

# ========== Class Weights ==========

def compute_class_weights():
    class_counts = np.zeros(NUM_CLASSES)
    for _, y in full_dataset.samples:
        class_counts[y] += 1
    weights = class_counts.sum() / (NUM_CLASSES * class_counts)
    weights = weights / weights.sum()
    if NUM_CLASSES >= 3:
        weights[0] *= 1.12
        weights[2] *= 1.12
        weights = weights / weights.sum()
    return torch.tensor(weights, dtype=torch.float32, device=DEVICE)

# ========== MixUp / CutMix ==========

def mixup_data(x, y, alpha):
    if alpha <= 0:
        return x, y, None, None, 1.0
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam, True

def cutmix_data(x, y, alpha):
    if alpha <= 0:
        return x, y, None, None, 1.0
    lam = np.random.beta(alpha, alpha)
    batch_size, _, h, w = x.size()
    index = torch.randperm(batch_size).to(x.device)
    cx = np.random.randint(w)
    cy = np.random.randint(h)
    cut_w = int(w * np.sqrt(1 - lam))
    cut_h = int(h * np.sqrt(1 - lam))
    x1 = np.clip(cx - cut_w // 2, 0, w)
    x2 = np.clip(cx + cut_w // 2, 0, w)
    y1 = np.clip(cy - cut_h // 2, 0, h)
    y2 = np.clip(cy + cut_h // 2, 0, h)
    x[:, :, y1:y2, x1:x2] = x[index, :, y1:y2, x1:x2]
    lam = 1 - ((x2 - x1) * (y2 - y1) / (w * h))
    y_a, y_b = y, y[index]
    return x, y_a, y_b, lam, True

def mix_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

# ========== Model EMA ==========

class ModelEMA:
    def __init__(self, model, decay=0.997):
        self.ema_model = self._clone_model(model)
        self.decay = decay
    
    def _clone_model(self, model):
        ema = type(model)().to(DEVICE)
        ema.load_state_dict(model.state_dict())
        for p in ema.parameters():
            p.requires_grad_(False)
        return ema
    
    @torch.no_grad()
    def update(self, model):
        ema_params = dict(self.ema_model.named_parameters())
        model_params = dict(model.named_parameters())
        for k in ema_params.keys():
            ema_params[k].mul_(self.decay).add_(model_params[k].data, alpha=1 - self.decay)
        ema_buffers = dict(self.ema_model.named_buffers())
        model_buffers = dict(model.named_buffers())
        for k in ema_buffers.keys():
            ema_buffers[k].copy_(model_buffers[k])

# ========== Build EfficientNet-B0 with SE Attention ==========

def build_effnet_b0_with_attention():
    try:
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        print("Using pre-trained ImageNet weights")
    except Exception as e:
        print("Warning: failed load pretrained weights:", e)
        model = models.efficientnet_b0(weights=None)
    for name, p in model.named_parameters():
        p.requires_grad = False
    in_f = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.38),
        LinearSEBlock(in_f, reduction=16),
        nn.Linear(in_f, 176),
        nn.BatchNorm1d(176),
        nn.ReLU(),
        nn.Dropout(0.30),
        nn.Linear(176, 88),
        nn.BatchNorm1d(88),
        nn.ReLU(),
        nn.Dropout(0.20),
        nn.Linear(88, NUM_CLASSES)
    )
    return model

# ========== TTA Views ==========

def tta_views_scale_aware(img):
    views = []
    views.append(img)
    views.append(TF.hflip(img))
    views.append(TF.vflip(img))
    small = TF.affine(img, 0, (0, 0), 0.85, 0)
    views.append(small)
    views.append(TF.hflip(small))
    large = TF.affine(img, 0, (0, 0), 1.15, 0)
    views.append(large)
    views.append(TF.hflip(large))
    views.append(TF.rotate(img, 4))
    views.append(TF.rotate(img, -4))
    crop_size = int(IMG_SIZE * 0.9)
    views.append(TF.center_crop(img, (crop_size, crop_size)))
    tfm = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    return [tfm(v) for v in views]

# ========== Weighted Geometric Mean ==========

def weighted_geometric_mean(probs_list, weights=None):
    if weights is None:
        weights = np.ones(len(probs_list)) / len(probs_list)
    log_probs = np.log(probs_list + 1e-12)
    weighted_log_prob = np.average(log_probs, axis=0, weights=weights)
    return np.exp(weighted_log_prob)

# ========== Train Fold ==========

def train_fold(fold, train_idx, val_idx, log):
    print(f"\n{'='*70}")
    print(f"Fold {fold} / {N_SPLITS} - Two-Phase + EMA + CutMix/Mixup")
    print(f"{'='*70}")
    train_subset = Subset(full_dataset, train_idx)
    val_subset = Subset(full_dataset, val_idx)
    val_subset.dataset.transform = val_transform
    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    model = build_effnet_b0_with_attention().to(DEVICE)
    class_weights = compute_class_weights()
    criterion = FocalLoss(alpha=class_weights, gamma=1.5, reduction='mean')
    ema = ModelEMA(model, decay=0.997)
    best_val = 0.0
    best_epoch = 0
    steps_per_epoch = max(1, len(train_loader))
    patience_counter = 0

    # ===== PHASE 1: Head-only =====
    print("\n" + "="*70)
    print("PHASE 1: Warm-up - Classifier Head Only")
    print("="*70)
    for name, p in model.named_parameters():
        p.requires_grad = False
    for name, p in model.named_parameters():
        if name.startswith('classifier'):
            p.requires_grad = True
    param_groups = create_param_groups(model, BASE_LR * 5.5, trainable_only=True)
    opt_head = optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)
    sched_head = optim.lr_scheduler.CosineAnnealingLR(opt_head, T_max=PHASE1_EPOCHS, eta_min=1.5e-6)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[P1] Trainable params: {trainable:,}")

    for ep in range(PHASE1_EPOCHS):
        aug_config = DynamicAugConfig(ep, EPOCHS)
        train_subset.dataset.transform = get_train_transform(aug_config)
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            opt_head.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt_head.step()
            ema.update(model)
            train_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)
        sched_head.step()
        train_loss /= train_total
        train_acc = 100 * train_correct / train_total

        # Validation with EMA weights
        model_ema = ema.ema_model
        model_ema.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model_ema(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
        val_loss /= val_total
        val_acc = 100 * val_correct / val_total
        gap = train_acc - val_acc
        print(f"[P1] E{ep+1:2d} | Train: {train_acc:6.2f}% | Val: {val_acc:6.2f}% | Gap: {gap:+6.2f}%")
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = ep + 1
            torch.save(model_ema.state_dict(), os.path.join(FOLD_DIR, f"effnet_b0_fold{fold}_best.pth"))
            print(f"    ★ New best -> {best_val:.2f}%")

    # ===== PHASE 2: Full Fine-tune =====
    print("\n" + "="*70)
    print("PHASE 2: Full Network Fine-tuning + Mixup/CutMix + EMA")
    print("="*70)
    for name, p in model.named_parameters():
        p.requires_grad = True
    param_groups = create_param_groups(model, BASE_LR, trainable_only=True)
    optimizer = optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[g['lr'] * 2.0 for g in param_groups],
        epochs=PHASE2_EPOCHS,
        steps_per_epoch=steps_per_epoch,
        pct_start=0.16,
        anneal_strategy='cos'
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[P2] Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")

    for ep in range(PHASE2_EPOCHS):
        aug_config = DynamicAugConfig(PHASE1_EPOCHS + ep, PHASE1_EPOCHS + PHASE2_EPOCHS)
        train_subset.dataset.transform = get_train_transform(aug_config)
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            rand_val = random.random()
            used_mix = False
            if rand_val < aug_config.mixup_prob:
                inputs, y_a, y_b, lam, used_mix = mixup_data(inputs, labels, aug_config.mixup_alpha)
            elif rand_val < aug_config.mixup_prob + aug_config.cutmix_prob:
                inputs, y_a, y_b, lam, used_mix = cutmix_data(inputs, labels, aug_config.mixup_alpha)
            outputs = model(inputs)
            if used_mix:
                loss = mix_criterion(criterion, outputs, y_a, y_b, lam)
            else:
                loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            ema.update(model)
            train_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)
        train_loss /= train_total
        train_acc = 100 * train_correct / train_total

        model_ema = ema.ema_model
        model_ema.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model_ema(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
        val_loss /= val_total
        val_acc = 100 * val_correct / val_total
        gap = train_acc - val_acc
        print(f"[P2] E{ep+1:2d} | Train: {train_acc:6.2f}% | Val: {val_acc:6.2f}% | Gap: {gap:+6.2f}%")
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = PHASE1_EPOCHS + ep + 1
            torch.save(model_ema.state_dict(), os.path.join(FOLD_DIR, f"effnet_b0_fold{fold}_best.pth"))
            print(f"    ★ New best -> {best_val:.2f}%")
            patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= EARLY_STOP_PATIENCE:
            print(f"    ⏹ Early stopping at epoch {ep+1} - no improvement for {EARLY_STOP_PATIENCE} epochs")
            break

    log['folds'].append({'fold': fold, 'best_val_acc': best_val, 'best_epoch': best_epoch})
    print(f"\n{'='*70}")
    print(f">>> Fold {fold} Complete: {best_val:.2f}% @ Epoch {best_epoch}")
    print(f"{'='*70}\n")

# ========== CV + Inference ==========

def run_cv():
    targets = [y for _, y in full_dataset.samples]
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    log = {
        'config': {
            'model': 'EfficientNet-B0 v4 (CutMix + EMA)',
            'n_splits': N_SPLITS,
            'total_epochs': PHASE1_EPOCHS + PHASE2_EPOCHS,
            'phase1_epochs': PHASE1_EPOCHS,
            'phase2_epochs': PHASE2_EPOCHS,
            'base_lr': BASE_LR,
            'layer_lr_multipliers': LAYER_LR_MULTIPLIERS,
            'loss': 'FocalLoss (gamma=1.5)',
            'augmentation': 'GreenSeg + PlantEnhancer + Mixup/CutMix + RandomErasing',
            'tta_views': 10,
            'ema': 0.997
        },
        'folds': []
    }
    for i, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(targets)), targets), 1):
        train_fold(i, train_idx, val_idx, log)
    with open(LOG_PATH, 'w', encoding='utf-8') as f:
        json.dump(log, f, indent=2)
    print(f'\nTraining log saved -> {LOG_PATH}')
    print(f"\n{'='*60}")
    print("Cross-Validation Summary")
    print(f"{'='*60}")
    fold_accs = [f['best_val_acc'] for f in log['folds']]
    for f in log['folds']:
        print(f"Fold {f['fold']}: {f['best_val_acc']:.2f}% @ Epoch {f['best_epoch']}")
    mean_acc = np.mean(fold_accs) if fold_accs else 0.0
    print(f"Mean: {mean_acc:.2f}% +/- {np.std(fold_accs) if fold_accs else 0.0:.2f}%")

    # Test Prediction
    print(f"\n{'='*60}")
    print("Test Prediction (EMA weights + TTA)")
    print(f"{'='*60}")
    test_files = sorted([f for f in os.listdir(TEST_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    if not test_files:
        print("No test files found.")
        return
    probs_folds = []
    for fold in range(1, N_SPLITS + 1):
        model = build_effnet_b0_with_attention().to(DEVICE)
        best_path = os.path.join(FOLD_DIR, f"effnet_b0_fold{fold}_best.pth")
        if not os.path.exists(best_path):
            print(f"Warning: {best_path} not found")
            continue
        model.load_state_dict(torch.load(best_path, map_location=DEVICE))
        model.eval()
        fold_probs = np.zeros((len(test_files), NUM_CLASSES), dtype=np.float64)
        with torch.no_grad():
            for idx, fname in enumerate(tqdm(test_files, desc=f"Fold{fold} TTA")):
                img = Image.open(os.path.join(TEST_DIR, fname)).convert('RGB')
                views = tta_views_scale_aware(img)
                view_probs = []
                for v in views:
                    x = v.unsqueeze(0).to(DEVICE)
                    out = model(x)
                    view_probs.append(F.softmax(out, dim=1).cpu().numpy()[0])
                fold_probs[idx] = weighted_geometric_mean(np.array(view_probs))
        probs_folds.append(fold_probs)
    if not probs_folds:
        print("No fold predictions available.")
        return
    probs_avg = weighted_geometric_mean(np.array(probs_folds))
    probs_sharp = np.power(probs_avg, 1.15)
    probs_sharp = probs_sharp / probs_sharp.sum(axis=1, keepdims=True)
    preds = np.argmax(probs_sharp, axis=1)
    confs = np.max(probs_sharp, axis=1)
    results = []
    for fname, pred, conf in zip(test_files, preds, confs):
        results.append({'ID': fname, 'Category': CLASS_NAMES[pred], 'Confidence': float(conf)})
    df = pd.DataFrame(results)
    df[['ID', 'Category']].to_csv(SUBMISSION, index=False, encoding='utf-8-sig')
    print(f'\nSubmission saved: {SUBMISSION}')
    print(f'CV Mean: {mean_acc:.2f}%')
    print(f'Confidence mean: {np.mean(confs):.4f}')

if __name__ == '__main__':
    run_cv()
