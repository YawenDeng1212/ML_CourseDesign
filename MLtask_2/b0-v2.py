import os
import random
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image, ImageEnhance, ImageFilter, ImageStat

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
OUT_DIR = os.path.join(BASE, "output_task2_effnet_b0_optimized_v2")
FOLD_DIR = os.path.join(OUT_DIR, "folds")
os.makedirs(FOLD_DIR, exist_ok=True)

SUBMISSION = os.path.join(OUT_DIR, "submission-effnet-b0-opt-v2.csv")
LOG_PATH = os.path.join(OUT_DIR, "training_log_opt_v2.json")

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {DEVICE}')
print('Model: EfficientNet-B0 v2 (Attention + Segmentation + Scale-Aware TTA)')

# ========== Hyperparameters ==========

IMG_SIZE = 256
BATCH_SIZE = 32
EPOCHS = 40
N_SPLITS = 5
BASE_LR = 1.5e-4
WEIGHT_DECAY = 6e-5
LABEL_SMOOTHING = 0.08

PHASE1_EPOCHS = 8   # 头部预热（快速）
PHASE2_EPOCHS = 25  # 全网微调（快速收敛）

# ========== Hierarchical Layer-wise Learning Rate Multipliers ==========

LAYER_LR_MULTIPLIERS = {
    'features.0-2': 0.05,    # 最底层：边缘检测（ImageNet通用，几乎不变）
    'features.3-4': 0.1,     # 低中层：纹理特征
    'features.5': 0.3,       # 中层：形状组合
    'features.6-7': 1.0,     # 高层：语义特征（快速适应）
    'classifier': 2.0        # 分类头：最快学习
}

def get_layer_lr(param_name, base_lr):
    """根据参数所在层级返回学习率"""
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
    """创建按层级分组的参数组（每组配置不同学习率）"""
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
    """Squeeze-and-Excitation Block (Channel-wise) - 用于 4D 张量"""
    def __init__(self, channels, reduction=16):
        super(ChannelSEBlock, self).__init__()
        self.fc1 = nn.Linear(channels, max(channels // reduction, 4))
        self.fc2 = nn.Linear(max(channels // reduction, 4), channels)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # x: (B, C, H, W) - 只用于 4D 张量
        if len(x.shape) != 4:
            return x
        
        b, c, h, w = x.size()
        gap = F.adaptive_avg_pool2d(x, 1)  # (B, C, 1, 1)
        gap = gap.view(b, c)
        fc = self.fc1(gap)
        fc = self.relu(fc)
        fc = self.fc2(fc)
        se = self.sigmoid(fc)
        se = se.view(b, c, 1, 1)
        return x * se

# ========== Linear SE Block (for 2D tensors) ==========

class LinearSEBlock(nn.Module):
    """Squeeze-and-Excitation Block for 2D tensors (分类头)"""
    def __init__(self, channels, reduction=16):
        super(LinearSEBlock, self).__init__()
        self.fc1 = nn.Linear(channels, max(channels // reduction, 4))
        self.fc2 = nn.Linear(max(channels // reduction, 4), channels)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # x: (B, C) - 2D 张量
        fc = self.fc1(x)
        fc = self.relu(fc)
        fc = self.fc2(fc)
        se = self.sigmoid(fc)
        return x * se

# ========== Background Segmentation ==========

class GreenChannelSegmentation:
    """使用绿色通道先验进行简易背景分割"""
    def __init__(self, threshold=0.4):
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
        
        if mask.sum() > 0:
            from scipy import ndimage
            mask = ndimage.binary_dilation(mask, iterations=2).astype(np.float32)
            mask = ndimage.binary_erosion(mask, iterations=1).astype(np.float32)
        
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
    def __init__(self, p=0.4):
        self.p = p
    
    def __call__(self, img):
        if random.random() > self.p:
            return img
        
        if isinstance(img, np.ndarray):
            img = Image.fromarray(img)
        
        choice = random.choice(['texture', 'contrast', 'saturation'])
        
        if choice == 'texture':
            enhancer = ImageEnhance.Sharpness(img)
            img = enhancer.enhance(random.uniform(1.8, 2.5))
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(random.uniform(1.2, 1.5))
        elif choice == 'contrast':
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(random.uniform(1.3, 1.8))
            enhancer = ImageEnhance.Color(img)
            img = enhancer.enhance(random.uniform(1.1, 1.3))
        else:  # saturation
            enhancer = ImageEnhance.Color(img)
            img = enhancer.enhance(random.uniform(1.2, 1.6))
        
        return img

# ========== DynamicAugConfig ==========

class DynamicAugConfig:
    def __init__(self, epoch, total_epochs):
        self.progress = epoch / (total_epochs + 1e-9)
        
        if self.progress < 0.5:  # 早期：强增强
            self.mixup_prob = 0.25
            self.mixup_alpha = 0.15
            self.cutout_prob = 0.12
            self.rotation_deg = 6
            self.vflip_prob = 0.05
            self.contrast = 0.25
            self.plant_feature_p = 0.5
        else:  # 后期：弱增强（防过拟合）
            self.mixup_prob = 0.2
            self.mixup_alpha = 0.1
            self.cutout_prob = 0.08
            self.rotation_deg = 4
            self.vflip_prob = 0.03
            self.contrast = 0.18
            self.plant_feature_p = 0.25

# ========== DynamicAugConfig ==========

class DynamicAugConfig:
    def __init__(self, epoch, total_epochs):
        self.progress = epoch / (total_epochs + 1e-9)
        
        if self.progress < 0.5:  # 早期：强增强
            self.mixup_prob = 0.25
            self.mixup_alpha = 0.15
            self.cutout_prob = 0.12
            self.rotation_deg = 6
            self.vflip_prob = 0.05
            self.contrast = 0.25
            self.plant_feature_p = 0.5
        else:  # 后期：弱增强（防过拟合）
            self.mixup_prob = 0.2
            self.mixup_alpha = 0.1
            self.cutout_prob = 0.08
            self.rotation_deg = 4
            self.vflip_prob = 0.03
            self.contrast = 0.18
            self.plant_feature_p = 0.25

# ========== Transforms ==========

class AdaptiveSharpness:
    def __init__(self, p=0.3):
        self.p = p
    
    def __call__(self, img):
        if random.random() < self.p:
            if random.random() < 0.5:
                enhancer = ImageEnhance.Sharpness(img)
                img = enhancer.enhance(random.uniform(1.5, 2.2))
            else:
                img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.2, 0.8)))
        return img

def get_train_transform(aug_config):
    segmentation = GreenChannelSegmentation(threshold=0.35)
    
    return transforms.Compose([
        transforms.Lambda(lambda x: segmentation(x)),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.65, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=aug_config.vflip_prob),
        transforms.RandomRotation(aug_config.rotation_deg),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.87, 1.13), shear=5),
        PlantFeatureEnhancer(p=aug_config.plant_feature_p),
        AdaptiveSharpness(p=0.3),
        transforms.ColorJitter(
            brightness=0.18,
            contrast=aug_config.contrast,
            saturation=0.22,
            hue=0.04
        ),
        transforms.RandomAdjustSharpness(sharpness_factor=1.8, p=0.2),
        transforms.RandomAutocontrast(p=0.15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=aug_config.cutout_prob, scale=(0.04, 0.15), ratio=(0.3, 3.3))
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

# ========== MixUp ==========
def mixup_data(x, y, alpha):
    if alpha <= 0:
        return x, y, None, None, 1.0
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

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
        nn.Dropout(p=0.3),
        LinearSEBlock(in_f, reduction=16),
        nn.Linear(in_f, 256),
        nn.BatchNorm1d(256),
        nn.ReLU(),
        nn.Dropout(0.25),
        nn.Linear(256, 128),
        nn.BatchNorm1d(128),
        nn.ReLU(),
        nn.Dropout(0.15),
        nn.Linear(128, NUM_CLASSES)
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
    print(f"Fold {fold} / {N_SPLITS} - Three-Phase with Hierarchical Learning Rates")
    print(f"{'='*70}")
    
    train_subset = Subset(full_dataset, train_idx)
    val_subset = Subset(full_dataset, val_idx)
    val_subset.dataset.transform = val_transform

    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = build_effnet_b0_with_attention().to(DEVICE)
    class_weights = compute_class_weights()
    criterion = FocalLoss(alpha=class_weights, gamma=1.5, reduction='mean')

    best_val = 0.0
    best_epoch = 0
    steps_per_epoch = max(1, len(train_loader))

    # ===== PHASE 1: Head-only Training =====
    print("\n" + "="*70)
    print("PHASE 1: Warm-up - Classifier Head Only (冻结主干 → 只训练头部)")
    print("="*70)
    
    for name, p in model.named_parameters():
        p.requires_grad = False
    for name, p in model.named_parameters():
        if name.startswith('classifier'):
            p.requires_grad = True

    param_groups = create_param_groups(model, BASE_LR * 8.0, trainable_only=True)
    opt_head = optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)
    sched_head = optim.lr_scheduler.CosineAnnealingLR(opt_head, T_max=PHASE1_EPOCHS, eta_min=1e-6)
    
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

            train_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)
        
        sched_head.step()
        train_loss /= train_total
        train_acc = 100 * train_correct / train_total

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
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
            torch.save(model.state_dict(), os.path.join(FOLD_DIR, f"effnet_b0_fold{fold}_best.pth"))
            print(f"    ★ New best -> {best_val:.2f}%")

    # ===== PHASE 2: Full Network Fine-tuning (全解冻) =====
    print("\n" + "="*70)
    print("PHASE 2: Full Network Fine-tuning (全部解冻 → 分层学习率微调)")
    print("="*70)
    
    for name, p in model.named_parameters():
        p.requires_grad = True  # 全部解冻
    
    param_groups = create_param_groups(model, BASE_LR, trainable_only=True)
    optimizer = optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[g['lr'] * 2.5 for g in param_groups],
        epochs=PHASE2_EPOCHS,
        steps_per_epoch=steps_per_epoch,
        pct_start=0.12,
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
            
            if random.random() < aug_config.mixup_prob:
                inputs, y_a, y_b, lam = mixup_data(inputs, labels, aug_config.mixup_alpha)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = mixup_criterion(criterion, outputs, y_a, y_b, lam)
            else:
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            train_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

        train_loss /= train_total
        train_acc = 100 * train_correct / train_total

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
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
            torch.save(model.state_dict(), os.path.join(FOLD_DIR, f"effnet_b0_fold{fold}_best.pth"))
            print(f"    ★ New best -> {best_val:.2f}%")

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
            'model': 'EfficientNet-B0 (Two-Phase: Head-only + Full-Unfreeze)',
            'n_splits': N_SPLITS,
            'total_epochs': PHASE1_EPOCHS + PHASE2_EPOCHS,
            'phase1_epochs': PHASE1_EPOCHS,
            'phase2_epochs': PHASE2_EPOCHS,
            'base_lr': BASE_LR,
            'layer_lr_multipliers': LAYER_LR_MULTIPLIERS,
            'loss': 'FocalLoss (gamma=1.5)',
            'augmentation': 'GreenChannelSegmentation + PlantFeatureEnhancer + DynamicAugConfig (fast schedule)',
            'tta_views': 11,
            'inference': 'weighted_geometric_mean + scale-aware views'
        },
        'folds': []
    }
    
    for i, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(targets)), targets), 1):
        train_fold(i, train_idx, val_idx, log)
    
    with open(LOG_PATH, 'w', encoding='utf-8') as f:
        json.dump(log, f, indent=2)
    
    print(f'\nTraining log saved -> {LOG_PATH}')
    
    # CV Summary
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
    print("Test Prediction (fold ensemble x scale-aware TTA)")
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
    # 检查 scipy（如果没装需要 pip install scipy）
    try:
        from scipy import ndimage
    except ImportError:
        print("Warning: scipy not installed, background segmentation disabled")
        print("Run: pip install scipy")
    
    run_cv()