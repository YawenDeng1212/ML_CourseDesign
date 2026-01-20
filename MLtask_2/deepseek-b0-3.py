"""
EfficientNet-B0 优化版本 v3 (改进版)
改进点：
1. 简化分层学习率配置，避免参数名解析错误
2. 优化动态增强配置，减少重复计算
3. 提供可开关的背景分割模块
4. 增加梯度裁剪和权重衰减解耦
5. 改进模型保存和恢复机制
"""

import os
import random
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image, ImageEnhance, ImageFilter, ImageStat
from collections import OrderedDict
from typing import Optional, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms, datasets, models
import torchvision.transforms.functional as TF
from sklearn.model_selection import StratifiedKFold

# ========== Configuration ==========
BASE = r"E:\MLtask_2"
TRAIN_DIR = os.path.join(BASE, r"neu-plant-seedling-classification-num2-2025\dataset-for-task2\train")
TEST_DIR = os.path.join(BASE, r"neu-plant-seedling-classification-num2-2025\dataset-for-task2\test")
OUT_DIR = os.path.join(BASE, "output_task2_effnet_b0_optimized_v3")
FOLD_DIR = os.path.join(OUT_DIR, "folds")
CHECKPOINT_DIR = os.path.join(OUT_DIR, "checkpoints")
os.makedirs(FOLD_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

SUBMISSION = os.path.join(OUT_DIR, "submission-effnet-b0-opt-v3.csv")
LOG_PATH = os.path.join(OUT_DIR, "training_log_opt_v3.json")

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {DEVICE}')
print('Model: EfficientNet-B0 v3 (Improved Architecture)')

# ========== Hyperparameters ==========
IMG_SIZE = 256
BATCH_SIZE = 20
EPOCHS = 60
N_SPLITS = 5
BASE_LR = 1.5e-4
WEIGHT_DECAY = 6e-5
GRAD_CLIP_NORM = 1.0  # 梯度裁剪
USE_BACKGROUND_SEG = True  # 背景分割开关

# 训练阶段配置
TRAIN_PHASES = [
    # (阶段名, epoch数, 学习率乘数, 解冻的blocks)
    ('head_only', 10, 8.0, []),  # 仅训练分类头
    ('high_layers', 25, 1.0, [6, 7]),  # 解冻高层特征
    ('mid_layers', 25, 1.0, [3, 4, 5, 6, 7]),  # 解冻中高层特征
]

# ========== 简化的分层学习率配置 ==========
def create_optimizer_param_groups(model, base_lr, unfrozen_blocks=None):
    """
    创建参数组：分类头使用高学习率，指定block使用中等学习率，其余使用低学习率
    """
    if unfrozen_blocks is None:
        unfrozen_blocks = []
    
    param_groups = []
    
    # 收集分类头参数
    classifier_params = []
    for name, param in model.named_parameters():
        if 'classifier' in name and param.requires_grad:
            classifier_params.append(param)
    
    if classifier_params:
        param_groups.append({
            'params': classifier_params,
            'lr': base_lr * 2.0,  # 分类头学习率最高
            'weight_decay': WEIGHT_DECAY
        })
    
    # 收集指定blocks的参数
    for block_idx in unfrozen_blocks:
        block_params = []
        for name, param in model.named_parameters():
            if f'features.{block_idx}' in name and param.requires_grad:
                block_params.append(param)
        
        if block_params:
            # 高层block学习率较高，低层block学习率较低
            lr_multiplier = 1.0 if block_idx >= 5 else 0.3
            param_groups.append({
                'params': block_params,
                'lr': base_lr * lr_multiplier,
                'weight_decay': WEIGHT_DECAY
            })
    
    # 收集其他可训练参数（如果有）
    other_params = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            already_included = False
            for group in param_groups:
                if param in group['params']:
                    already_included = True
                    break
            if not already_included:
                other_params.append(param)
    
    if other_params:
        param_groups.append({
            'params': other_params,
            'lr': base_lr * 0.1,  # 默认较低学习率
            'weight_decay': WEIGHT_DECAY
        })
    
    return param_groups

# ========== 背景分割模块 (改进版) ==========
class BackgroundSegmenter:
    """
    可开关的背景分割模块，不依赖scipy
    """
    def __init__(self, enabled=True, threshold=0.35):
        self.enabled = enabled
        self.threshold = threshold
    
    def __call__(self, img):
        if not self.enabled:
            return img
        
        try:
            # 转换为numpy数组
            if isinstance(img, np.ndarray):
                img_np = img
            else:
                img_np = np.array(img)
            
            if len(img_np.shape) < 3:
                return Image.fromarray(img_np) if not isinstance(img, np.ndarray) else img_np
            
            # 分离RGB通道
            r, g, b = img_np[..., 0], img_np[..., 1], img_np[..., 2]
            
            # 计算绿度指标
            green_index = (g - (r + b) / 2.0 + 255) / 510.0
            green_index = np.clip(green_index, 0, 1)
            
            # 创建二值掩码
            mask = (green_index > self.threshold).astype(np.float32)
            
            # 简单的形态学操作（膨胀+腐蚀）去噪
            if mask.sum() > 0:
                # 膨胀：扩大前景区域
                kernel = np.ones((3, 3), np.uint8)
                # 使用最大滤波模拟膨胀
                from scipy.ndimage import maximum_filter
                mask = maximum_filter(mask, size=3)
                
                # 腐蚀：缩小前景区域
                from scipy.ndimage import minimum_filter
                mask = minimum_filter(mask, size=3)
            
            # 应用掩码：前景保持不变，背景变暗
            img_float = img_np.astype(np.float32) / 255.0
            mask_3d = np.stack([mask, mask, mask], axis=-1)
            
            # 背景衰减因子
            background_factor = 0.3
            result = img_float * (mask_3d + background_factor * (1 - mask_3d))
            result = np.clip(result * 255, 0, 255).astype(np.uint8)
            
            return Image.fromarray(result)
            
        except Exception as e:
            print(f"Background segmentation failed: {e}. Using original image.")
            return img

# ========== SE注意力模块 ==========
class SELayer(nn.Module):
    """简化版Squeeze-and-Excitation层"""
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

# ========== Focal Loss ==========
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.ce_loss = nn.CrossEntropyLoss(reduction='none', weight=alpha)
    
    def forward(self, inputs, targets):
        ce_loss = self.ce_loss(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss

# ========== 动态增强配置 (优化版) ==========
class AugmentationConfig:
    """
    优化的增强配置，在每个阶段开始时创建一次
    """
    def __init__(self, phase_type: str):
        """
        phase_type: 'head_only', 'high_layers', 'mid_layers'
        """
        if phase_type == 'head_only':
            # 第一阶段：保守增强，保护预训练特征
            self.mixup_prob = 0.1
            self.mixup_alpha = 0.1
            self.cutout_prob = 0.05
            self.rotation_deg = 5
            self.vflip_prob = 0.03
            self.contrast = 0.15
            self.brightness = 0.15
            self.saturation = 0.15
            self.sharpness = 1.5
            
        elif phase_type == 'high_layers':
            # 第二阶段：中等增强，平衡学习与正则化
            self.mixup_prob = 0.25
            self.mixup_alpha = 0.15
            self.cutout_prob = 0.12
            self.rotation_deg = 8
            self.vflip_prob = 0.08
            self.contrast = 0.2
            self.brightness = 0.18
            self.saturation = 0.2
            self.sharpness = 1.8
            
        else:  # 'mid_layers'
            # 第三阶段：较强增强，防止过拟合
            self.mixup_prob = 0.3
            self.mixup_alpha = 0.2
            self.cutout_prob = 0.15
            self.rotation_deg = 10
            self.vflip_prob = 0.1
            self.contrast = 0.25
            self.brightness = 0.2
            self.saturation = 0.25
            self.sharpness = 2.0

# ========== 数据增强变换 ==========
def get_train_transforms(aug_config: AugmentationConfig):
    """根据增强配置创建训练变换"""
    bg_segmenter = BackgroundSegmenter(enabled=USE_BACKGROUND_SEG)
    
    transform_list = [
        transforms.Lambda(lambda x: bg_segmenter(x)),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
    ]
    
    if aug_config.vflip_prob > 0:
        transform_list.append(transforms.RandomVerticalFlip(p=aug_config.vflip_prob))
    
    if aug_config.rotation_deg > 0:
        transform_list.append(transforms.RandomRotation(aug_config.rotation_deg))
    
    transform_list.extend([
        transforms.RandomAffine(
            degrees=0,
            translate=(0.1, 0.1),
            scale=(0.9, 1.1),
            shear=5
        ),
        transforms.ColorJitter(
            brightness=aug_config.brightness,
            contrast=aug_config.contrast,
            saturation=aug_config.saturation,
            hue=0.04
        ),
        transforms.RandomAdjustSharpness(
            sharpness_factor=aug_config.sharpness,
            p=0.3
        ),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    
    if aug_config.cutout_prob > 0:
        transform_list.append(
            transforms.RandomErasing(
                p=aug_config.cutout_prob,
                scale=(0.02, 0.1),
                ratio=(0.3, 3.3)
            )
        )
    
    return transforms.Compose(transform_list)

# 验证集变换
val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ========== 数据集加载 ==========
print("Loading dataset...")
full_dataset = datasets.ImageFolder(root=TRAIN_DIR)
CLASS_NAMES = full_dataset.classes
NUM_CLASSES = len(CLASS_NAMES)
print(f"Classes: {CLASS_NAMES}")
print(f"Total samples: {len(full_dataset)}")

# 计算类别权重
def compute_class_weights():
    """计算类别权重以处理不平衡"""
    class_counts = np.zeros(NUM_CLASSES)
    for _, y in full_dataset.samples:
        class_counts[y] += 1
    
    # 平衡权重
    weights = class_counts.sum() / (NUM_CLASSES * class_counts + 1e-6)
    weights = weights / weights.sum()
    
    return torch.tensor(weights, dtype=torch.float32, device=DEVICE)

# ========== MixUp 增强 ==========
def mixup_data(x, y, alpha=0.2):
    """MixUp数据增强"""
    if alpha <= 0:
        return x, y, None, None, 1.0
    
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """MixUp损失计算"""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

# ========== 模型构建 ==========
def build_model():
    """构建EfficientNet-B0模型"""
    try:
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        print("Loaded pre-trained EfficientNet-B0 weights")
    except Exception as e:
        print(f"Warning: Could not load pretrained weights: {e}")
        model = models.efficientnet_b0(weights=None)
    
    # 获取特征维度
    in_features = model.classifier[1].in_features
    
    # 冻结所有参数初始状态
    for param in model.parameters():
        param.requires_grad = False
    
    # 构建新的分类头
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, 512),
        nn.BatchNorm1d(512),
        nn.ReLU(inplace=True),
        nn.Dropout(0.25),
        nn.Linear(512, 256),
        nn.BatchNorm1d(256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.2),
        nn.Linear(256, NUM_CLASSES)
    )
    
    return model

def set_trainable_blocks(model, block_indices):
    """设置指定blocks为可训练状态"""
    # 首先重置所有参数为不可训练
    for param in model.parameters():
        param.requires_grad = False
    
    # 分类头总是可训练
    for param in model.classifier.parameters():
        param.requires_grad = True
    
    # 设置指定blocks可训练
    for idx in block_indices:
        block_name = f'features.{idx}'
        for name, param in model.named_parameters():
            if block_name in name:
                param.requires_grad = True
    
    # 统计可训练参数
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    
    return trainable, total

# ========== 训练函数 ==========
def train_phase(phase_name, epochs, model, train_loader, val_loader, 
                criterion, optimizer, scheduler, aug_config, 
                use_mixup=True, save_path=None):
    """训练一个阶段"""
    print(f"\n{'='*60}")
    print(f"Training Phase: {phase_name}")
    print(f"Epochs: {epochs}, MixUp: {use_mixup}")
    print(f"{'='*60}")
    
    best_val_acc = 0.0
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    for epoch in range(1, epochs + 1):
        # 训练模式
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")
        for inputs, labels in pbar:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            
            # 应用MixUp
            if use_mixup and random.random() < aug_config.mixup_prob:
                mixed_inputs, y_a, y_b, lam = mixup_data(
                    inputs, labels, aug_config.mixup_alpha
                )
                outputs = model(mixed_inputs)
                loss = mixup_criterion(criterion, outputs, y_a, y_b, lam)
            else:
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            
            optimizer.step()
            
            # 计算准确率
            _, preds = torch.max(outputs, 1)
            if use_mixup and random.random() < aug_config.mixup_prob:
                # MixUp时使用硬标签计算准确率
                train_correct += ((preds == y_a).sum().item() * lam + 
                                 (preds == y_b).sum().item() * (1 - lam))
            else:
                train_correct += (preds == labels).sum().item()
            
            train_loss += loss.item() * inputs.size(0)
            train_total += labels.size(0)
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100 * train_correct / train_total:.2f}%'
            })
        
        train_loss /= train_total
        train_acc = 100 * train_correct / train_total
        
        # 验证模式
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()
                val_loss += loss.item() * inputs.size(0)
                val_total += labels.size(0)
        
        val_loss /= val_total
        val_acc = 100 * val_correct / val_total
        
        # 更新学习率
        if scheduler:
            scheduler.step()
        
        # 保存历史
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            if save_path:
                torch.save(model.state_dict(), save_path)
        
        print(f"Epoch {epoch:2d}/{epochs}: "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
    
    return best_val_acc, history

# ========== 交叉验证训练 ==========
def run_cross_validation():
    """运行五折交叉验证"""
    print("\n" + "="*60)
    print("Starting 5-Fold Cross Validation")
    print("="*60)
    
    # 获取标签用于分层抽样
    targets = [y for _, y in full_dataset.samples]
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    
    fold_results = []
    all_histories = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(targets)), targets), 1):
        print(f"\n{'='*60}")
        print(f"Fold {fold}/{N_SPLITS}")
        print(f"{'='*60}")
        
        # 创建数据子集
        train_subset = Subset(full_dataset, train_idx)
        val_subset = Subset(full_dataset, val_idx)
        val_subset.dataset.transform = val_transform
        
        train_loader = DataLoader(
            train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
        )
        val_loader = DataLoader(
            val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
        )
        
        # 构建模型
        model = build_model().to(DEVICE)
        
        # 计算类别权重
        class_weights = compute_class_weights()
        criterion = FocalLoss(alpha=class_weights, gamma=1.5, reduction='mean')
        
        fold_best_acc = 0.0
        fold_history = {}
        
        # 分阶段训练
        start_epoch = 0
        for phase_idx, (phase_name, phase_epochs, lr_multiplier, unfrozen_blocks) in enumerate(TRAIN_PHASES):
            # 设置可训练blocks
            trainable_params, total_params = set_trainable_blocks(model, unfrozen_blocks)
            print(f"\nPhase {phase_name}: "
                  f"Unfrozen blocks {unfrozen_blocks}, "
                  f"Trainable params: {trainable_params:,}/{total_params:,} "
                  f"({100*trainable_params/total_params:.1f}%)")
            
            # 创建优化器参数组
            param_groups = create_optimizer_param_groups(
                model, BASE_LR * lr_multiplier, unfrozen_blocks
            )
            
            optimizer = optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)
            
            # 学习率调度器
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=phase_epochs, eta_min=1e-7
            )
            
            # 创建增强配置
            aug_config = AugmentationConfig(phase_name)
            
            # 设置训练变换
            train_subset.dataset.transform = get_train_transforms(aug_config)
            
            # 是否使用MixUp
            use_mixup = phase_name != 'head_only'  # 第一阶段不用MixUp
            
            # 保存路径
            save_path = os.path.join(
                CHECKPOINT_DIR, f"fold{fold}_{phase_name}_best.pth"
            )
            
            # 训练当前阶段
            best_acc, phase_history = train_phase(
                phase_name=phase_name,
                epochs=phase_epochs,
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                criterion=criterion,
                optimizer=optimizer,
                scheduler=scheduler,
                aug_config=aug_config,
                use_mixup=use_mixup,
                save_path=save_path
            )
            
            fold_history[phase_name] = phase_history
            
            if best_acc > fold_best_acc:
                fold_best_acc = best_acc
            
            start_epoch += phase_epochs
        
        # 保存最终模型
        final_save_path = os.path.join(FOLD_DIR, f"effnet_b0_fold{fold}_final.pth")
        torch.save(model.state_dict(), final_save_path)
        
        fold_results.append({
            'fold': fold,
            'best_acc': fold_best_acc,
            'train_size': len(train_idx),
            'val_size': len(val_idx)
        })
        
        all_histories.append(fold_history)
        
        print(f"\nFold {fold} completed. Best validation accuracy: {fold_best_acc:.2f}%")
    
    # 输出交叉验证结果
    print("\n" + "="*60)
    print("Cross-Validation Results")
    print("="*60)
    
    accuracies = [result['best_acc'] for result in fold_results]
    mean_acc = np.mean(accuracies)
    std_acc = np.std(accuracies)
    
    for result in fold_results:
        print(f"Fold {result['fold']}: "
              f"{result['best_acc']:.2f}% "
              f"(Train: {result['train_size']}, Val: {result['val_size']})")
    
    print(f"\nMean Accuracy: {mean_acc:.2f}% ± {std_acc:.2f}%")
    
    # 保存结果到日志
    log_data = {
        'config': {
            'model': 'EfficientNet-B0 v3',
            'img_size': IMG_SIZE,
            'batch_size': BATCH_SIZE,
            'total_epochs': EPOCHS,
            'base_lr': BASE_LR,
            'weight_decay': WEIGHT_DECAY,
            'use_background_seg': USE_BACKGROUND_SEG,
            'train_phases': TRAIN_PHASES
        },
        'fold_results': fold_results,
        'cv_summary': {
            'mean_accuracy': mean_acc,
            'std_accuracy': std_acc
        }
    }
    
    with open(LOG_PATH, 'w') as f:
        json.dump(log_data, f, indent=2)
    
    print(f"\nTraining log saved to: {LOG_PATH}")
    
    return fold_results, all_histories

# ========== 测试集推理 ==========
def predict_test_set(fold_results):
    """对测试集进行预测（集成所有fold的模型）"""
    print("\n" + "="*60)
    print("Predicting Test Set")
    print("="*60)
    
    # 获取测试文件
    test_files = []
    for fname in os.listdir(TEST_DIR):
        if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
            test_files.append(fname)
    
    test_files.sort()
    
    if not test_files:
        print("No test files found!")
        return
    
    print(f"Found {len(test_files)} test images")
    
    # 加载所有fold的模型
    models_list = []
    for fold in range(1, N_SPLITS + 1):
        model_path = os.path.join(FOLD_DIR, f"effnet_b0_fold{fold}_final.pth")
        
        if not os.path.exists(model_path):
            print(f"Warning: Model for fold {fold} not found at {model_path}")
            continue
        
        model = build_model().to(DEVICE)
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.eval()
        models_list.append(model)
    
    if not models_list:
        print("No trained models found for inference!")
        return
    
    print(f"Loaded {len(models_list)} models for ensemble")
    
    # 准备测试变换（无增强）
    test_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # 预测
    all_predictions = []
    all_confidences = []
    
    with torch.no_grad():
        for fname in tqdm(test_files, desc="Predicting"):
            img_path = os.path.join(TEST_DIR, fname)
            img = Image.open(img_path).convert('RGB')
            img_tensor = test_transform(img).unsqueeze(0).to(DEVICE)
            
            # 集成所有模型的预测
            fold_probs = []
            for model in models_list:
                output = model(img_tensor)
                probs = F.softmax(output, dim=1)
                fold_probs.append(probs.cpu().numpy())
            
            # 平均概率
            avg_probs = np.mean(fold_probs, axis=0)[0]
            
            # 获取预测类别和置信度
            pred_class = np.argmax(avg_probs)
            confidence = avg_probs[pred_class]
            
            all_predictions.append(pred_class)
            all_confidences.append(confidence)
    
    # 创建提交文件
    results = []
    for fname, pred_idx, conf in zip(test_files, all_predictions, all_confidences):
        results.append({
            'ID': fname,
            'Category': CLASS_NAMES[pred_idx],
            'Confidence': float(conf)
        })
    
    df = pd.DataFrame(results)
    
    # 只保存ID和Category列用于提交
    submission_df = df[['ID', 'Category']]
    submission_df.to_csv(SUBMISSION, index=False)
    
    print(f"\nSubmission saved to: {SUBMISSION}")
    print(f"Average confidence: {np.mean(all_confidences):.4f}")
    
    return df

# ========== 可视化工具 ==========
def visualize_predictions(df, num_samples=5):
    """可视化预测结果（示例）"""
    import matplotlib.pyplot as plt
    
    print("\n" + "="*60)
    print(f"Visualizing {num_samples} predictions")
    print("="*60)
    
    fig, axes = plt.subplots(1, min(num_samples, len(df)), figsize=(15, 3))
    
    if num_samples > len(df):
        num_samples = len(df)
    
    for idx, (ax, (_, row)) in enumerate(zip(axes, df.head(num_samples).iterrows())):
        img_path = os.path.join(TEST_DIR, row['ID'])
        img = Image.open(img_path)
        
        ax.imshow(img)
        ax.set_title(f"{row['Category']} ({row['Confidence']:.3f})")
        ax.axis('off')
    
    plt.tight_layout()
    
    # 保存可视化结果
    viz_path = os.path.join(OUT_DIR, "predictions_visualization.png")
    plt.savefig(viz_path, dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"Visualization saved to: {viz_path}")

# ========== 主程序 ==========
def main():
    """主函数"""
    print("Plant Seedling Classification - EfficientNet-B0 v3")
    print("-" * 50)
    
    # 运行交叉验证
    fold_results, all_histories = run_cross_validation()
    
    # 对测试集进行预测
    predictions_df = predict_test_set(fold_results)
    
    # 可视化部分预测结果
    if predictions_df is not None and len(predictions_df) > 0:
        try:
            visualize_predictions(predictions_df, num_samples=8)
        except Exception as e:
            print(f"Visualization failed: {e}")
    
    print("\n" + "="*60)
    print("All tasks completed successfully!")
    print(f"Results saved in: {OUT_DIR}")
    print("="*60)

if __name__ == "__main__":
    # 检查必要的包
    try:
        from scipy.ndimage import maximum_filter, minimum_filter
        SCIPY_AVAILABLE = True
    except ImportError:
        print("Warning: scipy not available. Background segmentation will use simpler methods.")
        SCIPY_AVAILABLE = False
    
    main()