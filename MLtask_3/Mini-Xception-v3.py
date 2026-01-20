import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms, models
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, classification_report
from PIL import Image
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 设置随机种子
SEED = 42
torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# GPU支持
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# 路径配置
TRAIN_DIR = r"E:\MLtask_3\neu-image-emotion-classification\fer_data\train"
TEST_DIR = r"E:\MLtask_3\neu-image-emotion-classification\fer_data\test"
OUT_DIR = r"E:\MLtask_3\output_minixception_v3"
os.makedirs(OUT_DIR, exist_ok=True)

# 类别标签 - 0:愤怒, 1:恐惧, 2:快乐, 3:悲伤, 4:惊讶, 5:中性
CLASS_NAMES = ["Angry", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
NUM_CLASSES = len(CLASS_NAMES)

# ========== CBAM 注意力模块 ==========
class ChannelAttention(nn.Module):
    """通道注意力模块 - 学习'哪些特征重要'"""
    def __init__(self, in_channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = self.sigmoid(avg_out + max_out)
        return x * out


class SpatialAttention(nn.Module):
    """空间注意力模块 - 学习'哪里重要'"""
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.sigmoid(self.conv(out))
        return x * out


class CBAM(nn.Module):
    """CBAM: Convolutional Block Attention Module"""
    def __init__(self, in_channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


# ========== 针对性的类别权重焦点损失 ==========
class AdaptiveFocalLoss(nn.Module):
    """自适应 Focal Loss：针对易混淆的表情类别（Fear/Sad）加权
    
    根据表情识别的混淆模式，对特定类别使用更高的权重：
    - Fear(恐惧) 易与 Sad(悲伤) 混淆 -> 权重1.5
    - Sad(悲伤) 易与 Fear(恐惧) 混淆 -> 权重1.5
    - Happy(快乐) 最好识别 -> 权重0.7
    """
    def __init__(self, class_weights=None, alpha=0.25, gamma=2.0, smoothing=0.05, 
                 focal_weights=None):
        super(AdaptiveFocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.smoothing = smoothing
        self.class_weights = class_weights
        # 针对性焦点权重：[Angry, Fear, Happy, Sad, Surprise, Neutral]
        self.focal_weights = focal_weights if focal_weights is not None else \
                             torch.tensor([1.0, 1.5, 0.7, 1.5, 1.0, 1.0])
    
    def forward(self, pred, target):
        ce_loss = F.cross_entropy(pred, target, reduction='none')
        p = torch.exp(-ce_loss)
        focal_weight = (1 - p) ** self.gamma
        focal_loss = self.alpha * focal_weight * ce_loss
        
        # 应用类别权重（不平衡）
        if self.class_weights is not None:
            class_weight = self.class_weights[target]
            focal_loss = focal_loss * class_weight
        
        # 应用针对性焦点权重（易混淆类别）
        focal_weight_target = self.focal_weights.to(target.device)[target]
        focal_loss = focal_loss * focal_weight_target
        
        return focal_loss.mean()


# ========== Focal Loss - 困难样本挖掘 ==========
class FocalLoss(nn.Module):
    """Focal Loss: 重点关注困难样本，特别是易混淆的表情类别"""
    def __init__(self, class_weights=None, alpha=0.25, gamma=2.0, smoothing=0.05):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.smoothing = smoothing
        self.class_weights = class_weights
    
    def forward(self, pred, target):
        ce_loss = F.cross_entropy(pred, target, reduction='none')
        p = torch.exp(-ce_loss)
        focal_weight = (1 - p) ** self.gamma
        focal_loss = self.alpha * focal_weight * ce_loss
        
        if self.class_weights is not None:
            class_weight = self.class_weights[target]
            focal_loss = focal_loss * class_weight
        
        return focal_loss.mean()


# ========== 加权标签平滑损失 ==========
class WeightedLabelSmoothingCrossEntropy(nn.Module):
    """加权标签平滑交叉熵损失 - 处理类别不平衡"""
    def __init__(self, class_weights=None, smoothing=0.1):
        super(WeightedLabelSmoothingCrossEntropy, self).__init__()
        self.smoothing = smoothing
        self.class_weights = class_weights
    
    def forward(self, pred, target):
        confidence = 1.0 - self.smoothing
        logprobs = F.log_softmax(pred, dim=-1)
        nll_loss = -logprobs.gather(dim=-1, index=target.unsqueeze(1))
        nll_loss = nll_loss.squeeze(1)
        smooth_loss = -logprobs.mean(dim=-1)
        loss = confidence * nll_loss + self.smoothing * smooth_loss
        
        if self.class_weights is not None:
            weights = self.class_weights[target]
            loss = loss * weights
        
        return loss.mean()


# ========== 增强版 Mini-Xception with CBAM 注意力 ==========
class Mini_Xception(nn.Module):
    """增强版 Mini-Xception：更深 + CBAM 注意力 + 更大容量
    
    关键改进：
    1. 集成 CBAM 注意力 - 聚焦面部关键区域
    2. 4个分离卷积块 - 更深的特征提取 (32->64->128->256->512)
    3. 5x5 entry 卷积 - 更大感受野
    4. Focal Loss - 聚焦易混淆的表情类别
    """
    def __init__(self, num_classes=NUM_CLASSES, dropout_rate=0.3):
        super(Mini_Xception, self).__init__()
        
        # Entry Flow: 初始卷积块 - 使用5x5卷积增加感受野
        self.entry = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        # 模块1: 32 -> 64 (带CBAM)
        self.block1 = nn.Sequential(
            self._make_separable_conv(32, 64),
            CBAM(64, reduction=8),  # 添加CBAM注意力 - 关键！
            nn.MaxPool2d(3, stride=2, padding=1)
        )
        
        # 模块2: 64 -> 128 (带CBAM)
        self.block2 = nn.Sequential(
            self._make_separable_conv(64, 128),
            CBAM(128, reduction=8),
            nn.MaxPool2d(3, stride=2, padding=1)
        )
        
        # 模块3: 128 -> 256 (带CBAM)
        self.block3 = nn.Sequential(
            self._make_separable_conv(128, 256),
            CBAM(256, reduction=8),
            nn.MaxPool2d(3, stride=2, padding=1)
        )
        
        # 模块4: 256 -> 512 (带CBAM) - 额外增加的容量
        self.block4 = nn.Sequential(
            self._make_separable_conv(256, 512),
            CBAM(512, reduction=8),
            nn.MaxPool2d(3, stride=2, padding=1)
        )
        
        # 全局平均池化
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        
        # 分类器 - 保持足够容量
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(256, num_classes)
        )
    
    def _make_separable_conv(self, in_channels, out_channels):
        """构建深度可分离卷积块 - Xception的核心"""
        return nn.Sequential(
            # 第一个深度可分离卷积
            nn.Conv2d(in_channels, in_channels, kernel_size=3, 
                     padding=1, groups=in_channels, bias=False),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            # 第二个深度可分离卷积
            nn.Conv2d(out_channels, out_channels, kernel_size=3,
                     padding=1, groups=out_channels, bias=False),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.entry(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


# ========== 数据增强与预处理 ==========
def get_train_transform():
    """训练集数据增强 - 强化版本（针对表情识别的关键特征）"""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((48, 48)),
        # 几何增强（更强力度 - 表情需要更大的变化覆盖）
        transforms.RandomRotation(15),  # 增加到15度
        transforms.RandomAffine(degrees=0, translate=(0.15, 0.15), scale=(0.85, 1.15)),  # 更大的平移和缩放
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply([
            transforms.RandomResizedCrop(48, scale=(0.9, 1.0), ratio=(0.9, 1.1))
        ], p=0.35),  # 提高概率
        # 纹理增强（重点突出表情关键特征）
        transforms.RandomApply([
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.8))
        ], p=0.5),  # 提高概率
        transforms.RandomApply([
            transforms.RandomAdjustSharpness(sharpness_factor=2.0)  # 更强的锐化
        ], p=0.4),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),  # 增加对比度影响
        transforms.ToTensor(),
        # 中度随机擦除 - 防止过度依赖单一特征
        transforms.RandomErasing(p=0.1, scale=(0.02, 0.08), ratio=(0.3, 3.3)),  # 提高p到0.1
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

def get_val_transform():
    """验证/测试预处理"""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((48, 48)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])


class ImageEmotionDataset(Dataset):
    """图像情感数据集类"""
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path)
            label = self.labels[idx]
            if self.transform:
                image = self.transform(image)
            return image, label
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            return torch.zeros(1, 48, 48), self.labels[idx]


# ========== 训练与评估 ==========
def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler,
                num_epochs=50, save_path='best_model.pth', l2_lambda=0.0, patience=15):
    """训练模型 - 更长训练与耐心"""
    best_acc = 0.0
    patience_counter = 0
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            # 可选 L2 正则（默认关闭）
            if l2_lambda > 0:
                l2_reg = torch.tensor(0.).to(DEVICE)
                for param in model.parameters():
                    l2_reg += torch.norm(param)
                loss = loss + l2_lambda * l2_reg
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            # OneCycleLR 在每个 batch 更新
            if isinstance(scheduler, optim.lr_scheduler.OneCycleLR):
                scheduler.step()

            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
            if (batch_idx + 1) % 50 == 0:
                print(f'  Batch [{batch_idx+1}/{len(train_loader)}], '
                      f'Loss: {running_loss/(batch_idx+1):.4f}, '
                      f'Acc: {100*correct/total:.2f}%')

        if not isinstance(scheduler, optim.lr_scheduler.OneCycleLR):
            scheduler.step()

        epoch_loss = running_loss / len(train_loader)
        epoch_acc = correct / total * 100

        print(f'\nEpoch {epoch+1}/{num_epochs}:')
        print(f'  Train Loss: {epoch_loss:.4f}, Train Acc: {epoch_acc:.2f}%')
        print(f'  Learning Rate: {optimizer.param_groups[0]["lr"]:.6f}')

        # 验证阶段
        model.eval()
        val_acc, val_preds, val_labels = evaluate_model(model, val_loader)
        print(f'  Val Acc: {val_acc:.2f}%')

        # 保存最好的模型
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
            }, save_path)
            print(f'  ✓ Saved best model with accuracy: {best_acc:.2f}%')
            patience_counter = 0
        else:
            patience_counter += 1
            print(f'  Early stopping counter: {patience_counter}/{patience}')
            
        if patience_counter >= patience:
            print(f'\n⚠ Early stopping triggered after {epoch+1} epochs')
            print(f'  Best validation accuracy: {best_acc:.2f}%')
            break

    print(f'\n{"="*50}')
    print(f'Training completed! Best Validation Accuracy: {best_acc:.2f}%')
    print(f'{"="*50}\n')
    return best_acc


def evaluate_model(model, val_loader):
    """在验证集上评估模型性能 - 返回预测和标签用于混淆矩阵"""
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return correct / total * 100, all_preds, all_labels


# ========== TTA增强集成模型 ==========
class TTAEnsembleModel:
    """TTA + 软投票集成模型"""
    def __init__(self, models, tta_transforms=None):
        self.models = models
        for model in self.models:
            model.eval()
        
        if tta_transforms is None:
            self.tta_transforms = self._default_tta_transforms()
        else:
            self.tta_transforms = tta_transforms
    
    def _default_tta_transforms(self):
        return [
            lambda x: x,
            lambda x: torch.flip(x, dims=[3]),
            lambda x: transforms.functional.rotate(x, angle=5),
            lambda x: transforms.functional.rotate(x, angle=-5),
        ]
    
    def predict(self, inputs):
        all_probs = []
        
        with torch.no_grad():
            for model in self.models:
                model_probs = []
                for tta_fn in self.tta_transforms:
                    augmented = tta_fn(inputs)
                    outputs = model(augmented)
                    probs = F.softmax(outputs, dim=1)
                    model_probs.append(probs)
                avg_model_prob = torch.stack(model_probs).mean(dim=0)
                all_probs.append(avg_model_prob)
        
        final_probs = torch.stack(all_probs).mean(dim=0)
        return torch.argmax(final_probs, dim=1)


# ========== 交叉验证 ==========
def run_cross_validation(n_splits=2, num_epochs=50, batch_size=64):
    """交叉验证训练"""
    image_paths = []
    labels = []
    
    print("Loading training data...")
    for idx, class_name in enumerate(CLASS_NAMES):
        class_folder = os.path.join(TRAIN_DIR, class_name)
        class_files = [f for f in os.listdir(class_folder) if f.endswith(('.png', '.jpg', '.jpeg'))]
        print(f"  Class {class_name}: {len(class_files)} images")
        for filename in class_files:
            image_paths.append(os.path.join(class_folder, filename))
            labels.append(idx)
    
    print(f"\nTotal images loaded: {len(image_paths)}")
    
    class_weights = compute_class_weight('balanced', classes=np.unique(labels), y=labels)
    class_weights = torch.FloatTensor(class_weights).to(DEVICE)
    print(f"\nClass weights for imbalance:")
    for i, (name, weight) in enumerate(zip(CLASS_NAMES, class_weights)):
        print(f"  {name}: {weight:.3f}")
    
    print(f"\nStarting {n_splits}-fold cross validation...")
    print("=" * 50 + "\n")
    
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    fold_models = []
    fold_accuracies = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(image_paths, labels)):
        print(f"\n{'='*50}")
        print(f"FOLD {fold+1}/{n_splits}")
        print(f"{'='*50}")
        
        train_paths = [image_paths[i] for i in train_idx]
        train_labels = [labels[i] for i in train_idx]
        val_paths = [image_paths[i] for i in val_idx]
        val_labels = [labels[i] for i in val_idx]
        
        print(f"Train samples: {len(train_paths)}, Val samples: {len(val_paths)}")
        
        train_dataset = ImageEmotionDataset(train_paths, train_labels, transform=get_train_transform())
        val_dataset = ImageEmotionDataset(val_paths, val_labels, transform=get_val_transform())
        
        sample_weights = [class_weights[label].item() for label in train_labels]
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler,
                                 num_workers=0, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, 
                               num_workers=0, pin_memory=True)

        model = Mini_Xception(num_classes=NUM_CLASSES, dropout_rate=0.3).to(DEVICE)
        
        if fold == 0:
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"\nModel Parameters:")
            print(f"  Total: {total_params:,}")
            print(f"  Trainable: {trainable_params:,}\n")

        criterion = AdaptiveFocalLoss(
            class_weights=class_weights, 
            alpha=0.25, 
            gamma=2.0, 
            smoothing=0.05,
            focal_weights=torch.tensor([1.0, 1.5, 0.7, 1.5, 1.0, 1.0]).to(DEVICE)
        )
        
        # 增大学习率 - 从头训练需要更强驱动力
        optimizer = optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-5)
        
        steps_per_epoch = len(train_loader)
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=8e-3,  # 进一步增加到 8e-3 以确保充分的学习驱动力
            epochs=num_epochs,
            steps_per_epoch=steps_per_epoch,
            pct_start=0.3,
            anneal_strategy='cos',
            div_factor=4,  # 降至4，使初始 lr = 8e-3/4 = 2e-3
            final_div_factor=1e4,
            three_phase=True
        )

        save_path = os.path.join(OUT_DIR, f'best_model_fold{fold+1}.pth')
        best_acc = train_model(
            model,
            train_loader,
            val_loader,
            criterion,
            optimizer,
            scheduler,
            num_epochs=num_epochs,
            save_path=save_path,
            l2_lambda=0.0,
            patience=15
        )
        
        fold_accuracies.append(best_acc)
        
        checkpoint = torch.load(save_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        fold_models.append(model)
        
        # 重新评估验证集以获取预测结果（用于混淆矩阵）
        print(f'\nGenerating confusion matrix for Fold {fold+1}...')
        final_val_acc, val_preds, val_labels = evaluate_model(model, val_loader)
        
        # 绘制混淆矩阵
        cm = confusion_matrix(val_labels, val_preds)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                    cbar_kws={'label': 'Count'})
        plt.title(f'Fold {fold+1} - Confusion Matrix (Val Acc: {best_acc:.2f}%)')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        cm_path = os.path.join(OUT_DIR, f'confusion_matrix_fold{fold+1}.png')
        plt.savefig(cm_path, dpi=100, bbox_inches='tight')
        plt.close()
        print(f'  ✓ Confusion matrix saved: {cm_path}')
        
        # 打印分类报告
        print(f'\nClassification Report - Fold {fold+1}:')
        print(classification_report(val_labels, val_preds, target_names=CLASS_NAMES, digits=4))
    
    print(f"\n{'='*50}")
    print("CROSS VALIDATION RESULTS")
    print(f"{'='*50}")
    for i, acc in enumerate(fold_accuracies):
        print(f"Fold {i+1}: {acc:.2f}%")
    print(f"Mean Accuracy: {np.mean(fold_accuracies):.2f}% ± {np.std(fold_accuracies):.2f}%")
    print(f"{'='*50}\n")
    
    return fold_models, fold_accuracies


# ========== 生成CSV文件 ==========
def generate_submission(fold_models=None, use_ensemble=True, use_tta=True):
    """生成提交CSV文件 - 保持原顺序"""
    print("\nGenerating predictions for test set...")
    
    original_submission_path = r"E:\MLtask_3\neu-image-emotion-classification\submission.csv"
    if os.path.exists(original_submission_path):
        original_df = pd.read_csv(original_submission_path)
        ordered_ids = original_df['ID'].tolist()
        print(f"Loaded ID order from original submission.csv ({len(ordered_ids)} images)")
    else:
        print("Warning: Original submission.csv not found, using alphabetical order")
        ordered_ids = None
    
    if fold_models is None or not use_ensemble:
        model = Mini_Xception(num_classes=NUM_CLASSES).to(DEVICE)
        checkpoint = torch.load(os.path.join(OUT_DIR, 'best_model_fold1.pth'))
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        ensemble = None
    else:
        if use_tta:
            ensemble = TTAEnsembleModel(fold_models)
            print(f"Using TTA + soft-voting ensemble of {len(fold_models)} models")
            print(f"TTA augmentations: 4 (original, h-flip, rotate±5°)")
        else:
            class SimpleEnsemble:
                def __init__(self, models):
                    self.models = models
                    for m in self.models:
                        m.eval()
                def predict(self, inputs):
                    all_probs = []
                    with torch.no_grad():
                        for model in self.models:
                            outputs = model(inputs)
                            probs = F.softmax(outputs, dim=1)
                            all_probs.append(probs)
                    avg_probs = torch.stack(all_probs).mean(dim=0)
                    return torch.argmax(avg_probs, dim=1)
            ensemble = SimpleEnsemble(fold_models)
            print(f"Using soft-voting ensemble of {len(fold_models)} models (no TTA)")

    test_files = [f for f in os.listdir(TEST_DIR) if f.endswith(('.png', '.jpg', '.jpeg'))]
    
    if ordered_ids is not None:
        test_files_set = set(test_files)
        test_files = [img_id for img_id in ordered_ids if img_id in test_files_set]
        if len(test_files) != len(ordered_ids):
            print(f"Warning: ID count mismatch. Original: {len(ordered_ids)}, Found: {len(test_files)}")
    else:
        test_files = sorted(test_files)
    
    test_image_paths = [os.path.join(TEST_DIR, filename) for filename in test_files]
    
    test_dataset = ImageEmotionDataset(test_image_paths, [0] * len(test_image_paths), 
                                      transform=get_val_transform())
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=0)

    predictions = []
    
    with torch.no_grad():
        for inputs, _ in test_loader:
            inputs = inputs.to(DEVICE)
            
            if ensemble:
                preds = ensemble.predict(inputs)
            else:
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
            
            predictions.extend(preds.cpu().numpy())
    
    results = []
    for img_id, emotion_label in zip(test_files, predictions):
        results.append({
            'ID': img_id,
            'Emotion': int(emotion_label)
        })
    
    submission_df = pd.DataFrame(results)
    csv_path = os.path.join(OUT_DIR, 'submission_minixception_v3_tta.csv')
    submission_df.to_csv(csv_path, index=False)
    
    print(f'\n✓ Submission file generated: {csv_path}')
    print(f'  Total predictions: {len(results)}')
    print(f'  Format: ID,Emotion (numeric labels 0-5)')
    print(f'  Emotion distribution:')
    
    emotion_counts = submission_df['Emotion'].value_counts().sort_index()
    for emotion_idx in range(NUM_CLASSES):
        count = emotion_counts.get(emotion_idx, 0)
        print(f'    {emotion_idx} ({CLASS_NAMES[emotion_idx]}): {count}')


# ========== 主程序 ==========
if __name__ == '__main__':
    print(f"\n" + "="*50)
    print("Mini-Xception Enhanced v2 (CBAM + Adaptive Focal Loss)")
    print("="*50 + "\n")
    
    N_SPLITS = 2
    NUM_EPOCHS = 50
    BATCH_SIZE = 64
    USE_ENSEMBLE = True
    USE_TTA = True
    PATIENCE = 150
    DROPOUT = 0.3  # 统一 Dropout 为 0.3
    MAX_LR = 8e-3  # 增至 8e-3
    WEIGHT_DECAY = 1e-5
    L2_LAMBDA = 0.0
    
    print(f"Configuration:")
    print(f"  Device: {DEVICE}")
    print(f"  Cross-validation folds: {N_SPLITS}")
    print(f"  Max epochs per fold: {NUM_EPOCHS} (early stop patience={PATIENCE})")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Model ensemble: {USE_ENSEMBLE}")
    print(f"  TTA: {USE_TTA}")
    print(f"  Dropout: {DROPOUT}")
    print(f"  Max LR (OneCycle): {MAX_LR}")
    print(f"  Weight Decay: {WEIGHT_DECAY}")
    print(f"  L2 Lambda: {L2_LAMBDA}\n")
    
    print(f"🚀 Enhanced Model Features (核心改进):")
    print(f"  🔥 CBAM Attention (4个块) - 聚焦眼睛、嘴巴等关键区域")
    print(f"  🔥 Adaptive Focal Loss - 针对 Fear(1.5x) 和 Sad(1.5x) 加权")
    print(f"  🔥 更深架构 - 4个分离卷积块 (32->64->128->256->512)")
    print(f"  🔥 5x5 Entry Conv - 更大感受野捕捉细微表情")
    print(f"  🔥 大学习率 - max_lr=8e-3, initial_lr=2e-3 (充分的学习驱动力)")
    print(f"  🔥 强数据增强 - rotation 15°, translate 0.15, RandomErasing p=0.1")
    print(f"  🔥 统一 Dropout - 模型初始化和训练均为 0.3")
    print(f"  ✓ 深度可分离卷积 - 参数效率高")
    print(f"  ✓ 两层分类器 (512->256->classes)")
    print(f"  ✓ 类别不平衡处理 - 加权采样 + 加权损失")
    print(f"  ✓ 混淆矩阵可视化 - 诊断易混淆类别")
    print(f"  ✓ 分类报告 - 每个情绪的精准度/召回率")
    print(f"  ✓ Gradient Clipping")
    print(f"  ✓ TTA (4 augmentations) + Soft Voting Ensemble\n")
    
    print(f"关键修复:")
    print(f"  ✅ Dropout率统一为0.3（之前不一致）")
    print(f"  ✅ 学习率提升：max=8e-3, initial=2e-3（更强学习驱动）")
    print(f"  ✅ 自适应焦点损失：Fear/Sad权重1.5倍（针对性优化）")
    print(f"  ✅ 分类器输入确认：512维特征->256维隐层\n")
    
    print(f"预期改进:")
    print(f"  • 从 64% -> 68-72% 训练准确率 (+4-8%)")
    print(f"  • 从 61% -> 65-69% 验证准确率 (+4-8%)")
    print(f"  • CBAM + 焦点损失：+2-3%")
    print(f"  • 学习率优化：+1-2%")
    print(f"  • 易混淆类别改善：Fear/Sad 各 +3-5%\n")
    
    fold_models, fold_accs = run_cross_validation(
        n_splits=N_SPLITS,
        num_epochs=NUM_EPOCHS,
        batch_size=BATCH_SIZE
    )
    
    generate_submission(
        fold_models if USE_ENSEMBLE else None,
        use_ensemble=USE_ENSEMBLE,
        use_tta=USE_TTA
    )
    
    print("\n" + "="*50)
    print("All tasks completed successfully!")
    print("="*50 + "\n")
