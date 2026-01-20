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
OUT_DIR = r"E:\MLtask_3\output_resnet18_v4"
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
    """空间注意力模块 - 学习'哪里重要'(对面部情感关键区域很有效)"""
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
    """CBAM: Convolutional Block Attention Module (通道 + 空间注意力)"""
    def __init__(self, in_channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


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


# ========== ResNet18 + CBAM 模型 ==========
class ResNet18Emotion(nn.Module):
    """ResNet18情感分类模型 + CBAM注意力机制
    
    v4 Enhanced（GPT优化版，针对48x48小图）:
    1) 【关键】保留原始conv1（3通道->64）利用ImageNet预训练
    2) 【关键】去掉MaxPool（48x48不能过度下采样，保留眼睛/嘴角细节）
    3) 在每个残差层后插入 CBAM 注意力
    4) 三层分类头 (512 -> 768 -> 256 -> num_classes)
    5) Dropout 保持 0.1
    
    理论依据：
    - 48x48小图 + conv1(stride=2) + MaxPool(stride=2) = 12x12特征图（损失关键信息）
    - 去掉MaxPool后保持24x24，能保留眼睛、嘴角等微小形变
    - 3通道输入复用ImageNet第一层权重，预期+2-6%提升
    """
    def __init__(self, num_classes=NUM_CLASSES, dropout_rate=0.1):
        super(ResNet18Emotion, self).__init__()
        
        # 加载预训练ResNet18
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        
        # 【GPT建议1】保留原始conv1（3通道，利用预训练）并将 stride 改为 (1,1)
        # 直接修改 stride 可以保留预训练权重；不要在 except 中用随机初始化替换权重
        self.conv1 = backbone.conv1
        self.conv1.stride = (1, 1)
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        
        # 【GPT建议2】去掉MaxPool（48x48太小，保留细节）
        self.maxpool = nn.Identity()
        
        # ResNet18 的四个残差层
        self.layer1 = backbone.layer1  # 64 channels
        self.layer2 = backbone.layer2  # 128 channels
        self.layer3 = backbone.layer3  # 256 channels
        self.layer4 = backbone.layer4  # 512 channels
        
        # 在每个残差层后添加 CBAM 注意力
        self.cbam1 = CBAM(64, reduction=16)
        self.cbam2 = CBAM(128, reduction=16)
        self.cbam3 = CBAM(256, reduction=16)
        self.cbam4 = CBAM(512, reduction=16)
        
        self.avgpool = backbone.avgpool
        
        # 扩大分类器容量 (三层: 512 -> 768 -> 256 -> num_classes)
        self.fc = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(512, 768),
            nn.BatchNorm1d(768),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(768, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        # 初始卷积（保留预训练权重）
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)  # 现在是Identity，不下采样
        
        # 残差层 + CBAM 注意力
        x = self.layer1(x)
        x = self.cbam1(x)
        
        x = self.layer2(x)
        x = self.cbam2(x)
        
        x = self.layer3(x)
        x = self.cbam3(x)
        
        x = self.layer4(x)
        x = self.cbam4(x)
        
        # 全局池化与分类
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        
        return x


# ========== EMA (Exponential Moving Average) ==========
class ModelEMA:
    """Simple EMA for model weights. Usage: ema = ModelEMA(model, decay=0.999); ema.update(model)"""
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {}
        # initialize
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone().detach()

    def update(self, model):
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if name not in self.shadow:
                # 如果遇到新的参数名，初始化 shadow 为当前参数（避免断言失败）
                self.shadow[name] = param.data.clone().detach()
                continue
            new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
            self.shadow[name] = new_average.clone().detach()

    def apply_shadow(self, model):
        """Apply EMA weights to the model (store original in returned dict)."""
        backup = {}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            backup[name] = param.data.clone().detach()
            if name not in self.shadow:
                # 若 shadow 中没有该参数，先初始化为当前参数再复制（保持兼容性）
                self.shadow[name] = param.data.clone().detach()
            param.data.copy_(self.shadow[name])
        return backup

    def restore(self, model, backup):
        for name, param in model.named_parameters():
            if param.requires_grad and name in backup:
                param.data.copy_(backup[name])


# ========== 数据增强与预处理 ==========
# ImageNet标准归一化参数（GPT建议：复用预训练红利）
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# 可配置输入尺寸（建议 96 或 112；48 为原始）
IMAGE_SIZE = 96

def corner_erasing(img, p=0.25, max_frac=0.25):
    """角落擦除 - 模拟水印/遮挡（针对FER数据集的domain shift）
    
    Args:
        img: Tensor (C, H, W)
        p: 擦除概率
        max_frac: 最大擦除比例
    """
    if random.random() > p:
        return img
    C, H, W = img.shape
    eh = int(H * random.uniform(0.12, max_frac))
    ew = int(W * random.uniform(0.18, max_frac))
    # 选择四个角落之一（水印常见位置）
    corners = [(0, 0), (0, W-ew), (H-eh, 0), (H-eh, W-ew)]
    y0, x0 = random.choice(corners)
    img[:, y0:y0+eh, x0:x0+ew] = 0
    return img

def get_train_transform():
    """训练集数据增强 - 减弱版（保留关键几何，弱化重增强，利于提升 Fear/Sad）"""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        # 几何：小角度 + 小平移，去掉随机裁剪
        transforms.RandomRotation(10),
        transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.95, 1.05)),
        transforms.RandomHorizontalFlip(p=0.5),
        # 光照/对比度轻量化
        transforms.RandomApply([transforms.RandomAutocontrast()], p=0.15),
        transforms.RandomApply([transforms.RandomEqualize()], p=0.1),
        # 去掉强模糊/锐化/随机擦除，角落擦除降频
        transforms.ToTensor(),
        transforms.Lambda(lambda x: corner_erasing(x, p=0.1)),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

def get_val_transform():
    """验证/测试预处理 - 同样使用RGB 3通道 + ImageNet归一化"""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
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
            image = Image.open(img_path).convert('RGB')
            label = self.labels[idx]
            if self.transform:
                image = self.transform(image)
            return image, label
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            return torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE), self.labels[idx]


# ========== 训练与评估 ==========
def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler,
                num_epochs=30, save_path='best_model.pth', l2_lambda=0.0, patience=8):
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

            # 可选 MixUp（如果 model.mixup_alpha 存在且 > 0）
            mixup_active = bool(getattr(model, 'mixup_alpha', 0) and getattr(model, 'mixup_alpha', 0) > 0)
            if mixup_active:
                inputs_m, targets_a, targets_b, lam = mixup_data(inputs, labels, model.mixup_alpha)
                inputs_m, targets_a, targets_b = inputs_m.to(DEVICE), targets_a.to(DEVICE), targets_b.to(DEVICE)
                optimizer.zero_grad()
                outputs = model(inputs_m)
                loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)
            else:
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

            # 如果存在 EMA，更新它（在 optimizer.step() 之后）
            if hasattr(model, 'ema') and model.ema is not None:
                model.ema.update(model)
            
            # OneCycleLR 在每个 batch 更新
            if isinstance(scheduler, optim.lr_scheduler.OneCycleLR):
                scheduler.step()

            running_loss += loss.item()
            # MixUp 时不统计 hard-label accuracy，避免误导训练状态
            if not mixup_active:
                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
            
            if (batch_idx + 1) % 50 == 0:
                acc_str = "N/A" if total == 0 else f"{100*correct/total:.2f}%"
                print(f'  Batch [{batch_idx+1}/{len(train_loader)}], '
                    f'Loss: {running_loss/(batch_idx+1):.4f}, '
                    f'Acc: {acc_str}')

        if not isinstance(scheduler, optim.lr_scheduler.OneCycleLR):
            scheduler.step()

        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 0.0 if total == 0 else correct / total * 100

        print(f'\nEpoch {epoch+1}/{num_epochs}:')
        if total == 0:
            print(f'  Train Loss: {epoch_loss:.4f}, Train Acc: N/A (MixUp active)')
        else:
            print(f'  Train Loss: {epoch_loss:.4f}, Train Acc: {epoch_acc:.2f}%')
        print(f'  Learning Rate: {optimizer.param_groups[0]["lr"]:.6f}')

        # 验证阶段 - 如果有 EMA，按开关选择是否临时应用 EMA 权重进行评估
        model.eval()
        backup = None
        if hasattr(model, 'ema') and model.ema is not None and globals().get('VALIDATE_WITH_EMA', True):
            backup = model.ema.apply_shadow(model)

        val_acc, val_preds, val_labels = evaluate_model(model, val_loader)
        print(f'  Val Acc: {val_acc:.2f}%')
        # 调试：打印验证集标签/预测分布，快速判断是否塌缩到单类
        try:
            import numpy as np
            label_dist = np.bincount(np.array(val_labels), minlength=NUM_CLASSES)
            pred_dist = np.bincount(np.array(val_preds), minlength=NUM_CLASSES)
            print(f'  Val label dist: {label_dist.tolist()}')
            print(f'  Val pred  dist: {pred_dist.tolist()}')
        except Exception as _e:
            print(f'  (debug dist print failed: {_e})')

        # 恢复原始权重（如果之前替换过）
        if backup is not None:
            model.ema.restore(model, backup)

        # 保存最好的模型
        save_ema = bool(globals().get('VALIDATE_WITH_EMA', True))
        if val_acc > best_acc:
            best_acc = val_acc
            # 保存策略：验证用 EMA 时保存 EMA，否则保存原模型
            if save_ema and hasattr(model, 'ema') and model.ema is not None:
                backup2 = model.ema.apply_shadow(model)
                state_dict_to_save = model.state_dict()
                model.ema.restore(model, backup2)
            else:
                state_dict_to_save = model.state_dict()

            torch.save({
                'epoch': epoch,
                'model_state_dict': state_dict_to_save,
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


def mixup_data(x, y, alpha=0.2):
    """Returns mixed inputs, pairs of targets, and lambda"""
    if alpha <= 0:
        return x, y, y, 1.0
    lam = float(np.random.beta(alpha, alpha))
    batch_size = x.size()[0]
    index = torch.randperm(batch_size, device=x.device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, preds, y_a, y_b, lam):
    return lam * criterion(preds, y_a) + (1 - lam) * criterion(preds, y_b)


def evaluate_model(model, val_loader):
    """在验证集上评估模型性能"""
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


# ========== 增强 TTA 集成模型 ==========
class TTAEnsembleModel:
    """TTA + 软投票集成模型 - 增强版（8种TTA变换）"""
    def __init__(self, models, tta_transforms=None):
        self.models = models
        for model in self.models:
            model.eval()
        
        if tta_transforms is None:
            self.tta_transforms = self._enhanced_tta_transforms()
        else:
            self.tta_transforms = tta_transforms
    
    def _enhanced_tta_transforms(self):
        """增强 TTA 变换 - 8 种（保守：翻转/小旋转/轻亮度/对比度）"""
        def to01(x, mean_t, std_t):
            return torch.clamp(x * std_t + mean_t, 0.0, 1.0)

        def renorm(x01, mean_t, std_t):
            return torch.clamp((x01 - mean_t) / std_t, -3.0, 3.0)

        def adjust_brightness(x, factor, mean_t=None, std_t=None):
            x01 = to01(x, mean_t, std_t)
            return renorm(torch.clamp(x01 * factor, 0.0, 1.0), mean_t, std_t)

        def adjust_contrast(x, factor, mean_t=None, std_t=None):
            x01 = to01(x, mean_t, std_t)
            mean = x01.mean(dim=(2, 3), keepdim=True)
            x01 = (x01 - mean) * factor + mean
            x01 = torch.clamp(x01, 0.0, 1.0)
            return renorm(x01, mean_t, std_t)

        return [
            lambda x, mean_t=None, std_t=None: x,  # 原始
            lambda x, mean_t=None, std_t=None: torch.flip(x, dims=[3]),  # 水平翻转
            lambda x, mean_t=None, std_t=None: transforms.functional.rotate(x, angle=5),  # 旋转+5°
            lambda x, mean_t=None, std_t=None: transforms.functional.rotate(x, angle=-5),  # 旋转-5°
            lambda x, mean_t=None, std_t=None: adjust_brightness(x, 0.9, mean_t, std_t),
            lambda x, mean_t=None, std_t=None: adjust_brightness(x, 1.1, mean_t, std_t),
            lambda x, mean_t=None, std_t=None: adjust_contrast(x, 0.9, mean_t, std_t),
            lambda x, mean_t=None, std_t=None: adjust_contrast(x, 1.1, mean_t, std_t),
        ]
    
    def predict(self, inputs):
        final_probs = self.predict_proba(inputs)
        return torch.argmax(final_probs, dim=1)

    def predict_proba(self, inputs):
        all_probs = []
        device = inputs.device
        mean_t = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        std_t = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
        
        with torch.no_grad():
            for model in self.models:
                model_probs = []
                for tta_fn in self.tta_transforms:
                    augmented = tta_fn(inputs, mean_t=mean_t, std_t=std_t)
                    outputs = model(augmented)
                    probs = F.softmax(outputs, dim=1)
                    model_probs.append(probs)
                avg_model_prob = torch.stack(model_probs).mean(dim=0)
                all_probs.append(avg_model_prob)
        
            final_probs = torch.stack(all_probs).mean(dim=0)
            return final_probs


# ========== 交叉验证 ==========
def run_cross_validation(n_splits=3, num_epochs=30, batch_size=64):
    """交叉验证训练 - 默认3折"""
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
        
        # 关键改进：只用WeightedRandomSampler，loss不加权（避免双重矫正）
        # 【GPT建议3】单一矫正策略：只用Sampler，loss不加权
        counts = np.bincount(np.array(train_labels), minlength=NUM_CLASSES)
        inv = 1.0 / np.maximum(counts, 1)
        alpha = float(globals().get('SAMPLER_ALPHA', 0.5))
        class_w_sampler = inv ** alpha
        sample_weights = [class_w_sampler[label] for label in train_labels]
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler,
                                 num_workers=0, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, 
                               num_workers=0, pin_memory=True)

        model = ResNet18Emotion(num_classes=NUM_CLASSES, dropout_rate=0.1).to(DEVICE)
        # 初始化 EMA（可选），并附加到 model 上（由全局 USE_EMA 控制）
        ema_decay = 0.995
        try:
            if globals().get('USE_EMA', True):
                model.ema = ModelEMA(model, decay=ema_decay)
            else:
                model.ema = None
        except Exception:
            model.ema = None

        # 配置 MixUp 强度（由全局 MIXUP_ALPHA 控制）
        model.mixup_alpha = float(globals().get('MIXUP_ALPHA', 0.0))
        
        if fold == 0:
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"\nModel Parameters:")
            print(f"  Total: {total_params:,}")
            print(f"  Trainable: {trainable_params:,}\n")

        # 【GPT建议3】loss不加class_weights（避免Sampler+Loss双重矫正）
        smoothing = 0.02 if globals().get('MIXUP_ALPHA', 0.0) > 0 else 0.05
        criterion = WeightedLabelSmoothingCrossEntropy(class_weights=None, smoothing=smoothing)
        
        optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)
        
        steps_per_epoch = len(train_loader)
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=float(globals().get('MAX_LR', 1.5e-3)),
            epochs=num_epochs,
            steps_per_epoch=steps_per_epoch,
            pct_start=0.2,
            anneal_strategy='cos',
            div_factor=25,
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
            patience=globals().get('PATIENCE', 8)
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
        model = ResNet18Emotion(num_classes=NUM_CLASSES).to(DEVICE)
        checkpoint = torch.load(os.path.join(OUT_DIR, 'best_model_fold1.pth'))
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        ensemble = None
    else:
        if use_tta:
            ensemble = TTAEnsembleModel(fold_models)
            print(f"Using TTA + soft-voting ensemble of {len(fold_models)} models")
            print(f"TTA augmentations: 8 (original, h-flip, rotate±5°, slight brightness/contrast)")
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
            # 对每张图片做无效检测（在CPU上用原始像素）
            # 将 inputs 转回 numpy 图像来简单判断亮度/方差
            batch_preds = []
            if ensemble:
                # 使用概率以便低置信度兜底
                final_probs = ensemble.predict_proba(inputs)
                final_preds = torch.argmax(final_probs, dim=1)
                probs = final_probs
                batch_preds = final_preds.cpu().numpy().tolist()
            else:
                outputs = model(inputs)
                probs = F.softmax(outputs, dim=1)
                _, preds = torch.max(probs, 1)
                batch_preds = preds.cpu().numpy().tolist()

            # 低置信度或无效图像兜底处理
            # 为了判断无效图像，计算每张输入的亮度均值与拉普拉斯方差
            inputs_cpu = inputs.cpu()
            for i in range(inputs_cpu.size(0)):
                img = inputs_cpu[i]
                # 反归一化回 [0,1] 区间用于更稳定的亮度/方差检测
                img01 = img.clone()
                for c in range(3):
                    img01[c] = img01[c] * IMAGENET_STD[c] + IMAGENET_MEAN[c]
                img01 = img01.clamp(0.0, 1.0)
                mean = img01.mean().item()
                std = img01.std().item()
                # 建议阈值：mean < 0.05 或 std < 0.03 判定为无效图像
                invalid = (mean < 0.05) or (std < 0.03)

                # 如果 ensemble 可用，尝试获取置信度
                max_prob = None
                if probs is not None:
                    max_prob = probs[i].max().item()

                if invalid:
                    # 兜底为 Neutral（index 对应 5）
                    batch_preds[i] = 5
                elif max_prob is not None and max_prob < 0.25:
                    batch_preds[i] = 5

            preds = torch.tensor(batch_preds)
            
            predictions.extend(preds.cpu().numpy())
    
    results = []
    for img_id, emotion_label in zip(test_files, predictions):
        results.append({
            'ID': img_id,
            'Emotion': int(emotion_label)
        })
    
    submission_df = pd.DataFrame(results)
    csv_path = os.path.join(OUT_DIR, 'submission_resnet18_v4_cbam_tta.csv')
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
    print("\n" + "="*50)
    print("ResNet18 v4 Enhanced - GPT优化版")
    print("="*50 + "\n")
    
    N_SPLITS = 3
    NUM_EPOCHS = 30  # 方案1：延长训练观察收敛
    BATCH_SIZE = 64
    # 建议：如果显存不足，将 BATCH_SIZE 从 64 -> 32
    # 图像尺寸默认使用 IMAGE_SIZE（上面已设置为 96）
    USE_EMA = True
    VALIDATE_WITH_EMA = False  # 暂不使用 EMA 权重验证，观察原始模型表现
    MIXUP_ALPHA = 0.0  # 继续关闭 MixUp，先看基线
    USE_ENSEMBLE = True
    USE_TTA = True
    PATIENCE = 8
    DROPOUT = 0.1
    MAX_LR = 1.5e-3
    WEIGHT_DECAY = 1e-5
    L2_LAMBDA = 0.0
    SAMPLER_ALPHA = 0.5
    
    print(f"Configuration:")
    print(f"  Device: {DEVICE}")
    print(f"  Cross-validation folds: {N_SPLITS}")
    print(f"  Max epochs per fold: {NUM_EPOCHS} (early stop patience={PATIENCE})")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Model ensemble: {USE_ENSEMBLE}")
    print(f"  TTA: {USE_TTA} (8 variants: orig/hflip/±5°/brightness±10%/contrast±10%)")
    print(f"  Dropout: {DROPOUT}")
    print(f"  Max LR (OneCycle): {MAX_LR}")
    print(f"  Weight Decay: {WEIGHT_DECAY}")
    print(f"  L2 Lambda: {L2_LAMBDA}")
    print(f"  Validate with EMA: {VALIDATE_WITH_EMA}")
    print(f"  Sampler alpha (tempered): {SAMPLER_ALPHA}")
    smoothing_main = 0.02 if MIXUP_ALPHA > 0 else 0.05
    print(f"  Label Smoothing: {smoothing_main} (auto: 0.02 if MixUp on else 0.05)\n")
    
    print(f"🚀 GPT诊断 - 4个关键突破点:")
    print(f"  【修复1】灰度→RGB 3通道 + ImageNet归一化")
    print(f"    ├─ 完整保留预训练conv1权重（原v4自定义1ch conv1浪费50%+预训练红利）")
    print(f"    └─ 预期提升: +2-4% (最关键！)")
    print(f"  【修复2】去掉MaxPool (nn.Identity)")
    print(f"    ├─ 48x48小图避免过度下采样（conv1 stride=2 + MaxPool stride=2 = 12x12）")
    print(f"    ├─ 保留24x24特征图，保护眼睛/嘴角细微形变")
    print(f"    └─ 预期提升: +1-2% (对Fear/Sad关键)")
    print(f"  【修复3】单一矫正策略（Sampler OR Loss，不叠加）")
    print(f"    ├─ 只用WeightedRandomSampler，loss不加class_weights")
    print(f"    ├─ 避免训练目标被双重加权扭曲")
    print(f"    └─ 预期提升: +0.5-1.5% (稳定训练)")
    print(f"  【修复4】FER针对性增强")
    print(f"    ├─ 角落擦除 CornerErasing - 模拟水印/遮挡")
    print(f"    ├─ AutoContrast/Equalize - 处理光照/对比度变化")
    print(f"    └─ 预期提升: +0.5-1% (贴近真实脏数据)\n")
    
    print(f"📊 预期性能突破:")
    print(f"  原v4（CBAM Only）: Train 73%, Val 64% (上限被卡)")
    print(f"  新v4（GPT修复）: Train 76-80%, Val 68-72%")
    print(f"  总提升: +4-8% (主要来自预训练适配+保留细节)\n")
    
    print(f"🎯 短板类别目标（基于原v4 Fold2报告）:")
    print(f"  Fear: F1=0.49 (Recall=0.46) → 目标 Recall +0.05")
    print(f"  Sad:  F1=0.51 (Recall=0.46) → 目标 Recall +0.05")
    print(f"  策略: MaxPool移除对细微表情最有效\n")
    
    print(f"✓ 保留增强:")
    print(f"  • CBAM Attention (4层)")
    print(f"  • 2-Fold Cross Validation")
    print(f"  • TTA (8 augmentations: orig/hflip/±5°/brightness±10%/contrast±10%)")
    print(f"  • Three-layer classifier (512→768→256→6)")
    print(f"  • Label Smoothing (auto: 0.02 if MixUp on else 0.05)")
    print(f"  • OneCycleLR (three_phase)")
    print(f"  • 混淆矩阵 + 分类报告\n")
    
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
