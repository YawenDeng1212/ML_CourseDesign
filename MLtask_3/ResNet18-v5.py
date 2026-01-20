import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms, models
from torchvision.transforms import InterpolationMode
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
OUT_DIR = r"E:\MLtask_3\output_resnet18_v5"
os.makedirs(OUT_DIR, exist_ok=True)

# 类别标签 - 0:愤怒, 1:恐惧, 2:快乐, 3:悲伤, 4:惊讶, 5:中性
CLASS_NAMES = ["Angry", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
NUM_CLASSES = len(CLASS_NAMES)

# ========== CBAM 注意力模块 ==========
class ChannelAttention(nn.Module):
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
    def __init__(self, num_classes=NUM_CLASSES, dropout_rate=0.1):
        super(ResNet18Emotion, self).__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.conv1 = backbone.conv1
        self.conv1.stride = (1, 1)
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = nn.Identity()
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.cbam1 = CBAM(64, reduction=16)
        self.cbam2 = CBAM(128, reduction=16)
        self.cbam3 = CBAM(256, reduction=16)
        self.cbam4 = CBAM(512, reduction=16)
        self.avgpool = backbone.avgpool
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
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.cbam1(x)
        x = self.layer2(x)
        x = self.cbam2(x)
        x = self.layer3(x)
        x = self.cbam3(x)
        x = self.layer4(x)
        x = self.cbam4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

# ========== EMA (Exponential Moving Average) ==========
class ModelEMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone().detach()
    def update(self, model):
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if name not in self.shadow:
                self.shadow[name] = param.data.clone().detach()
                continue
            new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
            self.shadow[name] = new_average.clone().detach()
    def apply_shadow(self, model):
        backup = {}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            backup[name] = param.data.clone().detach()
            if name not in self.shadow:
                self.shadow[name] = param.data.clone().detach()
            param.data.copy_(self.shadow[name])
        return backup
    def restore(self, model, backup):
        for name, param in model.named_parameters():
            if param.requires_grad and name in backup:
                param.data.copy_(backup[name])

# ========== 数据增强与预处理 ==========
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = 96

def corner_erasing(x, p=0.1, max_frac=0.25):
    # x: Tensor [C,H,W]
    if random.random() > p:
        return x
    C, H, W = x.shape
    eh = int(H * random.uniform(0.12, max_frac))
    ew = int(W * random.uniform(0.18, max_frac))
    corners = [(0, 0), (0, W-ew), (H-eh, 0), (H-eh, W-ew)]
    y0, x0 = random.choice(corners)
    x = x.clone()
    x[:, y0:y0+eh, x0:x0+ew] = 0
    return x

def get_train_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomRotation(10),
        transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.95, 1.05)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply([transforms.RandomAutocontrast()], p=0.15),
        transforms.RandomApply([transforms.RandomEqualize()], p=0.1),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: corner_erasing(x, p=0.1)),
        transforms.Lambda(lambda x: x.repeat(3, 1, 1)),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

def get_val_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.repeat(3, 1, 1)),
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
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert('L')
            label = self.labels[idx]
            if self.transform:
                image = self.transform(image)
            image = image if image.shape[0] == 3 else image.expand(3, -1, -1)
            return image, label
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            return torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE), self.labels[idx]


if __name__ == '__main__':
    print("\n" + "="*50)
    print("ResNet18 v5 Enhanced - GPT建议融合版")
    print("="*50 + "\n")

    N_SPLITS = 3
    NUM_EPOCHS = 30
    BATCH_SIZE = 64
    USE_EMA = True
    VALIDATE_WITH_EMA = True  # 训练和保存都用EMA
    MIXUP_ALPHA = 0.0
    USE_ENSEMBLE = True
    USE_TTA = True
    PATIENCE = 8
    DROPOUT = 0.1
    MAX_LR = 1.5e-3
    WEIGHT_DECAY = 1e-5
    L2_LAMBDA = 0.0
    SAMPLER_ALPHA = 0.7  # 推荐0.6~0.7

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
