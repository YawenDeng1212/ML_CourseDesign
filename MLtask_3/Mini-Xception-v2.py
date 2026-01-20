import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
import torchvision.transforms.functional as TF
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix
from PIL import Image
import pandas as pd

# 设置随机种子，确保结果可复现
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
OUT_DIR = r"E:\MLtask_3\output_minixception_v2"
os.makedirs(OUT_DIR, exist_ok=True)

# 类别标签
CLASS_NAMES = ["Angry", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
NUM_CLASSES = len(CLASS_NAMES)

# 自定义轻量噪声，用于模拟压缩/水印干扰
class AddGaussianNoise(object):
    def __init__(self, mean=0.0, std=0.01):
        self.mean = mean
        self.std = std

    def __call__(self, tensor):
        noise = torch.randn_like(tensor) * self.std + self.mean
        return tensor + noise

# ========== 标签平滑损失 (加权) ==========
class ClassBalancedFocalLoss(nn.Module):
    """Class-balanced focal loss for multi-class
    alpha: per-class weights (Tensor on DEVICE)
    gamma: focusing parameter
    """
    def __init__(self, alpha=None, gamma=1.5):
        super(ClassBalancedFocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target):
        log_probs = F.log_softmax(pred, dim=-1)
        probs = log_probs.exp()
        target_log_probs = log_probs.gather(dim=-1, index=target.unsqueeze(1)).squeeze(1)
        target_probs = probs.gather(dim=-1, index=target.unsqueeze(1)).squeeze(1)
        focal_factor = (1.0 - target_probs).pow(self.gamma)
        if self.alpha is not None:
            alpha_t = self.alpha[target]
        else:
            alpha_t = 1.0
        loss = -alpha_t * focal_factor * target_log_probs
        return loss.mean()


# ========== 注意力模块 ==========
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attention = torch.cat([avg_out, max_out], dim=1)
        attention = self.conv(attention)
        return x * self.sigmoid(attention)


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.se_block = SEBlock(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.se_block(x)
        x = self.spatial_attention(x)
        return x


# ========== Mini-Xception主干 ==========
class SeparableConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False):
        super(SeparableConv2d, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding,
                                   groups=in_channels, bias=bias)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class XceptionBlock(nn.Module):
    def __init__(self, in_channels, out_channels, use_attention=True, stride=2):
        super(XceptionBlock, self).__init__()
        self.use_attention = use_attention
        self.stride = stride

        self.conv1 = SeparableConv2d(in_channels, out_channels)
        self.conv2 = SeparableConv2d(out_channels, out_channels)

        if use_attention:
            self.cbam = CBAM(out_channels, reduction=8)

        self.residual = nn.Sequential()
        if in_channels != out_channels:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )

        self.downsample = nn.MaxPool2d(3, stride=2, padding=1) if stride == 2 else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = self.residual(x)
        x = self.conv1(x)
        x = self.conv2(x)
        if self.use_attention:
            x = self.cbam(x)
        x = self.downsample(x)
        residual = self.downsample(residual)
        x = x + residual
        x = self.relu(x)
        return x


class MiniXception(nn.Module):
    """Mini-Xception - 48x48 + CBAM + 简化分类器
    v2 调整：减轻正则，默认 dropout 0.35
    """
    def __init__(self, num_classes=NUM_CLASSES, input_channels=1, dropout_rate=0.35):
        super(MiniXception, self).__init__()

        self.entry = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )

        self.block1 = XceptionBlock(32, 64, use_attention=True, stride=2)    # 48→24
        self.block2 = XceptionBlock(64, 128, use_attention=True, stride=2)   # 24→12
        self.block3 = XceptionBlock(128, 256, use_attention=True, stride=2)  # 12→6
        self.block4 = XceptionBlock(256, 512, use_attention=True, stride=2)  # 6→3

        self.block5 = nn.Sequential(
            SeparableConv2d(512, 512),
            CBAM(512, reduction=8),
            SeparableConv2d(512, 512),
            CBAM(512, reduction=8)
        )

        self.gap = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.entry(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


# ========== 数据增强 ==========
def get_train_transform():
    """训练集数据增强 - 减弱强度版本"""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((48, 48)),
        # 轻微透视与低清晰度模拟（应对水印/压缩/角度偏移）
        transforms.RandomApply([
            transforms.RandomPerspective(distortion_scale=0.25, p=1.0)
        ], p=0.3),
        transforms.RandomRotation(20),
        transforms.RandomAffine(degrees=0, translate=(0.15, 0.15), scale=(0.85, 1.15)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply([
            transforms.RandomResizedCrop(48, scale=(0.9, 1.0), ratio=(0.9, 1.1))
        ], p=0.3),
        # 模拟压缩/模糊：下采样再上采样
        transforms.RandomApply([
            transforms.Compose([
                transforms.Resize((40, 40)),
                transforms.Resize((48, 48))
            ])
        ], p=0.15),
        transforms.RandomApply([
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.8))
        ], p=0.4),
        transforms.RandomApply([
            transforms.RandomAdjustSharpness(sharpness_factor=2)
        ], p=0.4),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        # 轻噪声，增强对水印/压缩的鲁棒性
        AddGaussianNoise(mean=0.0, std=0.01),
        transforms.RandomErasing(p=0.05, scale=(0.02, 0.1), ratio=(0.3, 3.3)),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])


def get_val_transform():
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((48, 48)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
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
            image = Image.open(img_path)
            label = self.labels[idx]
            if self.transform:
                image = self.transform(image)
            return image, label
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            return torch.zeros(1, 48, 48), self.labels[idx]


# ========== 训练与评估 ==========
def mixup_data(x, y, alpha=0.2):
    if alpha <= 0:
        return x, y, y, 1.0
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler,
                num_epochs=30, save_path='best_model.pth', l2_lambda=0.0, patience=8,
                use_mixup=True, mixup_alpha=0.2, mixup_prob=0.3):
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
            apply_mixup = use_mixup and random.random() < mixup_prob
            if apply_mixup:
                inputs, labels_a, labels_b, lam = mixup_data(inputs, labels, alpha=mixup_alpha)
                outputs = model(inputs)
                loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
            else:
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            if l2_lambda > 0:
                l2_reg = torch.tensor(0.).to(DEVICE)
                for param in model.parameters():
                    l2_reg += torch.norm(param)
                loss = loss + l2_lambda * l2_reg

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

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

        model.eval()
        val_acc = evaluate_model(model, val_loader)
        print(f'  Val Acc: {val_acc:.2f}%')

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
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total * 100


def predict_with_labels(model, data_loader):
    """返回预测与标签，用于混淆矩阵"""
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    return all_preds, all_labels


# ========== TTA + 软投票集成 ==========
class TTAEnsembleModel:
    def __init__(self, models, tta_transforms=None):
        self.models = models
        for m in self.models:
            m.eval()
        self.tta_transforms = tta_transforms or self._default_tta_transforms()

    def _default_tta_transforms(self):
        return [
            lambda x: x,
            lambda x: torch.flip(x, dims=[3]),
            lambda x: TF.rotate(x, angle=5),
            lambda x: TF.rotate(x, angle=-5),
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
def run_cross_validation(n_splits=3, num_epochs=30, batch_size=64, collect_confusion=False,
                        mixup_alpha=0.2, mixup_prob=0.3):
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
    for name, weight in zip(CLASS_NAMES, class_weights):
        print(f"  {name}: {weight:.3f}")

    print(f"\nStarting {n_splits}-fold cross validation...")
    print("=" * 50 + "\n")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    fold_models = []
    fold_accuracies = []
    all_val_preds = []
    all_val_labels = []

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

        model = MiniXception(num_classes=NUM_CLASSES, input_channels=1, dropout_rate=0.25).to(DEVICE)

        if fold == 0:
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"\nModel Parameters:")
            print(f"  Total: {total_params:,}")
            print(f"  Trainable: {trainable_params:,}\n")

        # focal alpha 使用类别权重的归一化版本
        alpha = class_weights / class_weights.sum()
        criterion = ClassBalancedFocalLoss(alpha=alpha, gamma=1.5)

        optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=3e-5)

        steps_per_epoch = len(train_loader)
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=2.0e-3,
            epochs=num_epochs,
            steps_per_epoch=steps_per_epoch,
            pct_start=0.3,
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
            patience=8,
            use_mixup=True,
            mixup_alpha=mixup_alpha,
            mixup_prob=mixup_prob
        )

        fold_accuracies.append(best_acc)

        checkpoint = torch.load(save_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        fold_models.append(model)

        # 收集验证集预测用于混淆矩阵
        if collect_confusion:
            preds, labels_true = predict_with_labels(model, val_loader)
            all_val_preds.extend(preds)
            all_val_labels.extend(labels_true)

    print(f"\n{'='*50}")
    print("CROSS VALIDATION RESULTS")
    print(f"{'='*50}")
    for i, acc in enumerate(fold_accuracies):
        print(f"Fold {i+1}: {acc:.2f}%")
    print(f"Mean Accuracy: {np.mean(fold_accuracies):.2f}% ± {np.std(fold_accuracies):.2f}%")
    print(f"{'='*50}\n")

    if collect_confusion and len(all_val_labels) > 0:
        cm = confusion_matrix(all_val_labels, all_val_preds, labels=list(range(NUM_CLASSES)))
        print("Confusion Matrix (counts):")
        print(cm)
        cm_norm = cm.astype(np.float32) / (cm.sum(axis=1, keepdims=True) + 1e-9)
        print("Confusion Matrix (row-normalized):")
        np.set_printoptions(precision=3, suppress=True)
        print(cm_norm)

    return fold_models, fold_accuracies


# ========== 生成CSV ==========
def generate_submission(fold_models=None, use_ensemble=True, use_tta=True):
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
        model = MiniXception(num_classes=NUM_CLASSES, input_channels=1).to(DEVICE)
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
            if use_ensemble:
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
    csv_path = os.path.join(OUT_DIR, 'submission_minixception_v2_tta.csv')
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
    print("Mini-Xception v2 (lighter regularization + TTA)")
    print("="*50 + "\n")

    N_SPLITS = 3
    NUM_EPOCHS = 30
    BATCH_SIZE = 64
    USE_ENSEMBLE = True
    USE_TTA = True
    PATIENCE = 8
    DROPOUT = 0.25
    MAX_LR = 2.0e-3
    WEIGHT_DECAY = 3e-5
    L2_LAMBDA = 0.0
    COLLECT_CONFUSION = True
    MIXUP_ALPHA = 0.2
    MIXUP_PROB = 0.3

    print("Configuration:")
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

    print("Optimizations:")
    print("  ✓ CBAM attention in Xception blocks")
    print("  ✓ Calmer Augmentations")
    print(f"  ✓ OneCycleLR (max_lr={MAX_LR}, div=25, three_phase)")
    print(f"  ✓ AdamW (weight_decay={WEIGHT_DECAY})")
    print("  ✓ Gradient Clipping")
    print("  ✓ Class Imbalance Handling")
    print("  ✓ Simplified Classifier (2-layer)")
    print(f"  ✓ MixUp (p={MIXUP_PROB}, alpha={MIXUP_ALPHA})")
    print("  ✓ TTA (4 augmentations)")
    print("  ✓ Soft Voting Ensemble\n")

    fold_models, fold_accs = run_cross_validation(
        n_splits=N_SPLITS,
        num_epochs=NUM_EPOCHS,
        batch_size=BATCH_SIZE,
        collect_confusion=COLLECT_CONFUSION,
        mixup_alpha=MIXUP_ALPHA,
        mixup_prob=MIXUP_PROB
    )

    generate_submission(
        fold_models if USE_ENSEMBLE else None,
        use_ensemble=USE_ENSEMBLE,
        use_tta=USE_TTA
    )

    print("\n" + "="*50)
    print("All tasks completed successfully!")
    print("="*50 + "\n")
