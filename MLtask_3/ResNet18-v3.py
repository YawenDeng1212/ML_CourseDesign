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
from PIL import Image
import pandas as pd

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
OUT_DIR = r"E:\MLtask_3\output_resnet18_v3"
os.makedirs(OUT_DIR, exist_ok=True)

# 类别标签 - 0:愤怒, 1:恐惧, 2:快乐, 3:悲伤, 4:惊讶, 5:中性
CLASS_NAMES = ["Angry", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
NUM_CLASSES = len(CLASS_NAMES)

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


# ========== ResNet18模型 (针对48x48优化) ==========
class ResNet18Emotion(nn.Module):
    """ResNet18情感分类模型 - 针对48x48灰度图优化
    
    v3 调整:
    1) 三层分类头 (512 -> 768 -> 256 -> num_classes)
    2) Dropout 保持 0.1
    3) stride=1 保留细节
    """
    def __init__(self, num_classes=NUM_CLASSES, dropout_rate=0.1):
        super(ResNet18Emotion, self).__init__()
        
        # 加载预训练ResNet18
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        
        # 第一层：1通道输入 + 5x5卷积（stride=1 保留细节）
        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=5, stride=1, padding=2, bias=False)
        
        num_ftrs = self.backbone.fc.in_features  # 512
        
        # 扩大分类器容量 (三层: 512 -> 768 -> 256 -> num_classes)
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(num_ftrs, 768),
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
        return self.backbone(x)


# ========== 数据增强与预处理 ==========
def get_train_transform():
    """训练集数据增强 - 平衡版本（添加轻度RandomErasing）"""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((48, 48)),
        # 几何增强（适度）
        transforms.RandomRotation(12),
        transforms.RandomAffine(degrees=0, translate=(0.12, 0.12), scale=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply([
            transforms.RandomResizedCrop(48, scale=(0.95, 1.0), ratio=(0.95, 1.05))
        ], p=0.25),
        # 纹理增强（适度）
        transforms.RandomApply([
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.6))
        ], p=0.4),
        transforms.RandomApply([
            transforms.RandomAdjustSharpness(sharpness_factor=1.5)
        ], p=0.3),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        # 添加轻度随机擦除防止过拟合
        transforms.RandomErasing(p=0.03, scale=(0.02, 0.05), ratio=(0.3, 3.3)),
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
        val_acc = evaluate_model(model, val_loader)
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
    """在验证集上评估模型性能"""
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

        model = ResNet18Emotion(num_classes=NUM_CLASSES, dropout_rate=0.1).to(DEVICE)
        
        if fold == 0:
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"\nModel Parameters:")
            print(f"  Total: {total_params:,}")
            print(f"  Trainable: {trainable_params:,}\n")

        criterion = WeightedLabelSmoothingCrossEntropy(class_weights=class_weights, smoothing=0.05)
        
        optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)
        
        steps_per_epoch = len(train_loader)
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=2.5e-3,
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
            patience=15
        )
        
        fold_accuracies.append(best_acc)
        
        checkpoint = torch.load(save_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        fold_models.append(model)
    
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
    csv_path = os.path.join(OUT_DIR, 'submission_resnet18_v3_tta.csv')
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
    print("ResNet18 v3 (Enhanced Capacity + Extended Training)")
    print("="*50 + "\n")
    
    N_SPLITS = 2
    NUM_EPOCHS = 50
    BATCH_SIZE = 64
    USE_ENSEMBLE = True
    USE_TTA = True
    PATIENCE = 15
    DROPOUT = 0.1
    MAX_LR = 2.5e-3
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
    
    print(f"v3 Improvements:")
    print(f"  ✓ Three-layer classifier (512->768->256->classes)")
    print(f"  ✓ Extended training (50 epochs, patience=15)")
    print(f"  ✓ Higher max_lr (2.5e-3 for better convergence)")
    print(f"  ✓ Light RandomErasing (p=0.03) for regularization")
    print(f"  ✓ Balanced augmentations (rotation 12°, translate 0.12)")
    print(f"  ✓ ResNet18 (pretrained)")
    print(f"  ✓ 5x5 entry conv (stride=1)")
    print(f"  ✓ Label Smoothing (0.05)")
    print(f"  ✓ OneCycleLR (three_phase)")
    print(f"  ✓ AdamW (weight_decay={WEIGHT_DECAY})")
    print(f"  ✓ Gradient Clipping")
    print(f"  ✓ Class Imbalance Handling")
    print(f"  ✓ TTA (4 augmentations)")
    print(f"  ✓ Soft Voting Ensemble\n")
    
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
