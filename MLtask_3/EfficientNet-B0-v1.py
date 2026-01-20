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
OUT_DIR = r"E:\MLtask_3\output_effnetb0_v1"
os.makedirs(OUT_DIR, exist_ok=True)

# 类别标签
CLASS_NAMES = ["Angry", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
NUM_CLASSES = len(CLASS_NAMES)

# ========== 加权标签平滑损失 ==========
class WeightedLabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, class_weights=None, smoothing=0.1):
        super().__init__()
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

# ========== EfficientNet-B0 模型 ==========
class EfficientNetB0Emotion(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, dropout_rate=0.1):
        super().__init__()
        backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(backbone.classifier[1].in_features, num_classes)
    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.classifier(x)
        return x

# ========== 数据增强与预处理 ==========
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = 112

# corner_erasing（与ResNet18 v4一致）
def corner_erasing(img, p=0.1, max_frac=0.25):
    if random.random() > p:
        return img
    img = img.clone()
    C, H, W = img.shape
    eh = int(H * random.uniform(0.12, max_frac))
    ew = int(W * random.uniform(0.18, max_frac))
    corners = [(0, 0), (0, W-ew), (H-eh, 0), (H-eh, W-ew)]
    y0, x0 = random.choice(corners)
    img[:, y0:y0+eh, x0:x0+ew] = 0
    return img

def get_train_transform():
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomRotation(10),
        transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.95, 1.05)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply([transforms.RandomAutocontrast()], p=0.15),
        transforms.RandomApply([transforms.RandomEqualize()], p=0.1),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: corner_erasing(x, p=0.1)),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

def get_val_transform():
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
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
                acc_str = "N/A" if total == 0 else f"{100*correct/total:.2f}%"
                print(f'  Batch [{batch_idx+1}/{len(train_loader)}], '
                      f'Loss: {running_loss/(batch_idx+1):.4f}, '
                      f'Acc: {acc_str}')
        if not isinstance(scheduler, optim.lr_scheduler.OneCycleLR):
            scheduler.step()
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 0.0 if total == 0 else correct / total * 100
        print(f'\nEpoch {epoch+1}/{num_epochs}:')
        print(f'  Train Loss: {epoch_loss:.4f}, Train Acc: {epoch_acc:.2f}%')
        print(f'  Learning Rate: {optimizer.param_groups[0]["lr"]:.6f}')
        val_acc, val_preds, val_labels = evaluate_model(model, val_loader)
        print(f'  Val Acc: {val_acc:.2f}%')
        try:
            import numpy as np
            label_dist = np.bincount(np.array(val_labels), minlength=NUM_CLASSES)
            pred_dist = np.bincount(np.array(val_preds), minlength=NUM_CLASSES)
            print(f'  Val label dist: {label_dist.tolist()}')
            print(f'  Val pred  dist: {pred_dist.tolist()}')
        except Exception as _e:
            print(f'  (debug dist print failed: {_e})')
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

# ========== 交叉验证 ==========
def run_cross_validation(n_splits=3, num_epochs=30, batch_size=64):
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
        counts = np.bincount(np.array(train_labels), minlength=NUM_CLASSES)
        inv = 1.0 / np.maximum(counts, 1)
        alpha = float(globals().get('SAMPLER_ALPHA', 0.5))
        class_w_sampler = inv ** alpha
        sample_weights = [class_w_sampler[label] for label in train_labels]
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, sampler=sampler,
            num_workers=2, pin_memory=True, persistent_workers=True
        )
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False,
            num_workers=2, pin_memory=True, persistent_workers=True
        )
        model = EfficientNetB0Emotion(num_classes=NUM_CLASSES, dropout_rate=DROPOUT).to(DEVICE)
        if fold == 0:
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"\nModel Parameters:")
            print(f"  Total: {total_params:,}")
            print(f"  Trainable: {trainable_params:,}\n")
        smoothing = 0.05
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
        print(f'\nGenerating confusion matrix for Fold {fold+1}...')
        final_val_acc, val_preds, val_labels = evaluate_model(model, val_loader)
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
def generate_submission(fold_models=None, use_ensemble=True):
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
        model = EfficientNetB0Emotion(num_classes=NUM_CLASSES, dropout_rate=DROPOUT).to(DEVICE)
        checkpoint = torch.load(os.path.join(OUT_DIR, 'best_model_fold1.pth'))
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        ensemble = None
    else:
        class SimpleEnsemble:
            def __init__(self, models):
                self.models = models
                for m in self.models:
                    m.eval()
            def predict_proba(self, inputs):
                all_probs = []
                with torch.no_grad():
                    for model in self.models:
                        outputs = model(inputs)
                        probs = F.softmax(outputs, dim=1)
                        all_probs.append(probs)
                avg_probs = torch.stack(all_probs).mean(dim=0)
                return avg_probs
            def predict(self, inputs):
                avg_probs = self.predict_proba(inputs)
                return torch.argmax(avg_probs, dim=1)
        ensemble = SimpleEnsemble(fold_models)
        print(f"Using soft-voting ensemble of {len(fold_models)} models (proba average)")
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
    # persistent_workers=True更快，但Kaggle notebook重跑有时会卡住，如遇问题可去掉该参数
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=True)
    predictions = []
    with torch.no_grad():
        for inputs, _ in test_loader:
            inputs = inputs.to(DEVICE)
            batch_preds = []
            if ensemble:
                probs = ensemble.predict_proba(inputs)
                preds = torch.argmax(probs, dim=1)
                batch_preds = preds.cpu().numpy().tolist()
            else:
                outputs = model(inputs)
                probs = F.softmax(outputs, dim=1)
                _, preds = torch.max(probs, 1)
                batch_preds = preds.cpu().numpy().tolist()
            predictions.extend(batch_preds)
    results = []
    for img_id, emotion_label in zip(test_files, predictions):
        results.append({
            'ID': img_id,
            'Emotion': int(emotion_label)
        })
    submission_df = pd.DataFrame(results)
    csv_path = os.path.join(OUT_DIR, 'submission_effnetb0_v1.csv')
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
    print("EfficientNet-B0 v1 - GPT定制")
    print("="*50 + "\n")
    N_SPLITS = 3
    NUM_EPOCHS = 30
    BATCH_SIZE = 64
    USE_ENSEMBLE = True
    PATIENCE = 8
    DROPOUT = 0.1
    MAX_LR = 1.5e-3
    WEIGHT_DECAY = 1e-5
    L2_LAMBDA = 0.0
    SAMPLER_ALPHA = 0.5
    # 保证全局参数在函数内可见（兼容globals().get()写法）
    globals()['MAX_LR'] = MAX_LR
    globals()['PATIENCE'] = PATIENCE
    globals()['SAMPLER_ALPHA'] = SAMPLER_ALPHA
    print(f"Configuration:")
    print(f"  Device: {DEVICE}")
    print(f"  Cross-validation folds: {N_SPLITS}")
    print(f"  Max epochs per fold: {NUM_EPOCHS} (early stop patience={PATIENCE})")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Model ensemble: {USE_ENSEMBLE}")
    print(f"  Dropout: {DROPOUT}")
    print(f"  Max LR (OneCycle): {MAX_LR}")
    print(f"  Weight Decay: {WEIGHT_DECAY}")
    print(f"  L2 Lambda: {L2_LAMBDA}")
    print(f"  Sampler alpha (tempered): {SAMPLER_ALPHA}")
    print(f"  Label Smoothing: 0.05\n")
    fold_models, fold_accs = run_cross_validation(
        n_splits=N_SPLITS,
        num_epochs=NUM_EPOCHS,
        batch_size=BATCH_SIZE
    )
    generate_submission(
        fold_models if USE_ENSEMBLE else None,
        use_ensemble=USE_ENSEMBLE
    )
    print("\n" + "="*50)
    print("All tasks completed successfully!")
    print("="*50 + "\n")
