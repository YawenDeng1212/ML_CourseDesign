import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from PIL import Image
import pandas as pd

# Seed
SEED = 42
torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# Device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# Paths
TRAIN_DIR = r"E:\MLtask_3\neu-image-emotion-classification\fer_data\train"
TEST_DIR = r"E:\MLtask_3\neu-image-emotion-classification\fer_data\test"
OUT_DIR = r"E:\MLtask_3\output_baseline"
os.makedirs(OUT_DIR, exist_ok=True)

# Classes
CLASS_NAMES = ["Angry", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
NUM_CLASSES = len(CLASS_NAMES)

# ---------------- Loss -----------------
class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1, class_weights=None):
        super().__init__()
        self.smoothing = smoothing
        self.class_weights = class_weights

    def forward(self, pred, target):
        confidence = 1.0 - self.smoothing
        logprobs = F.log_softmax(pred, dim=-1)
        nll_loss = -logprobs.gather(dim=-1, index=target.unsqueeze(1)).squeeze(1)
        smooth_loss = -logprobs.mean(dim=-1)
        loss = confidence * nll_loss + self.smoothing * smooth_loss
        if self.class_weights is not None:
            weights = self.class_weights[target]
            loss = loss * weights
        return loss.mean()

# ---------------- Model -----------------
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, dropout=0.4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 48 -> 24

            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 24 -> 12

            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 12 -> 6

            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 6 -> 3
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256 * 3 * 3, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# ---------------- Data -----------------
def get_train_transform():
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((48, 48)),
        transforms.RandomRotation(20),
        transforms.RandomAffine(degrees=0, translate=(0.15, 0.15), scale=(0.85, 1.15)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply([transforms.RandomResizedCrop(48, scale=(0.8, 1.0), ratio=(0.9, 1.1))], p=0.3),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.8))], p=0.4),
        transforms.RandomApply([transforms.RandomAdjustSharpness(sharpness_factor=2)], p=0.4),
        transforms.ColorJitter(brightness=0.4, contrast=0.4),
        transforms.ToTensor(),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.1), ratio=(0.3, 3.3)),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])


def get_val_transform():
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((48, 48)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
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

# ---------------- Train / Eval -----------------
def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs=25, save_path='best_baseline.pth'):
    best_acc = 0.0
    patience = 8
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
                print(f'  Batch [{batch_idx+1}/{len(train_loader)}], Loss: {running_loss/(batch_idx+1):.4f}, Acc: {100*correct/total:.2f}%')

        if not isinstance(scheduler, optim.lr_scheduler.OneCycleLR):
            scheduler.step()

        epoch_loss = running_loss / len(train_loader)
        epoch_acc = correct / total * 100
        val_acc = evaluate_model(model, val_loader)

        print(f"\nEpoch {epoch+1}/{num_epochs} | Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.2f}% | Val Acc: {val_acc:.2f}% | LR: {optimizer.param_groups[0]['lr']:.6f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
            }, save_path)
            patience_counter = 0
            print(f"  ✓ Saved best model: {best_acc:.2f}%")
        else:
            patience_counter += 1
            print(f"  Early stop counter: {patience_counter}/8")

        if patience_counter >= patience:
            print(f"\n⚠ Early stopping at epoch {epoch+1}, best val acc: {best_acc:.2f}%")
            break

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

# ---------------- CV -----------------
def run_cross_validation(n_splits=2, num_epochs=25, batch_size=64):
    image_paths, labels = [], []
    print("Loading training data...")
    for idx, class_name in enumerate(CLASS_NAMES):
        class_folder = os.path.join(TRAIN_DIR, class_name)
        files = [f for f in os.listdir(class_folder) if f.endswith(('.png', '.jpg', '.jpeg'))]
        print(f"  {class_name}: {len(files)}")
        for filename in files:
            image_paths.append(os.path.join(class_folder, filename))
            labels.append(idx)
    print(f"Total images: {len(image_paths)}")

    class_weights_np = compute_class_weight('balanced', classes=np.unique(labels), y=labels)
    class_weights = torch.FloatTensor(class_weights_np).to(DEVICE)
    for name, w in zip(CLASS_NAMES, class_weights_np):
        print(f"  weight[{name}]: {w:.3f}")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    fold_models, fold_accs = [], []

    for fold, (train_idx, val_idx) in enumerate(skf.split(image_paths, labels)):
        print(f"\n====== Fold {fold+1}/{n_splits} ======")
        train_paths = [image_paths[i] for i in train_idx]
        train_labels = [labels[i] for i in train_idx]
        val_paths = [image_paths[i] for i in val_idx]
        val_labels = [labels[i] for i in val_idx]

        train_dataset = ImageEmotionDataset(train_paths, train_labels, transform=get_train_transform())
        val_dataset = ImageEmotionDataset(val_paths, val_labels, transform=get_val_transform())

        sample_weights = [class_weights_np[l] for l in train_labels]
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=0, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

        model = SimpleCNN().to(DEVICE)
        criterion = LabelSmoothingCrossEntropy(smoothing=0.1, class_weights=class_weights)
        optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        steps_per_epoch = len(train_loader)
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=1e-3,
            epochs=num_epochs,
            steps_per_epoch=steps_per_epoch,
            pct_start=0.3,
            anneal_strategy='cos',
            div_factor=25,
            final_div_factor=1e4,
            three_phase=True
        )

        save_path = os.path.join(OUT_DIR, f'baseline_best_fold{fold+1}.pth')
        best_acc = train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs=num_epochs, save_path=save_path)
        fold_accs.append(best_acc)

        checkpoint = torch.load(save_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        fold_models.append(model)

    print("\nCross-val results:")
    for i, acc in enumerate(fold_accs):
        print(f"  Fold {i+1}: {acc:.2f}%")
    print(f"  Mean: {np.mean(fold_accs):.2f}% ± {np.std(fold_accs):.2f}%")
    return fold_models, fold_accs

# ---------------- Submission -----------------
def generate_submission(fold_models=None, use_ensemble=True):
    print("\nGenerating submission (baseline)...")
    original_submission_path = r"E:\MLtask_3\neu-image-emotion-classification\submission.csv"
    if os.path.exists(original_submission_path):
        ordered_ids = pd.read_csv(original_submission_path)['ID'].tolist()
        print(f"Loaded ID order from original submission.csv ({len(ordered_ids)})")
    else:
        ordered_ids = None
        print("Warning: original submission.csv not found, using alphabetical order")

    if fold_models is None or not use_ensemble:
        model = SimpleCNN().to(DEVICE)
        checkpoint = torch.load(os.path.join(OUT_DIR, 'baseline_best_fold1.pth'))
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        ensemble = None
    else:
        ensemble = fold_models
        for m in ensemble:
            m.eval()

    test_files = [f for f in os.listdir(TEST_DIR) if f.endswith(('.png', '.jpg', '.jpeg'))]
    if ordered_ids is not None:
        test_set = set(test_files)
        test_files = [img for img in ordered_ids if img in test_set]
    else:
        test_files = sorted(test_files)

    test_image_paths = [os.path.join(TEST_DIR, f) for f in test_files]
    test_dataset = ImageEmotionDataset(test_image_paths, [0]*len(test_image_paths), transform=get_val_transform())
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=0)

    preds_all = []
    with torch.no_grad():
        for inputs, _ in test_loader:
            inputs = inputs.to(DEVICE)
            if ensemble:
                # 软投票概率平均
                probs_sum = None
                for m in ensemble:
                    probs = F.softmax(m(inputs), dim=1)
                    probs_sum = probs if probs_sum is None else probs_sum + probs
                probs_avg = probs_sum / len(ensemble)
                preds = torch.argmax(probs_avg, dim=1)
            else:
                outputs = model(inputs)
                preds = torch.argmax(outputs, dim=1)
            preds_all.extend(preds.cpu().numpy())

    results = [{'ID': img_id, 'Emotion': int(label)} for img_id, label in zip(test_files, preds_all)]
    df = pd.DataFrame(results)
    out_csv = os.path.join(OUT_DIR, 'submission_baseline.csv')
    df.to_csv(out_csv, index=False)
    print(f"Saved submission to {out_csv}, total {len(results)} rows")
    return out_csv

# ---------------- Main -----------------
if __name__ == '__main__':
    print("\n" + "="*50)
    print("Simple CNN Baseline (2-fold)")
    print("="*50 + "\n")

    N_SPLITS = 2
    NUM_EPOCHS = 25
    BATCH_SIZE = 64

    print(f"Config: folds={N_SPLITS}, epochs={NUM_EPOCHS}, batch_size={BATCH_SIZE}\n")

    models, accs = run_cross_validation(n_splits=N_SPLITS, num_epochs=NUM_EPOCHS, batch_size=BATCH_SIZE)
    generate_submission(models, use_ensemble=True)

    print("\nDone.")
