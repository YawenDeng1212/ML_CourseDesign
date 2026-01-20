import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from sklearn.model_selection import StratifiedKFold
from PIL import Image
import pandas as pd
from torchvision.transforms import functional as TF

# 设置随机种子，确保结果可复现
SEED = 42
torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)

# GPU支持
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 设置路径
TRAIN_DIR = r"E:\MLtask_3\neu-image-emotion-classification\fer_data\train"  # 训练集路径
TEST_DIR = r"E:\MLtask_3\neu-image-emotion-classification\fer_data\test"    # 测试集路径
OUT_DIR = r"E:\MLtask_3\output"  # 输出路径
os.makedirs(OUT_DIR, exist_ok=True)

# 类别标签 - 按索引对应：0-愤怒，1-恐惧，2-快乐，3-悲伤，4-惊讶，5-中性
CLASS_NAMES = ["Angry", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
NUM_CLASSES = len(CLASS_NAMES)

# ========== 数据增强与预处理 ==========
def get_train_transform():
    """定义训练集数据增强 - 针对48x48灰度图"""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),  # 转为3通道以适配预训练模型
        transforms.Resize((224, 224)),  # 放大到224以适配ResNet50
        transforms.RandomHorizontalFlip(),  # 随机水平翻转
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # ImageNet归一化
    ])

def get_val_transform():
    """验证集的预处理：调整大小和归一化 - 针对48x48灰度图"""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),  # 转为3通道以适配预训练模型
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # ImageNet归一化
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
            image = Image.open(img_path)  # 直接加载，保持原始灰度格式
            label = self.labels[idx]

            if self.transform:
                image = self.transform(image)

            return image, label
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # 返回一个默认图像
            return torch.zeros(3, 224, 224), self.labels[idx]

# ========== 模型构建 ==========
class EmotionModel(nn.Module):
    """基于ResNet50的情感分类模型，添加注意力机制和dropout防止过拟合"""
    def __init__(self, num_classes=NUM_CLASSES):
        super(EmotionModel, self).__init__()
        
        # 使用ResNet50作为基础网络
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        
        # 获取ResNet50最后一层的输入特征数
        num_ftrs = self.backbone.fc.in_features
        
        # 替换分类头，添加dropout和BatchNorm
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_ftrs, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)

def tta_predict(model, x):
    # TTA: 原图+水平翻转，softmax概率平均
    with torch.no_grad():
        logits1 = model(x)
        logits2 = model(torch.flip(x, dims=[3]))
        probs1 = F.softmax(logits1, dim=1)
        probs2 = F.softmax(logits2, dim=1)
        probs = (probs1 + probs2) / 2
    return probs

# ========== 训练与评估 ==========
def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs=25):
    """训练模型并在每个epoch进行评估"""
    best_acc = 0.0
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        scheduler.step()

        epoch_loss = running_loss / len(train_loader)
        epoch_acc = correct / total * 100

        print(f'Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.2f}%')

        # 验证阶段
        model.eval()
        val_acc = evaluate_model(model, val_loader)
        print(f'Validation Accuracy: {val_acc:.2f}%')

        # 保存最好的模型
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(OUT_DIR, 'best_model.pth'))
            print(f'Saved best model with accuracy: {best_acc:.2f}%')

    print(f'Best Validation Accuracy: {best_acc:.2f}%')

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

# ========== 交叉验证 ==========
def run_cross_validation():
    """使用交叉验证训练并评估模型"""
    image_paths = []
    labels = []
    
    # 加载训练集数据
    print("Loading training data...")
    for idx, class_name in enumerate(CLASS_NAMES):
        class_folder = os.path.join(TRAIN_DIR, class_name)
        class_files = [f for f in os.listdir(class_folder) if f.endswith(('.png', '.jpg', '.jpeg'))]
        print(f"Class {class_name}: {len(class_files)} images")
        for filename in class_files:
            image_paths.append(os.path.join(class_folder, filename))
            labels.append(idx)
    
    print(f"Total images loaded: {len(image_paths)}")
    
    # 2折交叉验证
    skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=SEED)
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(image_paths, labels)):
        print(f"Fold {fold+1}/2")
        
        # 切分数据集
        train_paths = [image_paths[i] for i in train_idx]
        train_labels = [labels[i] for i in train_idx]
        val_paths = [image_paths[i] for i in val_idx]
        val_labels = [labels[i] for i in val_idx]
        
        train_dataset = ImageEmotionDataset(train_paths, train_labels, transform=get_train_transform())
        val_dataset = ImageEmotionDataset(val_paths, val_labels, transform=get_val_transform())
        
        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0)

        # 初始化模型
        model = EmotionModel().to(DEVICE)

        # 定义损失函数和优化器
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=1e-4)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

        # 训练模型
        train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs=10)

# ========== 生成CSV文件 ==========
def generate_submission():
    """生成提交CSV文件"""
    # 支持多fold/多模型融合（可扩展）
    model_paths = [os.path.join(OUT_DIR, f'best_model.pth')]
    models_list = []
    for path in model_paths:
        m = EmotionModel().to(DEVICE)
        m.load_state_dict(torch.load(path, map_location=DEVICE))
        m.eval()
        models_list.append(m)

    # 按官方 sample_submission 顺序输出
    sample_path = os.path.join(os.path.dirname(TEST_DIR), 'submission.csv')
    if os.path.exists(sample_path):
        sample_df = pd.read_csv(sample_path)
        ordered_ids = sample_df['ID'].tolist()
    else:
        ordered_ids = sorted([f for f in os.listdir(TEST_DIR) if f.endswith(('.png', '.jpg', '.jpeg'))])

    test_image_paths = [os.path.join(TEST_DIR, fname) for fname in ordered_ids]
    test_dataset = ImageEmotionDataset(test_image_paths, [0] * len(test_image_paths), transform=get_val_transform())
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    results = []
    idx = 0
    with torch.no_grad():
        for inputs, _ in test_loader:
            inputs = inputs.to(DEVICE)
            # 多模型softmax概率平均+TTA
            probs_sum = 0
            for m in models_list:
                probs_sum += tta_predict(m, inputs)
            probs = probs_sum / len(models_list)
            preds = torch.argmax(probs, dim=1)
            for pred in preds:
                results.append({
                    'ID': os.path.basename(test_image_paths[idx]),
                    'Category': CLASS_NAMES[pred.item()]
                })
                idx += 1

    submission_df = pd.DataFrame(results)
    submission_df.to_csv(os.path.join(OUT_DIR, 'submission.csv'), index=False)
    print(f'Submission file generated with {len(results)} predictions.')

# 运行交叉验证训练并生成最终预测
if __name__ == '__main__':
    run_cross_validation()
    generate_submission()