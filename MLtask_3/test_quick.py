import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image

# 设置随机种子
SEED = 42
torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)

# GPU支持
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# 设置路径
TRAIN_DIR = r"E:\MLtask_3\neu-image-emotion-classification\fer_data\train"
OUT_DIR = r"E:\MLtask_3\output"
os.makedirs(OUT_DIR, exist_ok=True)

# 类别标签
CLASS_NAMES = ["Angry", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
NUM_CLASSES = len(CLASS_NAMES)

# 数据增强
def get_transform():
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

class ImageDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        try:
            image = Image.open(self.image_paths[idx])
            label = self.labels[idx]
            if self.transform:
                image = self.transform(image)
            return image, label
        except Exception as e:
            print(f"Error: {e}")
            return torch.zeros(3, 224, 224), self.labels[idx]

# 简单模型
class SimpleModel(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super(SimpleModel, self).__init__()
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        num_ftrs = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_ftrs, num_classes)

    def forward(self, x):
        return self.backbone(x)

print("Loading data...")
image_paths = []
labels = []
for idx, class_name in enumerate(CLASS_NAMES):
    class_folder = os.path.join(TRAIN_DIR, class_name)
    files = [f for f in os.listdir(class_folder) if f.endswith(('.png', '.jpg', '.jpeg'))][:100]  # 只取前100张
    for filename in files:
        image_paths.append(os.path.join(class_folder, filename))
        labels.append(idx)

print(f"Total images: {len(image_paths)}")

dataset = ImageDataset(image_paths, labels, transform=get_transform())
loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=0)

model = SimpleModel().to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

print("Starting training...")
model.train()
for epoch in range(2):
    running_loss = 0.0
    correct = 0
    total = 0
    
    for i, (inputs, targets) in enumerate(loader):
        inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)
        
        if (i + 1) % 10 == 0:
            print(f"Epoch {epoch+1}, Batch {i+1}, Loss: {running_loss/(i+1):.4f}, Acc: {100*correct/total:.2f}%")
    
    print(f"Epoch {epoch+1} completed: Loss: {running_loss/len(loader):.4f}, Acc: {100*correct/total:.2f}%")

print("Training completed successfully!")
torch.save(model.state_dict(), os.path.join(OUT_DIR, 'test_model.pth'))
print("Model saved!")
