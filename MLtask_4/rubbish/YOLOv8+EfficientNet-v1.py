"""
Task4: 两阶段 Fovea 中央凹定位
阶段1：使用YOLOv8进行黄斑区域检测
阶段2：使用EfficientNet进行ROI内中央凹精细定位

目标：预测眼底图像中黄斑中央凹的坐标 (X, Y)
评价指标：MSE
"""

# ==================== 环境兼容性修复 ====================
import sys
import subprocess

# 检查并修复 NumPy 版本兼容性问题
try:
    import numpy as np
    numpy_version = np.__version__
    print(f"当前 NumPy 版本: {numpy_version}")
    
    # 如果是 NumPy 2.x，降级到 1.x
    if numpy_version.startswith('2.'):
        print("检测到 NumPy 2.x，正在降级到 1.26.4...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", 
                             "numpy==1.26.4", "-q", "--force-reinstall"])
        print("✓ NumPy 降级完成，请重启内核")
        sys.exit(0)
except Exception as e:
    print(f"NumPy 版本检查失败: {e}")

import os
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
import torchvision.models as models
from sklearn.model_selection import train_test_split
import xml.etree.ElementTree as ET
from tqdm import tqdm
import warnings
from ultralytics import YOLO
import albumentations as A
from albumentations.pytorch import ToTensorV2

warnings.filterwarnings('ignore')


# ==================== 配置 ====================
class Config:
    DATA_ROOT = r'e:\MLtask_4\detection'
    TRAIN_DIR = os.path.join(DATA_ROOT, 'train')
    TEST_DIR = os.path.join(DATA_ROOT, 'test')
    TRAIN_LOCATION_DIR = os.path.join(DATA_ROOT, 'train_location')
    GT_CSV = os.path.join(DATA_ROOT, 'fovea_localization_train_GT.csv')
    
    # 模型参数
    YOLO_EPOCHS = 50
    EFFNET_EPOCHS = 100
    BATCH_SIZE = 8
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-4
    IMAGE_SIZE = 512
    YOLO_IMAGE_SIZE = 640
    NUM_WORKERS = 0
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # ROI参数
    ROI_MARGIN = 0.1  # ROI边界外扩10%
    
    # 输出路径
    OUTPUT_DIR = r'e:\MLtask_4\output_two_stage'
    CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, 'checkpoints')
    YOLO_DIR = os.path.join(CHECKPOINT_DIR, 'yolo')
    EFFNET_DIR = os.path.join(CHECKPOINT_DIR, 'effnet')
    SUBMISSION_PATH = os.path.join(OUTPUT_DIR, 'submission.csv')
    
    def __init__(self):
        os.makedirs(self.OUTPUT_DIR, exist_ok=True)
        os.makedirs(self.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(self.YOLO_DIR, exist_ok=True)
        os.makedirs(self.EFFNET_DIR, exist_ok=True)


# ==================== 数据加载函数 ====================
def load_ground_truth(gt_csv_path):
    """加载训练集标注"""
    df = pd.read_csv(gt_csv_path)
    gt_dict = {}
    for _, row in df.iterrows():
        # 保持4位数格式，如 0001, 0067
        img_id = f"{int(row['data']):04d}"
        x = float(row['Fovea_X'])
        y = float(row['Fovea_Y'])
        gt_dict[img_id] = (x, y)
    return gt_dict


def parse_xml_bbox(xml_path):
    """从XML文件解析检测框"""
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        bboxes = []
        for obj in root.findall('object'):
            bndbox = obj.find('bndbox')
            if bndbox is not None:
                x_min = int(bndbox.find('xmin').text)
                y_min = int(bndbox.find('ymin').text)
                x_max = int(bndbox.find('xmax').text)
                y_max = int(bndbox.find('ymax').text)
                bboxes.append([x_min, y_min, x_max, y_max])
        
        return bboxes
    except:
        return []


def get_image_ids(image_dir):
    """获取目录中的所有图像ID"""
    images = [f[:-4] for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png'))]
    return sorted(images)


def create_yolo_labels(config, train_ids, output_dir):
    """为YOLO生成标签文件（YOLO格式）"""
    os.makedirs(output_dir, exist_ok=True)
    
    for img_id in train_ids:
        xml_path = os.path.join(config.TRAIN_LOCATION_DIR, f'{img_id}.xml')
        
        if not os.path.exists(xml_path):
            continue
        
        bboxes = parse_xml_bbox(xml_path)
        img_path = os.path.join(config.TRAIN_DIR, f'{img_id}.jpg')
        if not os.path.exists(img_path):
            img_path = os.path.join(config.TRAIN_DIR, f'{img_id}.png')
        
        if not os.path.exists(img_path):
            continue
            
        image = cv2.imread(img_path)
        if image is None:
            continue
        h, w = image.shape[:2]
        
        # 转换为YOLO格式
        with open(os.path.join(output_dir, f'{img_id}.txt'), 'w') as f:
            for bbox in bboxes:
                x_min, y_min, x_max, y_max = bbox
                # 转换为YOLO格式：class x_center y_center width height (归一化)
                x_center = (x_min + x_max) / 2.0 / w
                y_center = (y_min + y_max) / 2.0 / h
                width = (x_max - x_min) / w
                height = (y_max - y_min) / h
                
                # 类别0代表黄斑
                f.write(f"0 {x_center} {y_center} {width} {height}\n")


# ==================== 阶段1: YOLO检测模型 ====================
def train_yolo_detector(config, train_ids, skip_training=False):
    """训练YOLO黄斑检测模型"""
    print("\n" + "="*60)
    print("阶段1: 训练YOLO黄斑检测模型")
    print("="*60)
    
    # 检查是否已有训练好的模型
    existing_model = os.path.join(config.YOLO_DIR, 'macula_detector', 'weights', 'best.pt')
    if skip_training and os.path.exists(existing_model):
        print("\n✓ 发现已训练的YOLO模型，跳过训练")
        return existing_model
    
    # 准备YOLO标签
    labels_dir = os.path.join(config.OUTPUT_DIR, 'yolo_labels')
    create_yolo_labels(config, train_ids, labels_dir)
    
    # 创建YOLO数据集配置
    dataset_yaml = os.path.join(config.OUTPUT_DIR, 'yolo_dataset.yaml')
    with open(dataset_yaml, 'w') as f:
        f.write(f"""
path: {config.DATA_ROOT}
train: {config.TRAIN_DIR}
val: {config.TRAIN_DIR}

nc: 1
names: ['macula']
""")
    
    print("\n[1/3] 初始化YOLO模型...")
    model = YOLO('yolov8m.pt')
    
    print("[2/3] 准备训练数据...")
    # 创建简单的YOLO格式数据集
    # 由于只有标注框，我们直接在训练中使用
    
    print("[3/3] 开始训练YOLO...")
    results = model.train(
        data=dataset_yaml,
        epochs=config.YOLO_EPOCHS,
        imgsz=config.YOLO_IMAGE_SIZE,
        batch=config.BATCH_SIZE,
        device=0 if torch.cuda.is_available() else 'cpu',
        patience=10,
        save=True,
        project=config.YOLO_DIR,
        name='macula_detector',
        verbose=True
    )
    
    print("\n✓ YOLO训练完成")
    return os.path.join(config.YOLO_DIR, 'macula_detector', 'weights', 'best.pt')


def detect_macula_bbox(yolo_model_path, image_path, confidence=0.3):
    """使用YOLO检测黄斑区域"""
    model = YOLO(yolo_model_path)
    
    image = cv2.imread(image_path)
    h, w = image.shape[:2]
    
    results = model.predict(source=image_path, conf=confidence, verbose=False)
    
    if len(results) > 0 and len(results[0].boxes) > 0:
        boxes = results[0].boxes
        # 取置信度最高的框
        best_idx = np.argmax(boxes.conf.cpu().numpy())
        bbox = boxes.xyxy[best_idx].cpu().numpy().astype(int)
        return bbox, True
    else:
        return np.array([0, 0, w, h], dtype=int), False


# ==================== 阶段2: EfficientNet精细定位模型 ====================
class ROIFoveaDataset(Dataset):
    """ROI内中央凹坐标数据集"""
    
    def __init__(self, image_ids, gt_dict, image_dir, yolo_model_path, 
                 image_size=512, roi_margin=0.1, augment=True):
        self.image_ids = image_ids
        self.gt_dict = gt_dict
        self.image_dir = image_dir
        self.yolo_model_path = yolo_model_path
        self.image_size = image_size
        self.roi_margin = roi_margin
        self.augment = augment
        
        # 增强策略
        if augment:
            self.transform = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Rotate(limit=15, p=0.5),
                A.RandomBrightnessContrast(p=0.3),
                A.GaussNoise(p=0.2),
                A.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
        else:
            self.transform = A.Compose([
                A.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
    
    def __len__(self):
        return len(self.image_ids)
    
    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        
        # 尝试查找图像文件（支持jpg和png）
        img_path = None
        for ext in ['.jpg', '.png']:
            candidate_path = os.path.join(self.image_dir, f'{img_id}{ext}')
            if os.path.exists(candidate_path):
                img_path = candidate_path
                break
        
        if img_path is None:
            raise FileNotFoundError(f"Image not found: {img_id} in {self.image_dir}")
        
        # 读取图像
        image = cv2.imread(img_path)
        if image is None:
            raise ValueError(f"Cannot load image: {img_path}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        
        # 检测黄斑区域
        bbox, detected = detect_macula_bbox(self.yolo_model_path, img_path)
        
        if detected:
            x_min, y_min, x_max, y_max = bbox
        else:
            x_min, y_min, x_max, y_max = 0, 0, w, h
        
        # ROI外扩
        bbox_width = x_max - x_min
        bbox_height = y_max - y_min
        x_min = max(0, int(x_min - bbox_width * self.roi_margin))
        y_min = max(0, int(y_min - bbox_height * self.roi_margin))
        x_max = min(w, int(x_max + bbox_width * self.roi_margin))
        y_max = min(h, int(y_max + bbox_height * self.roi_margin))
        
        # 裁剪ROI
        roi = image[y_min:y_max, x_min:x_max]
        roi = cv2.resize(roi, (self.image_size, self.image_size))
        
        # 获取目标坐标（相对于ROI）
        if img_id in self.gt_dict:
            x, y = self.gt_dict[img_id]
            
            # 如果是(0,0)，保持为(0,0)
            if x == 0 and y == 0:
                x_roi = 0.0
                y_roi = 0.0
            else:
                # 转换到ROI坐标系
                x_roi = (x - x_min) / (x_max - x_min) * self.image_size
                y_roi = (y - y_min) / (y_max - y_min) * self.image_size
                
                # 防止超出边界
                x_roi = np.clip(x_roi, 0, self.image_size)
                y_roi = np.clip(y_roi, 0, self.image_size)
        else:
            x_roi = 0.0
            y_roi = 0.0
        
        # 应用增强
        augmented = self.transform(image=roi)
        roi_tensor = augmented['image']
        
        coords = torch.tensor([x_roi, y_roi], dtype=torch.float32)
        
        return {
            'image': roi_tensor,
            'coords': coords,
            'img_id': img_id,
            'roi_bbox': torch.tensor([x_min, y_min, x_max, y_max], dtype=torch.float32)
        }


class EfficientNetFoveaRegressor(nn.Module):
    """基于EfficientNet的中央凹精细定位模型"""
    
    def __init__(self, backbone='efficientnet_b2', pretrained=True):
        super(EfficientNetFoveaRegressor, self).__init__()
        
        # 加载预训练的EfficientNet
        if backbone == 'efficientnet_b2':
            self.backbone = models.efficientnet_b2(pretrained=pretrained)
            in_features = 1408
        elif backbone == 'efficientnet_b3':
            self.backbone = models.efficientnet_b3(pretrained=pretrained)
            in_features = 1536
        else:
            self.backbone = models.efficientnet_b1(pretrained=pretrained)
            in_features = 1280
        
        # 移除分类头
        self.backbone.classifier = nn.Identity()
        
        # 回归头
        self.regression_head = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 2)  # 输出 (X, Y)
        )
    
    def forward(self, x):
        features = self.backbone(x)
        coords = self.regression_head(features)
        return coords


# ==================== 训练函数 ====================
def train_effnet_epoch(model, train_loader, optimizer, criterion, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0.0
    
    pbar = tqdm(train_loader, desc='Training EfficientNet')
    for batch in pbar:
        images = batch['image'].to(device)
        coords = batch['coords'].to(device)
        
        optimizer.zero_grad()
        pred_coords = model(images)
        loss = criterion(pred_coords, coords)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': loss.item()})
    
    return total_loss / len(train_loader)


def validate_effnet(model, val_loader, criterion, device):
    """验证"""
    model.eval()
    total_loss = 0.0
    
    with torch.no_grad():
        for batch in val_loader:
            images = batch['image'].to(device)
            coords = batch['coords'].to(device)
            
            pred_coords = model(images)
            loss = criterion(pred_coords, coords)
            total_loss += loss.item()
    
    return total_loss / len(val_loader)


def train_effnet_regressor(config, train_ids, yolo_model_path):
    """训练EfficientNet精细定位模型"""
    print("\n" + "="*60)
    print("阶段2: 训练EfficientNet精细定位模型")
    print("="*60)
    
    print("\n[1/5] 加载数据...")
    gt_dict = load_ground_truth(config.GT_CSV)
    
    # 分割训练集和验证集
    train_split, val_split = train_test_split(
        train_ids, test_size=0.2, random_state=42
    )
    
    train_dataset = ROIFoveaDataset(
        train_split, gt_dict, config.TRAIN_DIR, yolo_model_path,
        image_size=config.IMAGE_SIZE, roi_margin=config.ROI_MARGIN, augment=True
    )
    val_dataset = ROIFoveaDataset(
        val_split, gt_dict, config.TRAIN_DIR, yolo_model_path,
        image_size=config.IMAGE_SIZE, roi_margin=config.ROI_MARGIN, augment=False
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=config.BATCH_SIZE, 
        shuffle=True, num_workers=config.NUM_WORKERS, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.BATCH_SIZE,
        shuffle=False, num_workers=config.NUM_WORKERS, pin_memory=True
    )
    
    print(f"  训练集大小: {len(train_dataset)}")
    print(f"  验证集大小: {len(val_dataset)}")
    
    print("\n[2/5] 初始化模型...")
    model = EfficientNetFoveaRegressor(backbone='efficientnet_b2', pretrained=True)
    model = model.to(config.DEVICE)
    print(f"  模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    print("\n[3/5] 初始化优化器...")
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=config.EFFNET_EPOCHS, eta_min=1e-6)
    criterion = nn.MSELoss()
    
    print("\n[4/5] 开始训练...")
    best_val_loss = float('inf')
    patience = 15
    patience_counter = 0
    
    for epoch in range(config.EFFNET_EPOCHS):
        train_loss = train_effnet_epoch(model, train_loader, optimizer, criterion, config.DEVICE)
        val_loss = validate_effnet(model, val_loader, criterion, config.DEVICE)
        scheduler.step()
        
        print(f"\nEpoch [{epoch+1}/{config.EFFNET_EPOCHS}]")
        print(f"  Train Loss: {train_loss:.6f}")
        print(f"  Val Loss:   {val_loss:.6f}")
        print(f"  LR:         {optimizer.param_groups[0]['lr']:.6f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            checkpoint_path = os.path.join(config.EFFNET_DIR, 'best_model.pth')
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  ✓ 保存最佳模型")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n提前停止: 验证损失未改进 {patience} 个epoch")
                break
    
    print("\n[5/5] 加载最佳模型...")
    model.load_state_dict(torch.load(os.path.join(config.EFFNET_DIR, 'best_model.pth')))
    
    return model


# ==================== 推理函数 ====================
def predict_fovea(model, image_path, yolo_model_path, config, device='cuda'):
    """推理：检测黄斑区域 + 精细定位中央凹"""
    model.eval()
    
    image = cv2.imread(image_path)
    if image is None:
        return np.array([0.0, 0.0])
    
    h, w = image.shape[:2]
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # 检测黄斑区域
    bbox, detected = detect_macula_bbox(yolo_model_path, image_path)
    
    if detected:
        x_min, y_min, x_max, y_max = bbox
    else:
        x_min, y_min, x_max, y_max = 0, 0, w, h
    
    # ROI外扩
    bbox_width = x_max - x_min
    bbox_height = y_max - y_min
    x_min = max(0, int(x_min - bbox_width * config.ROI_MARGIN))
    y_min = max(0, int(y_min - bbox_height * config.ROI_MARGIN))
    x_max = min(w, int(x_max + bbox_width * config.ROI_MARGIN))
    y_max = min(h, int(y_max + bbox_height * config.ROI_MARGIN))
    
    # 裁剪ROI
    roi = image_rgb[y_min:y_max, x_min:x_max]
    roi = cv2.resize(roi, (config.IMAGE_SIZE, config.IMAGE_SIZE))
    roi = roi.astype(np.float32) / 255.0
    roi = (roi - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    roi = torch.from_numpy(roi).float().permute(2, 0, 1).unsqueeze(0).to(device)
    
    # 推理
    with torch.no_grad():
        roi_coords = model(roi).cpu().numpy()[0]
    
    # 转换回全图坐标
    roi_width = x_max - x_min
    roi_height = y_max - y_min
    
    x_global = x_min + roi_coords[0] / config.IMAGE_SIZE * roi_width
    y_global = y_min + roi_coords[1] / config.IMAGE_SIZE * roi_height
    
    # 防止越界
    x_global = np.clip(x_global, 0, w)
    y_global = np.clip(y_global, 0, h)
    
    return np.array([x_global, y_global])


def generate_submission(model, test_dir, yolo_model_path, config, output_path):
    """生成提交文件"""
    print("\n生成提交文件...")
    
    test_ids = get_image_ids(test_dir)
    
    results = []
    for img_id in tqdm(test_ids, desc='推理'):
        # 尝试查找图像文件（支持jpg和png）
        img_path = None
        for ext in ['.jpg', '.png']:
            candidate_path = os.path.join(test_dir, f'{img_id}{ext}')
            if os.path.exists(candidate_path):
                img_path = candidate_path
                break
        
        if img_path is None:
            print(f"Warning: Image not found: {img_id}")
            coords = np.array([0.0, 0.0])
        else:
            coords = predict_fovea(model, img_path, yolo_model_path, config, device=config.DEVICE)
        
        # 按照提交格式：去除前导零
        img_id_int = int(img_id)
        results.append({'ImageID': f'{img_id_int}_Fovea_X', 'value': coords[0]})
        results.append({'ImageID': f'{img_id_int}_Fovea_Y', 'value': coords[1]})
    
    submission_df = pd.DataFrame(results)
    submission_df.to_csv(output_path, index=False)
    print(f"✓ 提交文件已保存: {output_path}")
    
    return submission_df


# ==================== 主函数 ====================
def main():
    config = Config()
    print("="*60)
    print("Task4: 两阶段 Fovea 中央凹定位")
    print("YOLOv8 + EfficientNet")
    print("="*60)

    # 阶段1：重新训练YOLO模型
    train_ids = get_image_ids(config.TRAIN_DIR)
    yolo_model_path = train_yolo_detector(config, train_ids, skip_training=False)

    # 阶段2：重新训练EfficientNet精细定位模型
    effnet_model = train_effnet_regressor(config, train_ids, yolo_model_path)

    # 推理和生成提交文件
    generate_submission(effnet_model, config.TEST_DIR, yolo_model_path, config, config.SUBMISSION_PATH)

    print("\n" + "="*60)
    print("✓ 两阶段流程完成！")
    print("="*60)


if __name__ == '__main__':
    main()
