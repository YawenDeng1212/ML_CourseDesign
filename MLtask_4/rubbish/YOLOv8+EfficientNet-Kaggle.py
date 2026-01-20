"""
Task4: 两阶段 Fovea 中央凹定位 - Kaggle 版本
执行前请确保已在 Cell 1 中安装依赖并重启内核
"""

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
import torchvision.transforms as transforms
import xml.etree.ElementTree as ET
from tqdm import tqdm
import warnings
import random

warnings.filterwarnings('ignore')

# ==================== 配置 ====================
class Config:
    IS_KAGGLE = os.path.exists('/kaggle/input')

    DATA_ROOT = '/kaggle/input/task-4/detection'
    OUTPUT_DIR = '/kaggle/working'

    TRAIN_DIR = os.path.join(DATA_ROOT, 'train')
    TEST_DIR = os.path.join(DATA_ROOT, 'test')
    TRAIN_LOCATION_DIR = os.path.join(DATA_ROOT, 'train_location')
    GT_CSV = os.path.join(DATA_ROOT, 'fovea_localization_train_GT.csv')

    YOLO_EPOCHS = 30
    EFFNET_EPOCHS = 50
    BATCH_SIZE = 4
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-4
    IMAGE_SIZE = 384
    YOLO_IMAGE_SIZE = 512
    NUM_WORKERS = 2
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    ROI_MARGIN = 0.15

    CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, 'checkpoints')
    YOLO_DIR = os.path.join(CHECKPOINT_DIR, 'yolo')
    EFFNET_DIR = os.path.join(CHECKPOINT_DIR, 'effnet')
    SUBMISSION_PATH = os.path.join(OUTPUT_DIR, 'submission.csv')

    def __init__(self):
        os.makedirs(self.OUTPUT_DIR, exist_ok=True)
        os.makedirs(self.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(self.YOLO_DIR, exist_ok=True)
        os.makedirs(self.EFFNET_DIR, exist_ok=True)
        print(f"运行环境: {'Kaggle' if self.IS_KAGGLE else 'Local'}")
        print(f"设备: {self.DEVICE}")


# ==================== 工具函数 ====================
def manual_train_test_split(data, test_size=0.2, random_state=42):
    random.seed(random_state)
    np.random.seed(random_state)
    data_copy = list(data)
    random.shuffle(data_copy)
    split_idx = int(len(data_copy) * (1 - test_size))
    return data_copy[:split_idx], data_copy[split_idx:]


def load_ground_truth(gt_csv_path):
    df = pd.read_csv(gt_csv_path)
    gt_dict = {}
    for _, row in df.iterrows():
        img_id = str(int(row['data'])).zfill(4)
        gt_dict[img_id] = (float(row['Fovea_X']), float(row['Fovea_Y']))
    return gt_dict


def parse_xml_bbox(xml_path):
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        bboxes = []
        for obj in root.findall('object'):
            bndbox = obj.find('bndbox')
            if bndbox is not None:
                bboxes.append([
                    int(bndbox.find('xmin').text),
                    int(bndbox.find('ymin').text),
                    int(bndbox.find('xmax').text),
                    int(bndbox.find('ymax').text)
                ])
        return bboxes
    except:
        return []


def get_image_ids(image_dir):
    return sorted([f[:-4] for f in os.listdir(image_dir) if f.endswith('.png')])


def create_yolo_dataset(config, train_ids):
    import shutil
    yolo_root = os.path.join(config.OUTPUT_DIR, 'yolo_dataset')
    images_dir = os.path.join(yolo_root, 'images', 'train')
    labels_dir = os.path.join(yolo_root, 'labels', 'train')
    
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)
    
    for img_id in tqdm(train_ids, desc='准备YOLO数据'):
        src_img = os.path.join(config.TRAIN_DIR, f'{img_id}.png')
        dst_img = os.path.join(images_dir, f'{img_id}.png')
        
        if not os.path.exists(dst_img):
            shutil.copy(src_img, dst_img)
        
        xml_path = os.path.join(config.TRAIN_LOCATION_DIR, f'{img_id}.xml')
        if not os.path.exists(xml_path):
            continue
        
        bboxes = parse_xml_bbox(xml_path)
        image = cv2.imread(src_img)
        h, w = image.shape[:2]
        
        with open(os.path.join(labels_dir, f'{img_id}.txt'), 'w') as f:
            for bbox in bboxes:
                x_min, y_min, x_max, y_max = bbox
                x_center = (x_min + x_max) / 2.0 / w
                y_center = (y_min + y_max) / 2.0 / h
                width = (x_max - x_min) / w
                height = (y_max - y_min) / h
                f.write(f"0 {x_center} {y_center} {width} {height}\n")
    
    dataset_yaml = os.path.join(yolo_root, 'dataset.yaml')
    with open(dataset_yaml, 'w') as f:
        f.write(f"path: {yolo_root}\n")
        f.write(f"train: images/train\n")
        f.write(f"val: images/train\n\n")
        f.write(f"nc: 1\n")
        f.write(f"names: ['macula']\n")
    
    return dataset_yaml


# ==================== 阶段1: YOLO ====================
def train_yolo_detector(config, train_ids):
    from ultralytics import YOLO
    
    print("\n" + "="*60)
    print("阶段1: YOLO黄斑检测")
    print("="*60)
    
    dataset_yaml = create_yolo_dataset(config, train_ids)
    model = YOLO('yolov8n.pt')
    
    try:
        model.train(
            data=dataset_yaml,
            epochs=config.YOLO_EPOCHS,
            imgsz=config.YOLO_IMAGE_SIZE,
            batch=config.BATCH_SIZE,
            device=config.DEVICE,
            patience=10,
            save=True,
            project=config.YOLO_DIR,
            name='macula',
            verbose=False,
            workers=config.NUM_WORKERS
        )
        best_model = os.path.join(config.YOLO_DIR, 'macula', 'weights', 'best.pt')
        print(f"✓ YOLO完成: {best_model}")
        return best_model
    except Exception as e:
        print(f"⚠️ YOLO失败: {e}")
        return 'yolov8n.pt'


def detect_macula_bbox(yolo_model_path, image_path, confidence=0.25):
    from ultralytics import YOLO
    model = YOLO(yolo_model_path)
    image = cv2.imread(image_path)
    h, w = image.shape[:2]
    results = model.predict(source=image_path, conf=confidence, verbose=False)
    
    if len(results) > 0 and len(results[0].boxes) > 0:
        boxes = results[0].boxes
        best_idx = np.argmax(boxes.conf.cpu().numpy())
        bbox = boxes.xyxy[best_idx].cpu().numpy().astype(int)
        return bbox, True
    return np.array([0, 0, w, h], dtype=int), False


# ==================== 阶段2: EfficientNet ====================
class ROIFoveaDataset(Dataset):
    def __init__(self, image_ids, gt_dict, image_dir, yolo_model_path, 
                 image_size=384, roi_margin=0.15, augment=True):
        self.image_ids = image_ids
        self.gt_dict = gt_dict
        self.image_dir = image_dir
        self.yolo_model_path = yolo_model_path
        self.image_size = image_size
        self.roi_margin = roi_margin
        
        if augment:
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
    
    def __len__(self):
        return len(self.image_ids)
    
    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        img_path = os.path.join(self.image_dir, f'{img_id}.png')
        
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        
        bbox, detected = detect_macula_bbox(self.yolo_model_path, img_path)
        x_min, y_min, x_max, y_max = bbox if detected else (0, 0, w, h)
        
        # ROI外扩
        bbox_w, bbox_h = x_max - x_min, y_max - y_min
        x_min = max(0, int(x_min - bbox_w * self.roi_margin))
        y_min = max(0, int(y_min - bbox_h * self.roi_margin))
        x_max = min(w, int(x_max + bbox_w * self.roi_margin))
        y_max = min(h, int(y_max + bbox_h * self.roi_margin))
        
        roi = cv2.resize(image[y_min:y_max, x_min:x_max], (self.image_size, self.image_size))
        
        if img_id in self.gt_dict:
            x, y = self.gt_dict[img_id]
            if x == 0 and y == 0:
                x_roi, y_roi = 0.0, 0.0
            else:
                x_roi = np.clip((x - x_min) / (x_max - x_min) * self.image_size, 0, self.image_size)
                y_roi = np.clip((y - y_min) / (y_max - y_min) * self.image_size, 0, self.image_size)
        else:
            x_roi, y_roi = 0.0, 0.0
        
        roi_tensor = self.transform(roi)
        coords = torch.tensor([x_roi, y_roi], dtype=torch.float32)
        
        return {
            'image': roi_tensor,
            'coords': coords,
            'img_id': img_id,
            'roi_bbox': torch.tensor([x_min, y_min, x_max, y_max], dtype=torch.float32)
        }


class EfficientNetFoveaRegressor(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = models.efficientnet_b1(pretrained=pretrained)
        self.backbone.classifier = nn.Identity()
        
        self.regression_head = nn.Sequential(
            nn.Linear(1280, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(True),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(True),
            nn.Dropout(0.3),
            nn.Linear(256, 2)
        )
    
    def forward(self, x):
        return self.regression_head(self.backbone(x))


def train_effnet_regressor(config, train_ids, yolo_model_path):
    print("\n" + "="*60)
    print("阶段2: EfficientNet精细定位")
    print("="*60)
    
    gt_dict = load_ground_truth(config.GT_CSV)
    train_split, val_split = manual_train_test_split(train_ids, 0.2, 42)
    
    train_loader = DataLoader(
        ROIFoveaDataset(train_split, gt_dict, config.TRAIN_DIR, yolo_model_path, 
                       config.IMAGE_SIZE, config.ROI_MARGIN, True),
        batch_size=config.BATCH_SIZE, shuffle=True, num_workers=config.NUM_WORKERS, pin_memory=True
    )
    val_loader = DataLoader(
        ROIFoveaDataset(val_split, gt_dict, config.TRAIN_DIR, yolo_model_path,
                       config.IMAGE_SIZE, config.ROI_MARGIN, False),
        batch_size=config.BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS, pin_memory=True
    )
    
    print(f"训练: {len(train_split)}, 验证: {len(val_split)}")
    
    model = EfficientNetFoveaRegressor(True).to(config.DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=config.EFFNET_EPOCHS, eta_min=1e-6)
    criterion = nn.MSELoss()
    
    best_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(config.EFFNET_EPOCHS):
        model.train()
        train_loss = 0
        for batch in tqdm(train_loader, desc=f'Epoch {epoch+1}'):
            images, coords = batch['image'].to(config.DEVICE), batch['coords'].to(config.DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(images), coords)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
        
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                images, coords = batch['image'].to(config.DEVICE), batch['coords'].to(config.DEVICE)
                val_loss += criterion(model(images), coords).item()
        
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        scheduler.step()
        
        print(f"Epoch {epoch+1}: Train={train_loss:.6f}, Val={val_loss:.6f}")
        
        if val_loss < best_loss:
            best_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(config.EFFNET_DIR, 'best.pth'))
            print(f"  ✓ 保存")
        else:
            patience_counter += 1
            if patience_counter >= 15:
                print("提前停止")
                break
    
    model.load_state_dict(torch.load(os.path.join(config.EFFNET_DIR, 'best.pth')))
    return model


def predict_fovea(model, image_path, yolo_model_path, config):
    model.eval()
    image = cv2.imread(image_path)
    if image is None:
        return np.array([0.0, 0.0])
    
    h, w = image.shape[:2]
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    bbox, detected = detect_macula_bbox(yolo_model_path, image_path)
    x_min, y_min, x_max, y_max = bbox if detected else (0, 0, w, h)
    
    bbox_w, bbox_h = x_max - x_min, y_max - y_min
    x_min = max(0, int(x_min - bbox_w * config.ROI_MARGIN))
    y_min = max(0, int(y_min - bbox_h * config.ROI_MARGIN))
    x_max = min(w, int(x_max + bbox_w * config.ROI_MARGIN))
    y_max = min(h, int(y_max + bbox_h * config.ROI_MARGIN))
    
    roi = cv2.resize(image[y_min:y_max, x_min:x_max], (config.IMAGE_SIZE, config.IMAGE_SIZE))
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    roi_tensor = transform(roi.astype(np.float32)).unsqueeze(0).to(config.DEVICE)
    
    with torch.no_grad():
        roi_coords = model(roi_tensor).cpu().numpy()[0]
    
    roi_w, roi_h = x_max - x_min, y_max - y_min
    x_global = np.clip(x_min + roi_coords[0] / config.IMAGE_SIZE * roi_w, 0, w)
    y_global = np.clip(y_min + roi_coords[1] / config.IMAGE_SIZE * roi_h, 0, h)
    
    return np.array([x_global, y_global])


def generate_submission(model, test_dir, yolo_model_path, config, output_path):
    test_ids = get_image_ids(test_dir)
    results = []
    
    for img_id in tqdm(test_ids, desc='推理'):
        coords = predict_fovea(model, os.path.join(test_dir, f'{img_id}.png'), 
                              yolo_model_path, config)
        results.append({'ImageID': f'{img_id}_Fovea_X', 'value': coords[0]})
        results.append({'ImageID': f'{img_id}_Fovea_Y', 'value': coords[1]})
    
    pd.DataFrame(results).to_csv(output_path, index=False)
    print(f"✓ 提交文件: {output_path}")


# ==================== 主函数 ====================
def main():
    config = Config()
    train_ids = get_image_ids(config.TRAIN_DIR)
    print(f"训练样本: {len(train_ids)}")
    
    yolo_model_path = train_yolo_detector(config, train_ids)
    model = train_effnet_regressor(config, train_ids, yolo_model_path)
    generate_submission(model, config.TEST_DIR, yolo_model_path, config, config.SUBMISSION_PATH)
    
    print("\n✓ 完成！")

if __name__ == '__main__':
    main()