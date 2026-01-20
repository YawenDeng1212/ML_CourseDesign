"""
Fovea Localization using UNet + Heatmap
采用UNet架构预测heatmap，通过交叉验证训练5折模型并融合预测
"""

import os
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import KFold
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ==================== 配置参数 ====================
class Config:
    # 路径配置
    DATA_DIR = r'E:\MLtask_4\detection'
    TRAIN_DIR = os.path.join(DATA_DIR, 'train')
    TEST_DIR = os.path.join(DATA_DIR, 'test')
    TRAIN_CSV = os.path.join(DATA_DIR, 'fovea_localization_train_GT.csv')
    SAMPLE_SUB = os.path.join(DATA_DIR, 'sample_submission.csv')
    OUTPUT_DIR = r'E:\MLtask_4\output_unet_heatmap'
    
    # 模型配置
    IMG_SIZE = (512, 512)  # 输入图像尺寸 - 提高分辨率以获得更好精度
    HEATMAP_SIZE = (128, 128)  # heatmap输出尺寸 - 更高分辨率
    ORIGINAL_SIZE = (1956, 1934)  # 原始图像尺寸
    
    # 训练配置
    BATCH_SIZE = 2  # 降低到2以支持更大图像
    NUM_EPOCHS = 150
    LEARNING_RATE = 5e-4  # 降低学习率以更精细训练
    NUM_FOLDS = 5
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Heatmap配置
    HEATMAP_SIGMA = 5  # 增大高斯核，使目标更容易学习
    HEATMAP_PEAK = 1.0  # 降低峰值到1.0，使用标准化的heatmap
    
    # 损失函数权重
    VARIANCE_WEIGHT = 0.0  # 暂时移除方差正则，专注MSE
    
    SEED = 42

os.makedirs(Config.OUTPUT_DIR, exist_ok=True)

# ==================== 工具函数 ====================
def set_seed(seed):
    """设置随机种子"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def generate_heatmap(coord_x, coord_y, img_width, img_height, 
                     heatmap_width, heatmap_height, sigma, peak=10.0):
    """
    生成高斯热力图
    Args:
        coord_x, coord_y: 原始图像中的坐标
        img_width, img_height: 原始图像尺寸
        heatmap_width, heatmap_height: 热力图尺寸
        sigma: 高斯核标准差
        peak: 热力图峰值
    """
    # 如果坐标为(0,0)，表示不可见，返回全零heatmap
    if coord_x == 0 and coord_y == 0:
        return np.zeros((heatmap_height, heatmap_width), dtype=np.float32)
    
    # 将坐标缩放到heatmap尺寸
    x = coord_x * heatmap_width / img_width
    y = coord_y * heatmap_height / img_height
    
    # 生成网格
    xx, yy = np.meshgrid(np.arange(heatmap_width), np.arange(heatmap_height))
    
    # 生成高斯分布
    heatmap = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))
    heatmap = heatmap * peak
    
    return heatmap.astype(np.float32)

def decode_heatmap(heatmap, heatmap_width, heatmap_height, 
                   img_width, img_height, threshold=0.05):
    """
    从热力图解码出坐标
    Args:
        heatmap: 预测的热力图 (H, W)
        threshold: 判断是否可见的阈值
    Returns:
        coord_x, coord_y: 原始图像尺寸下的坐标
    """
    # 判断是否可见
    max_val = np.max(heatmap)
    if max_val < threshold:
        return 0.0, 0.0
    
    # 找到最大值位置
    max_idx = np.unravel_index(np.argmax(heatmap), heatmap.shape)
    y_max, x_max = max_idx
    
    # 使用加权平均在最大值周围精细定位（局部加权）
    window_size = 7
    y_start = max(0, y_max - window_size)
    y_end = min(heatmap_height, y_max + window_size + 1)
    x_start = max(0, x_max - window_size)
    x_end = min(heatmap_width, x_max + window_size + 1)
    
    local_heatmap = heatmap[y_start:y_end, x_start:x_end]
    local_heatmap_normalized = local_heatmap / (np.sum(local_heatmap) + 1e-8)
    
    yy, xx = np.meshgrid(np.arange(y_start, y_end), np.arange(x_start, x_end), indexing='ij')
    
    x = np.sum(xx * local_heatmap_normalized)
    y = np.sum(yy * local_heatmap_normalized)
    
    # 缩放到原始图像尺寸
    coord_x = x * img_width / heatmap_width
    coord_y = y * img_height / heatmap_height
    
    return coord_x, coord_y

# ==================== 数据集 ====================
class FoveaDataset(Dataset):
    def __init__(self, image_dir, df, transform=None, is_train=True):
        """
        Args:
            image_dir: 图像目录
            df: DataFrame，包含图像名和坐标
            transform: 数据增强
            is_train: 是否为训练模式
        """
        self.image_dir = image_dir
        self.df = df
        self.transform = transform
        self.is_train = is_train
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # 读取图像
        if self.is_train:
            img_name = f"{int(row['data']):04d}.jpg"
        else:
            img_name = f"{int(row['data']):04d}.jpg"
        
        img_path = os.path.join(self.image_dir, img_name)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        original_h, original_w = image.shape[:2]
        
        # Resize图像
        image_resized = cv2.resize(image, Config.IMG_SIZE)
        
        if self.is_train:
            coord_x = row['Fovea_X']
            coord_y = row['Fovea_Y']
            
            # 生成heatmap，先生成与图像相同尺寸的heatmap用于数据增强
            heatmap = generate_heatmap(
                coord_x, coord_y,
                original_w, original_h,
                Config.IMG_SIZE[1], Config.IMG_SIZE[0],  # 使用IMG_SIZE而不是HEATMAP_SIZE
                Config.HEATMAP_SIGMA, Config.HEATMAP_PEAK
            )
            
            # 数据增强
            if self.transform:
                augmented = self.transform(image=image_resized, mask=heatmap)
                image_resized = augmented['image']
                heatmap_augmented = augmented['mask']
                # 将heatmap resize到目标尺寸
                if isinstance(heatmap_augmented, torch.Tensor):
                    # 如果已经是tensor，转换为numpy
                    heatmap_augmented = heatmap_augmented.numpy()
                heatmap = cv2.resize(heatmap_augmented, Config.HEATMAP_SIZE, interpolation=cv2.INTER_LINEAR)
                heatmap = torch.from_numpy(heatmap).unsqueeze(0).float()
            else:
                image_resized = torch.from_numpy(image_resized).permute(2, 0, 1).float() / 255.0
                # 将heatmap resize到目标尺寸
                heatmap = cv2.resize(heatmap, Config.HEATMAP_SIZE, interpolation=cv2.INTER_LINEAR)
                heatmap = torch.from_numpy(heatmap).unsqueeze(0).float()
            
            return image_resized, heatmap, coord_x, coord_y
        else:
            # 测试模式
            if self.transform:
                augmented = self.transform(image=image_resized)
                image_resized = augmented['image']
            else:
                image_resized = torch.from_numpy(image_resized).permute(2, 0, 1).float() / 255.0
            
            return image_resized, int(row['data'])

# ==================== UNet模型 ====================
class DoubleConv(nn.Module):
    """双卷积块"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.double_conv(x)

class UNet(nn.Module):
    """UNet架构用于heatmap预测"""
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()
        
        # Encoder
        self.enc1 = DoubleConv(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2)
        
        self.enc2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        
        self.enc3 = DoubleConv(128, 256)
        self.pool3 = nn.MaxPool2d(2)
        
        self.enc4 = DoubleConv(256, 512)
        self.pool4 = nn.MaxPool2d(2)
        
        # Bottleneck
        self.bottleneck = DoubleConv(512, 1024)
        
        # Decoder
        self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = DoubleConv(1024, 512)
        
        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = DoubleConv(512, 256)
        
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = DoubleConv(256, 128)
        
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = DoubleConv(128, 64)
        
        # Output
        self.out = nn.Conv2d(64, out_channels, 1)
        
    def forward(self, x):
        # Encoder
        enc1 = self.enc1(x)
        enc2 = self.enc2(self.pool1(enc1))
        enc3 = self.enc3(self.pool2(enc2))
        enc4 = self.enc4(self.pool3(enc3))
        
        # Bottleneck
        bottleneck = self.bottleneck(self.pool4(enc4))
        
        # Decoder
        dec4 = self.dec4(torch.cat([self.up4(bottleneck), enc4], dim=1))
        dec3 = self.dec3(torch.cat([self.up3(dec4), enc3], dim=1))
        dec2 = self.dec2(torch.cat([self.up2(dec3), enc2], dim=1))
        dec1 = self.dec1(torch.cat([self.up1(dec2), enc1], dim=1))
        
        out = self.out(dec1)
        return out

# ==================== 损失函数 ====================
class HeatmapLoss(nn.Module):
    """Heatmap损失函数，使用MSE + Focal loss改进"""
    def __init__(self, variance_weight=0.0):
        super().__init__()
        self.variance_weight = variance_weight
        
    def forward(self, pred, target):
        # MSE损失
        mse_loss = F.mse_loss(pred, target)
        
        # 添加L1损失以增强鲁棒性
        l1_loss = F.l1_loss(pred, target)
        
        # 组合损失
        total_loss = mse_loss + 0.1 * l1_loss
        
        # 可选的方差正则项
        if self.variance_weight > 0:
            pred_flat = pred.view(pred.size(0), -1)
            variance = torch.var(pred_flat, dim=1).mean()
            total_loss = total_loss - self.variance_weight * variance
        
        return total_loss

# ==================== 训练函数 ====================
def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    
    pbar = tqdm(dataloader, desc='Training')
    for images, heatmaps, _, _ in pbar:
        images = images.to(device)
        heatmaps = heatmaps.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        
        # Resize输出到heatmap尺寸
        outputs = F.interpolate(outputs, size=Config.HEATMAP_SIZE, 
                               mode='bilinear', align_corners=False)
        
        loss = criterion(outputs, heatmaps)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': loss.item()})
    
    return total_loss / len(dataloader)

def validate(model, dataloader, criterion, device):
    """验证模型"""
    model.eval()
    total_loss = 0
    euclidean_distances = []
    
    with torch.no_grad():
        for images, heatmaps, gt_x, gt_y in dataloader:
            images = images.to(device)
            heatmaps = heatmaps.to(device)
            
            outputs = model(images)
            outputs = F.interpolate(outputs, size=Config.HEATMAP_SIZE,
                                   mode='bilinear', align_corners=False)
            
            loss = criterion(outputs, heatmaps)
            total_loss += loss.item()
            
            # 计算欧氏距离
            for i in range(outputs.size(0)):
                pred_heatmap = outputs[i, 0].cpu().numpy()
                pred_x, pred_y = decode_heatmap(
                    pred_heatmap,
                    Config.HEATMAP_SIZE[1], Config.HEATMAP_SIZE[0],
                    Config.ORIGINAL_SIZE[0], Config.ORIGINAL_SIZE[1]
                )
                
                true_x = gt_x[i].item()
                true_y = gt_y[i].item()
                
                distance = np.sqrt((pred_x - true_x) ** 2 + (pred_y - true_y) ** 2)
                euclidean_distances.append(distance)
    
    avg_loss = total_loss / len(dataloader)
    avg_distance = np.mean(euclidean_distances)
    
    return avg_loss, avg_distance

# ==================== 主训练流程 ====================
def train_kfold():
    """K折交叉验证训练"""
    set_seed(Config.SEED)
    
    # 加载数据
    train_df = pd.read_csv(Config.TRAIN_CSV)
    
    # 数据增强 - 减少会影响坐标精度的增强
    train_transform = A.Compose([
        A.HorizontalFlip(p=0.3),  # 减少翻转概率
        A.Rotate(limit=5, p=0.3),  # 减小旋转角度和概率
        A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
        A.GaussNoise(var_limit=(5.0, 15.0), p=0.2),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])
    
    val_transform = A.Compose([
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])
    
    # K折交叉验证
    kfold = KFold(n_splits=Config.NUM_FOLDS, shuffle=True, random_state=Config.SEED)
    
    fold_results = []
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_df)):
        print(f"\n{'='*50}")
        print(f"Fold {fold + 1}/{Config.NUM_FOLDS}")
        print(f"{'='*50}")
        
        # 划分数据
        train_fold_df = train_df.iloc[train_idx].reset_index(drop=True)
        val_fold_df = train_df.iloc[val_idx].reset_index(drop=True)
        
        # 创建数据集
        train_dataset = FoveaDataset(Config.TRAIN_DIR, train_fold_df, 
                                     train_transform, is_train=True)
        val_dataset = FoveaDataset(Config.TRAIN_DIR, val_fold_df,
                                   val_transform, is_train=True)
        
        train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE,
                                 shuffle=True, num_workers=0, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE,
                               shuffle=False, num_workers=0, pin_memory=True)
        
        # 创建模型
        model = UNet(in_channels=3, out_channels=1).to(Config.DEVICE)
        criterion = HeatmapLoss(variance_weight=Config.VARIANCE_WEIGHT)
        optimizer = torch.optim.Adam(model.parameters(), lr=Config.LEARNING_RATE)
        # 修复：移除verbose参数
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )
        
        # 训练
        best_distance = float('inf')
        patience_counter = 0
        
        for epoch in range(Config.NUM_EPOCHS):
            print(f"\nEpoch {epoch + 1}/{Config.NUM_EPOCHS}")
            
            train_loss = train_one_epoch(model, train_loader, criterion, 
                                        optimizer, Config.DEVICE)
            val_loss, val_distance = validate(model, val_loader, criterion, 
                                             Config.DEVICE)
            
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Distance: {val_distance:.4f}")
            
            # 获取当前学习率
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Learning Rate: {current_lr:.6f}")
            
            scheduler.step(val_loss)
            
            # 保存最佳模型
            if val_distance < best_distance:
                best_distance = val_distance
                torch.save(model.state_dict(), 
                          os.path.join(Config.OUTPUT_DIR, f'best_model_fold{fold}.pth'))
                print(f"Saved best model with distance: {best_distance:.4f}")
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= 10:
                print("Early stopping triggered")
                break
        
        fold_results.append(best_distance)
        print(f"\nFold {fold + 1} Best Distance: {best_distance:.4f}")
    
    print(f"\n{'='*50}")
    print(f"Cross-Validation Results:")
    print(f"Mean Distance: {np.mean(fold_results):.4f} ± {np.std(fold_results):.4f}")
    print(f"{'='*50}")

# ==================== 预测函数 ====================
def predict_test():
    """使用5折模型ensemble预测测试集"""
    # 加载测试数据
    sample_sub = pd.read_csv(Config.SAMPLE_SUB)
    test_ids = sorted([int(img.split('.')[0]) for img in os.listdir(Config.TEST_DIR)])
    test_df = pd.DataFrame({'data': test_ids})
    
    # 数据预处理
    test_transform = A.Compose([
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])
    
    test_dataset = FoveaDataset(Config.TEST_DIR, test_df, test_transform, is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE,
                            shuffle=False, num_workers=0, pin_memory=True)
    
    # 加载所有折的模型
    models = []
    for fold in range(Config.NUM_FOLDS):
        model = UNet(in_channels=3, out_channels=1).to(Config.DEVICE)
        model_path = os.path.join(Config.OUTPUT_DIR, f'best_model_fold{fold}.pth')
        model.load_state_dict(torch.load(model_path, map_location=Config.DEVICE))
        model.eval()
        models.append(model)
    
    # 预测
    predictions = {}
    
    with torch.no_grad():
        for images, img_ids in tqdm(test_loader, desc='Predicting'):
            images = images.to(Config.DEVICE)
            
            # 集成预测
            ensemble_heatmaps = []
            for model in models:
                outputs = model(images)
                outputs = F.interpolate(outputs, size=Config.HEATMAP_SIZE,
                                       mode='bilinear', align_corners=False)
                ensemble_heatmaps.append(outputs)
            
            # 平均heatmaps
            avg_heatmap = torch.mean(torch.stack(ensemble_heatmaps), dim=0)
            
            # 解码坐标
            for i in range(avg_heatmap.size(0)):
                pred_heatmap = avg_heatmap[i, 0].cpu().numpy()
                pred_x, pred_y = decode_heatmap(
                    pred_heatmap,
                    Config.HEATMAP_SIZE[1], Config.HEATMAP_SIZE[0],
                    Config.ORIGINAL_SIZE[0], Config.ORIGINAL_SIZE[1]
                )
                
                img_id = img_ids[i].item()
                predictions[img_id] = {'Fovea_X': pred_x, 'Fovea_Y': pred_y}
    
    # 生成提交文件
    submission = []
    for img_id in sorted(predictions.keys()):
        submission.append({
            'ImageID': f'{img_id}_Fovea_X',
            'value': predictions[img_id]['Fovea_X']
        })
        submission.append({
            'ImageID': f'{img_id}_Fovea_Y',
            'value': predictions[img_id]['Fovea_Y']
        })
    
    submission_df = pd.DataFrame(submission)
    submission_path = os.path.join(Config.OUTPUT_DIR, 'submission.csv')
    submission_df.to_csv(submission_path, index=False)
    print(f"\nSubmission saved to: {submission_path}")

# ==================== 主函数 ====================
if __name__ == '__main__':
    # 检查CUDA可用性
    if torch.cuda.is_available():
        print(f"CUDA is available!")
        print(f"Device: {Config.DEVICE}")
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    else:
        print("CUDA is NOT available, using CPU")
        print(f"Device: {Config.DEVICE}")
    
    print(f"\nTraining with {Config.NUM_FOLDS}-Fold Cross Validation")
    
    # 训练
    train_kfold()
    
    # 预测
    print("\n" + "="*50)
    print("Starting Test Prediction...")
    print("="*50)
    predict_test()
    
    print("\nAll done!")