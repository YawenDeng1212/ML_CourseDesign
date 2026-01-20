# ============================================================
# v8-single-stage-heatmap-kaggle.py
# Single-Stage Heatmap Regression for Fovea Localization
# Kaggle Notebook Version
# ============================================================

import os
import cv2
import math
import random
import warnings
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.model_selection import KFold

import torchvision.models as models

warnings.filterwarnings("ignore")


# =========================
# Config
# =========================
class Config:
    # ---- Kaggle paths ----
    DATA_ROOT = "/kaggle/input/task-4/detection"  # <<< 修改为你的数据集名称
    TRAIN_DIR = os.path.join(DATA_ROOT, "train")
    TEST_DIR = os.path.join(DATA_ROOT, "test")
    GT_CSV = os.path.join(DATA_ROOT, "fovea_localization_train_GT.csv")
    
    OUT_DIR = "/kaggle/working/"
    CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
    SUBMISSION_PATH = os.path.join(OUT_DIR, "submission.csv")
    
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SEED = 42
    
    # ---- CV ----
    KFOLD_SPLITS = 5
    ENSEMBLE_TOPK = 5  # 使用所有fold
    
    # ---- Heatmap ----
    INPUT_SIZE = 512         # 输入图像resize大小
    HEATMAP_SIZE = 256       # 输出heatmap分辨率
    GAUSSIAN_SIGMA = 5.0     # 高斯核标准差
    GAUSSIAN_AMPLITUDE = 10.0 # 高斯峰值
    
    # ---- Training ----
    EPOCHS = 100
    BS = 4                   # Kaggle GPU内存有限
    LR = 3e-4
    WD = 1e-4
    PATIENCE = 15
    
    # ---- Loss ----
    VARIANCE_PENALTY_LAMBDA = 0.15  # 方差惩罚系数
    
    # ---- Augmentation ----
    AUG_HFLIP = 0.5
    AUG_VFLIP = 0.3
    AUG_ROT = 0.3
    AUG_ROT_DEG = 15
    AUG_BC = 0.2
    AUG_ELASTIC = 0.15
    
    # ---- TTA ----
    USE_TTA = True
    TTA_SCALES = [1.0]  # Kaggle时间限制，不用多尺度
    TTA_FLIPS = ['none', 'h']  # 水平翻转
    
    NUM_WORKERS = 2
    AMP = True
    
    def __init__(self):
        os.makedirs(self.OUT_DIR, exist_ok=True)
        os.makedirs(self.CKPT_DIR, exist_ok=True)


# =========================
# Utils
# =========================
def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def list_image_ids(folder: str):
    ids = []
    for f in os.listdir(folder):
        if f.lower().endswith((".jpg", ".png")):
            ids.append(os.path.splitext(f)[0])
    return sorted(ids)


def find_image_path(folder: str, img_id: str):
    for ext in [".jpg", ".png", ".JPG", ".PNG"]:
        p = os.path.join(folder, img_id + ext)
        if os.path.exists(p):
            return p
    return None


def normalize_rgb(img_rgb: np.ndarray):
    """标准ImageNet归一化"""
    img = img_rgb.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    img = (img - mean) / std
    img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
    return img


def pad_to_square(image_rgb):
    """Pad图像为正方形，保持宽高比"""
    h, w = image_rgb.shape[:2]
    s = max(h, w)
    top = (s - h) // 2
    bottom = s - h - top
    left = (s - w) // 2
    right = s - w - left
    sq = cv2.copyMakeBorder(image_rgb, top, bottom, left, right, borderType=cv2.BORDER_REFLECT_101)
    return sq, (left, top, s, w, h)


def generate_gaussian_heatmap(cx, cy, sigma, amplitude, H, W):
    """
    生成单点高斯热图
    cx, cy: 归一化坐标 [0,1]
    sigma: 高斯标准差（像素单位）
    amplitude: 峰值强度
    H, W: heatmap尺寸
    """
    # 确保输入在合理范围
    cx = np.clip(cx, 0.0, 1.0)
    cy = np.clip(cy, 0.0, 1.0)
    
    x = np.arange(0, W, dtype=np.float32)
    y = np.arange(0, H, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    
    # 归一化坐标转像素坐标
    cx_pixel = cx * (W - 1)
    cy_pixel = cy * (H - 1)
    
    heatmap = amplitude * np.exp(-((xx - cx_pixel)**2 + (yy - cy_pixel)**2) / (2 * sigma**2))
    return heatmap.astype(np.float32)


def soft_argmax_2d(heatmap, temperature=10.0):
    """
    Soft-argmax解码heatmap为坐标
    heatmap: (H, W) tensor
    temperature: softmax温度（越大越集中在峰值）
    返回: (x, y) 归一化坐标 [0,1]
    """
    H, W = heatmap.shape
    
    # 生成坐标网格
    y_coords = torch.arange(H, dtype=heatmap.dtype, device=heatmap.device)
    x_coords = torch.arange(W, dtype=heatmap.dtype, device=heatmap.device)
    yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')
    
    # 使用temperature增强峰值位置的权重
    heatmap_flat = heatmap.view(-1) * temperature
    weights = F.softmax(heatmap_flat, dim=0)
    
    yy_flat = yy.contiguous().view(-1)
    xx_flat = xx.contiguous().view(-1)
    
    # 加权平均
    y_pred = (weights * yy_flat).sum()
    x_pred = (weights * xx_flat).sum()
    
    # 归一化到[0,1]
    x_norm = x_pred / max(W - 1, 1)
    y_norm = y_pred / max(H - 1, 1)
    
    return x_norm, y_norm


def mse_xy(pred_xy, gt_xy):
    """竞赛MSE定义"""
    dx = pred_xy[0] - gt_xy[0]
    dy = pred_xy[1] - gt_xy[1]
    return (dx * dx + dy * dy) / 2.0


def load_gt_dict(gt_csv_path: str):
    df = pd.read_csv(gt_csv_path)
    gt = {}
    for _, row in df.iterrows():
        img_id = f"{int(row['data']):04d}"
        gt[img_id] = (float(row["Fovea_X"]), float(row["Fovea_Y"]))
    return gt


# =========================
# Dataset
# =========================
class HeatmapDataset(Dataset):
    """单阶段热图回归数据集"""
    def __init__(self, cfg, img_ids, gt_dict, mode="train"):
        self.cfg = cfg
        self.img_ids = img_ids
        self.gt_dict = gt_dict
        self.mode = mode
        
    def __len__(self):
        return len(self.img_ids)
    
    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        
        # 加载图像
        if self.mode == "train":
            img_path = find_image_path(self.cfg.TRAIN_DIR, img_id)
        else:
            img_path = find_image_path(self.cfg.TEST_DIR, img_id)
        
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = img.shape[:2]
        
        # Pad to square
        img_sq, (pad_l, pad_t, sq_size, _, _) = pad_to_square(img)
        
        # Ground truth坐标转换到square空间（归一化到[0,1]）
        if self.mode == "train":
            gt_x, gt_y = self.gt_dict[img_id]
            # GT是原图像素坐标 → 加padding转到square空间 → 归一化
            gt_x_sq = (gt_x + pad_l) / sq_size
            gt_y_sq = (gt_y + pad_t) / sq_size
            
            # 确保在[0,1]范围内
            gt_x_sq = np.clip(gt_x_sq, 0.0, 1.0)
            gt_y_sq = np.clip(gt_y_sq, 0.0, 1.0)
        
        # Augmentation
        if self.mode == "train":
            img_sq, gt_x_sq, gt_y_sq = self._augment(img_sq, gt_x_sq, gt_y_sq)
        
        # Resize
        img_resized = cv2.resize(img_sq, (self.cfg.INPUT_SIZE, self.cfg.INPUT_SIZE), 
                                 interpolation=cv2.INTER_LINEAR)
        
        # 生成heatmap
        if self.mode == "train":
            heatmap = generate_gaussian_heatmap(
                gt_x_sq, gt_y_sq,
                self.cfg.GAUSSIAN_SIGMA,
                self.cfg.GAUSSIAN_AMPLITUDE,
                self.cfg.HEATMAP_SIZE,
                self.cfg.HEATMAP_SIZE
            )
            heatmap = torch.from_numpy(heatmap).unsqueeze(0)  # (1, H, W)
        else:
            heatmap = torch.zeros(1, 1, 1)  # dummy
        
        # Normalize
        img_tensor = torch.from_numpy(normalize_rgb(img_resized))
        
        # 返回额外信息用于反变换
        meta = {
            'img_id': img_id,
            'pad_l': pad_l,
            'pad_t': pad_t,
            'sq_size': sq_size,
            'orig_w': orig_w,
            'orig_h': orig_h
        }
        
        return img_tensor, heatmap, meta
    
    def _augment(self, img, x, y):
        """数据增强（在square空间进行）"""
        H, W = img.shape[:2]
        
        # Horizontal flip
        if random.random() < self.cfg.AUG_HFLIP:
            img = cv2.flip(img, 1)
            x = 1.0 - x
        
        # Vertical flip
        if random.random() < self.cfg.AUG_VFLIP:
            img = cv2.flip(img, 0)
            y = 1.0 - y
        
        # Rotation
        if random.random() < self.cfg.AUG_ROT:
            angle = random.uniform(-self.cfg.AUG_ROT_DEG, self.cfg.AUG_ROT_DEG)
            cx, cy = W / 2, H / 2
            M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
            img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, 
                                borderMode=cv2.BORDER_REFLECT_101)
            
            # 旋转坐标
            px, py = x * W, y * H
            cos_a = math.cos(math.radians(angle))
            sin_a = math.sin(math.radians(angle))
            px_new = cos_a * (px - cx) - sin_a * (py - cy) + cx
            py_new = sin_a * (px - cx) + cos_a * (py - cy) + cy
            x = px_new / W
            y = py_new / H
        
        # Brightness & Contrast
        if random.random() < self.cfg.AUG_BC:
            alpha = random.uniform(0.85, 1.15)  # contrast
            beta = random.uniform(-20, 20)      # brightness
            img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
        
        # Elastic transform (简化版)
        if random.random() < self.cfg.AUG_ELASTIC:
            img = self._elastic_transform(img, alpha=50, sigma=5)
        
        # Clip coordinates
        x = np.clip(x, 0.0, 1.0)
        y = np.clip(y, 0.0, 1.0)
        
        return img, x, y
    
    def _elastic_transform(self, img, alpha, sigma):
        """简单弹性变换"""
        random_state = np.random.RandomState(None)
        shape = img.shape[:2]
        
        dx = cv2.GaussianBlur((random_state.rand(*shape) * 2 - 1), (0, 0), sigma) * alpha
        dy = cv2.GaussianBlur((random_state.rand(*shape) * 2 - 1), (0, 0), sigma) * alpha
        
        x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
        indices = (y + dy).astype(np.float32), (x + dx).astype(np.float32)
        
        img_deformed = cv2.remap(img, indices[1], indices[0], 
                                 interpolation=cv2.INTER_LINEAR, 
                                 borderMode=cv2.BORDER_REFLECT_101)
        return img_deformed


# =========================
# Model: Simplified U-Net for Heatmap
# =========================
class SimpleHeatmapNet(nn.Module):
    """简化版U-Net，确保输出256x256"""
    def __init__(self, heatmap_size=256):
        super().__init__()
        self.heatmap_size = heatmap_size
        
        # Encoder (简单CNN)
        self.enc1 = self._conv_block(3, 32)      # 512 -> 256
        self.enc2 = self._conv_block(32, 64)     # 256 -> 128
        self.enc3 = self._conv_block(64, 128)    # 128 -> 64
        self.enc4 = self._conv_block(128, 256)   # 64 -> 32
        
        self.pool = nn.MaxPool2d(2)
        
        # Bridge
        self.bridge = self._conv_block(256, 512)
        
        # Decoder
        self.up4 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec4 = self._conv_block(512, 256)
        
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = self._conv_block(256, 128)
        
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = self._conv_block(128, 64)
        
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = self._conv_block(64, 32)
        
        # Final layer: 256x256 -> 256x256 (heatmap)
        self.final = nn.Conv2d(32, 1, 1)
    
    def _conv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)       # 512
        e2 = self.enc2(self.pool(e1))  # 256
        e3 = self.enc3(self.pool(e2))  # 128
        e4 = self.enc4(self.pool(e3))  # 64
        
        # Bridge
        b = self.bridge(self.pool(e4))  # 32
        
        # Decoder
        d4 = self.up4(b)  # 64
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.dec4(d4)
        
        d3 = self.up3(d4)  # 128
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)
        
        d2 = self.up2(d3)  # 256
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)
        
        d1 = self.up1(d2)  # 512
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        
        # Final: 512 -> 256 (downsample) + ReLU确保非负
        out = self.final(d1)  # Still 512x512
        out = F.interpolate(out, size=(self.heatmap_size, self.heatmap_size), 
                           mode='bilinear', align_corners=False)
        out = torch.relu(out)  # 确保输出非负（高斯热图都是正值）
        
        return out


# =========================
# Loss
# =========================
class HeatmapVarianceLoss(nn.Module):
    """Heatmap MSE + 方差惩罚"""
    def __init__(self, variance_lambda=0.15):
        super().__init__()
        self.mse = nn.MSELoss()
        self.variance_lambda = variance_lambda
    
    def forward(self, pred_heatmap, gt_heatmap):
        # MSE loss (主要损失)
        mse_loss = self.mse(pred_heatmap, gt_heatmap)
        
        # 移除方差损失，容易导致训练不稳定
        variance_loss = torch.tensor(0.0).to(pred_heatmap.device)
        
        total_loss = mse_loss
        return total_loss, mse_loss, variance_loss


# =========================
# Training
# =========================
def train_one_epoch(cfg, model, loader, criterion, optimizer, scaler, epoch):
    model.train()
    running_loss = 0.0
    running_mse = 0.0
    running_var = 0.0
    
    for img, heatmap_gt, meta in loader:
        img = img.to(cfg.DEVICE)
        heatmap_gt = heatmap_gt.to(cfg.DEVICE)
        
        optimizer.zero_grad()
        
        if cfg.AMP:
            with torch.cuda.amp.autocast():
                heatmap_pred = model(img)
                loss, mse_loss, var_loss = criterion(heatmap_pred, heatmap_gt)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            heatmap_pred = model(img)
            loss, mse_loss, var_loss = criterion(heatmap_pred, heatmap_gt)
            loss.backward()
            optimizer.step()
        
        running_loss += loss.item()
        running_mse += mse_loss.item()
        running_var += var_loss.item()
    
    epoch_loss = running_loss / len(loader)
    epoch_mse = running_mse / len(loader)
    epoch_var = running_var / len(loader)
    return epoch_loss, epoch_mse, epoch_var


def validate(cfg, model, loader, gt_dict):
    """验证：计算竞赛MSE（修正坐标系统）"""
    model.eval()
    errors = []
    debug_count = 0
    
    with torch.no_grad():
        for img, _, meta in loader:
            img = img.to(cfg.DEVICE)
            
            # 前向推理
            heatmap_pred = model(img)
            
            # Soft-argmax解码
            B = heatmap_pred.size(0)
            for i in range(B):
                hm = heatmap_pred[i, 0]  # (H, W)
                
                # Debug: 检查heatmap统计信息
                if debug_count < 2:
                    hm_min = hm.min().item()
                    hm_max = hm.max().item()
                    hm_mean = hm.mean().item()
                    hm_std = hm.std().item()
                    print(f"    Heatmap stats: min={hm_min:.4f} max={hm_max:.4f} mean={hm_mean:.4f} std={hm_std:.4f}")
                
                x_norm, y_norm = soft_argmax_2d(hm)
                
                # 反变换到原图坐标
                img_id = meta['img_id'][i]
                pad_l = meta['pad_l'][i].item()
                pad_t = meta['pad_t'][i].item()
                sq_size = meta['sq_size'][i].item()
                orig_w = meta['orig_w'][i].item()
                orig_h = meta['orig_h'][i].item()
                
                # 归一化坐标 → 原图坐标
                x_sq = x_norm.item() * sq_size
                y_sq = y_norm.item() * sq_size
                
                x_orig = x_sq - pad_l
                y_orig = y_sq - pad_t
                
                # 边界clip
                x_orig = max(0.0, min(x_orig, orig_w - 1))
                y_orig = max(0.0, min(y_orig, orig_h - 1))
                
                # 计算MSE
                if img_id in gt_dict:
                    gt_x, gt_y = gt_dict[img_id]
                    err = mse_xy((x_orig, y_orig), (gt_x, gt_y))
                    errors.append(err)
                    
                    # Debug输出
                    if debug_count < 2:
                        print(f"    {img_id}: x_norm={x_norm.item():.3f} y_norm={y_norm.item():.3f}")
                        print(f"            Pred=({x_orig:.0f},{y_orig:.0f}) GT=({gt_x:.0f},{gt_y:.0f}) MSE={err:.0f}")
                        debug_count += 1
    
    avg_mse = np.mean(errors) if errors else 999.0
    return avg_mse


# =========================
# Inference with TTA
# =========================
def predict_with_tta(cfg, model, img_tensor, meta):
    """TTA推理"""
    model.eval()
    predictions = []
    weights = []
    
    with torch.no_grad():
        for flip in cfg.TTA_FLIPS:
            img_tta = img_tensor.clone()
            
            # Apply flip
            if flip == 'h':
                img_tta = torch.flip(img_tta, dims=[3])  # horizontal flip
            elif flip == 'v':
                img_tta = torch.flip(img_tta, dims=[2])  # vertical flip
            
            # Forward
            heatmap = model(img_tta.to(cfg.DEVICE))
            hm = heatmap[0, 0].cpu()  # (H, W)
            
            # Reverse flip on heatmap
            if flip == 'h':
                hm = torch.flip(hm, dims=[1])
            elif flip == 'v':
                hm = torch.flip(hm, dims=[0])
            
            # Soft-argmax
            x_norm, y_norm = soft_argmax_2d(hm)
            
            predictions.append((x_norm.item(), y_norm.item()))
            weights.append(1.0 if flip == 'none' else 0.8)
    
    # Weighted average
    weights = np.array(weights)
    weights = weights / weights.sum()
    
    x_avg = sum(p[0] * w for p, w in zip(predictions, weights))
    y_avg = sum(p[1] * w for p, w in zip(predictions, weights))
    
    # 反变换到原图
    pad_l = meta['pad_l'].item()
    pad_t = meta['pad_t'].item()
    sq_size = meta['sq_size'].item()
    
    x_sq = x_avg * sq_size
    y_sq = y_avg * sq_size
    
    x_orig = x_sq - pad_l
    y_orig = y_sq - pad_t
    
    return x_orig, y_orig


# =========================
# Main Training Loop
# =========================
def main():
    cfg = Config()
    seed_everything(cfg.SEED)
    
    print(f"Device: {cfg.DEVICE}")
    print(f"KFold: {cfg.KFOLD_SPLITS}")
    
    # Load data
    train_ids = list_image_ids(cfg.TRAIN_DIR)
    test_ids = list_image_ids(cfg.TEST_DIR)
    gt_dict = load_gt_dict(cfg.GT_CSV)
    
    print(f"Train: {len(train_ids)}, Test: {len(test_ids)}")
    
    # KFold CV
    kf = KFold(n_splits=cfg.KFOLD_SPLITS, shuffle=True, random_state=cfg.SEED)
    fold_results = []
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(train_ids)):
        print(f"\n{'='*50}")
        print(f"Fold {fold+1}/{cfg.KFOLD_SPLITS}")
        print(f"{'='*50}")
        
        fold_train_ids = [train_ids[i] for i in train_idx]
        fold_val_ids = [train_ids[i] for i in val_idx]
        
        # Datasets
        train_ds = HeatmapDataset(cfg, fold_train_ids, gt_dict, mode="train")
        val_ds = HeatmapDataset(cfg, fold_val_ids, gt_dict, mode="train")
        
        train_loader = DataLoader(train_ds, batch_size=cfg.BS, shuffle=True, 
                                   num_workers=cfg.NUM_WORKERS, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=cfg.BS, shuffle=False, 
                                num_workers=cfg.NUM_WORKERS, pin_memory=True)
        
        # Model
        model = SimpleHeatmapNet(heatmap_size=cfg.HEATMAP_SIZE).to(cfg.DEVICE)
        
        # Loss & Optimizer
        criterion = HeatmapVarianceLoss(variance_lambda=cfg.VARIANCE_PENALTY_LAMBDA)
        optimizer = optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WD)
        scheduler = CosineAnnealingLR(optimizer, T_max=cfg.EPOCHS)
        scaler = torch.cuda.amp.GradScaler() if cfg.AMP else None
        
        # Training
        best_val_mse = 999.0
        patience_counter = 0
        
        for epoch in range(cfg.EPOCHS):
            train_loss, train_mse, train_var = train_one_epoch(
                cfg, model, train_loader, criterion, optimizer, scaler, epoch
            )
            
            val_mse = validate(cfg, model, val_loader, gt_dict)
            scheduler.step()
            
            print(f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, "
                  f"Train MSE={train_mse:.4f}, Val MSE={val_mse:.4f}")
            
            # 如果前3个epoch还是999，说明有严重问题
            if epoch < 3 and val_mse > 900:
                print(f"  ⚠ Val MSE={val_mse:.1f} 异常高，检查数据pipeline...")
            
            # Save best
            if val_mse < best_val_mse:
                best_val_mse = val_mse
                patience_counter = 0
                ckpt_path = os.path.join(cfg.CKPT_DIR, f"best_fold{fold}.pt")
                torch.save(model.state_dict(), ckpt_path)
                print(f"✓ Saved best model: {ckpt_path}")
            else:
                patience_counter += 1
                if patience_counter >= cfg.PATIENCE:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
        
        fold_results.append({'fold': fold, 'val_mse': best_val_mse})
        print(f"Fold {fold+1} Best Val MSE: {best_val_mse:.4f}")
    
    # Summary
    print(f"\n{'='*50}")
    print("Cross-Validation Summary")
    print(f"{'='*50}")
    for res in fold_results:
        print(f"Fold {res['fold']+1}: {res['val_mse']:.4f}")
    avg_cv_mse = np.mean([r['val_mse'] for r in fold_results])
    print(f"Average CV MSE: {avg_cv_mse:.4f}")
    
    # Test Prediction
    print(f"\n{'='*50}")
    print("Generating Test Predictions")
    print(f"{'='*50}")
    
    test_ds = HeatmapDataset(cfg, test_ids, {}, mode="test")
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=cfg.NUM_WORKERS)
    
    # Ensemble prediction
    submissions = []
    
    # 选择top-k fold
    sorted_folds = sorted(fold_results, key=lambda x: x['val_mse'])[:cfg.ENSEMBLE_TOPK]
    
    for res in sorted_folds:
        fold = res['fold']
        ckpt_path = os.path.join(cfg.CKPT_DIR, f"best_fold{fold}.pt")
        
        model = SimpleHeatmapNet(heatmap_size=cfg.HEATMAP_SIZE).to(cfg.DEVICE)
        model.load_state_dict(torch.load(ckpt_path))
        model.eval()
        
        fold_preds = []
        for img, _, meta in test_loader:
            x_pred, y_pred = predict_with_tta(cfg, model, img, meta)
            img_id = meta['img_id'][0]
            fold_preds.append({'data': int(img_id), 'Fovea_X': x_pred, 'Fovea_Y': y_pred})
        
        submissions.append(pd.DataFrame(fold_preds))
        print(f"  Fold {fold+1} prediction done")
    
    # Average ensemble
    df_final = submissions[0].copy()
    for i in range(1, len(submissions)):
        df_final['Fovea_X'] += submissions[i]['Fovea_X']
        df_final['Fovea_Y'] += submissions[i]['Fovea_Y']
    
    df_final['Fovea_X'] /= len(submissions)
    df_final['Fovea_Y'] /= len(submissions)
    
    df_final.to_csv(cfg.SUBMISSION_PATH, index=False)
    print(f"✓ Submission saved: {cfg.SUBMISSION_PATH}")


if __name__ == "__main__":
    main()