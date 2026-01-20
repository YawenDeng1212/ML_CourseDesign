"""
train_retina_v8.py

目的：在你现有 ResNet34-UNet 框架上，融合 retina-unet 预处理经验，
同时加强对细小血管的学习（血管优先随机裁剪 + Focal Tversky Loss）。

说明：
- 只负责训练和保存 K-fold 的 best_fold*.pt
- 预测和后处理仍然用你现在的 predict_only.py（ResNet34UNet 一致）
"""

import os
import sys
import math
import time
import random
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import cv2
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from torchvision.models import ResNet34_Weights
import torchvision.transforms.functional as TF


# ==================== 配置参数 ====================
class Config:
    # 路径
    BASE_DIR = r"E:\MLtask_5\segmentation"
    OUT_DIR = r"E:\MLtask_5\output-v8"   # 建议新目录，以免和之前搞混

    # 训练参数
    IMG_SIZE = 512
    EPOCHS = 120
    BATCH_SIZE = 4
    LR = 1e-3
    WEIGHT_DECAY = 1e-4
    KFOLD = 5
    SEED = 42

    # Retina 风格预处理参数
    USE_RETINA_PREPROC = True
    RETINA_GAMMA_TRAIN_RANGE = (0.9, 1.4)  # 训练时随机 gamma
    RETINA_GAMMA_EVAL = 1.2               # 验证固定 gamma

    # 基于血管的随机裁剪（加强细血管）
    USE_VESSEL_CROP = True
    CROP_PROB = 0.7           # 训练时有一定概率做 vessel crop
    CROP_SIZE = 384           # 先裁 384x384，再 resize 到 512
    CROP_MIN_VESSEL_FRAC = 0.002  # patch 中血管比例下限，保证不是全背景
    CROP_TRY_MAX = 10         # 最多尝试 N 次找“血管多一点”的 patch

    # Data Augmentation
    ROT_ANGLE = 25
    SCALE_RANGE = (0.9, 1.1)
    BRIGHTNESS = (0.8, 1.2)
    CONTRAST = (0.8, 1.2)

    # 混合损失：BCE + Focal Tversky
    FT_ALPHA = 0.7    # 偏大，更多惩罚 FN -> 有利于细血管
    FT_BETA = 0.3
    FT_GAMMA = 0.75


# ==================== Utils ====================
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def list_files_recursive(root: Path, exts=IMG_EXTS) -> List[Path]:
    files = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            files.append(p)
    return sorted(files)


def build_pairs(train_img_dir: Path, train_mask_dir: Path) -> List[Tuple[Path, Path]]:
    img_files = list_files_recursive(train_img_dir)
    mask_files = list_files_recursive(train_mask_dir)

    mask_map: Dict[str, Path] = {m.stem: m for m in mask_files}

    pairs = []
    for img in img_files:
        stem = img.stem
        if stem in mask_map:
            pairs.append((img, mask_map[stem]))

    if len(pairs) == 0:
        raise RuntimeError("未找到匹配的图像-标签对，请检查 train/image 与 train/label 的文件名是否对得上。")
    return pairs


# ==================== Dataset ====================
class FundusVesselDataset(Dataset):
    """
    关键改进：
    1) retina 风格预处理（灰度 + 标准化 + CLAHE + gamma）
    2) 基于血管的随机裁剪：优先裁出血管丰富 patch，强化细血管学习
    """
    def __init__(
        self,
        items: List[Tuple[Path, Optional[Path]]],
        img_size: int = 512,
        is_train: bool = True,
        cfg: Optional[Config] = None
    ):
        self.items = items
        self.img_size = img_size
        self.is_train = is_train
        self.cfg = cfg or Config()

        # 灰度输入，后面再做 normalize
        self.mean = 0.5
        self.std = 0.5

        # Retina-unet 用到的 CLAHE
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    # --------- retina-unet 风格预处理 ---------
    def retina_preprocess_gray(self, img_np: np.ndarray, gamma: float) -> np.ndarray:
        """
        img_np: uint8 灰度 [H,W]
        步骤：
        1) 转 [0,1] 并做 per-image 标准化
        2) 归一化回 [0,1]
        3) CLAHE (直方图均衡)
        4) gamma 变换
        返回 uint8 [H,W]
        """
        img = img_np.astype(np.float32) / 255.0

        # per-image 标准化
        mean = img.mean()
        std = img.std() + 1e-8
        img = (img - mean) / std

        # 拉回 [0,1]
        min_v, max_v = img.min(), img.max()
        img = (img - min_v) / (max_v - min_v + 1e-8)

        # CLAHE
        img_uint8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
        img_eq = self.clahe.apply(img_uint8).astype(np.float32) / 255.0

        # gamma
        img_gamma = np.power(img_eq, gamma)
        img_out = np.clip(img_gamma * 255.0, 0, 255).astype(np.uint8)
        return img_out

    # --------- 基于血管的随机裁剪（加强细小血管） ---------
    def random_vessel_crop(self, img_np: np.ndarray, mask_np: np.ndarray, crop_size: int) -> Tuple[np.ndarray, np.ndarray]:
        H, W = mask_np.shape
        if (H < crop_size) or (W < crop_size):
            # 太小就不裁
            return img_np, mask_np

        # vessel mask: 1 = 血管（原始 label 中白）
        vessel01 = (mask_np > 128).astype(np.uint8)

        for _ in range(self.cfg.CROP_TRY_MAX):
            y = random.randint(0, H - crop_size)
            x = random.randint(0, W - crop_size)
            patch_vessel = vessel01[y:y + crop_size, x:x + crop_size]
            frac = patch_vessel.mean()
            if frac >= self.cfg.CROP_MIN_VESSEL_FRAC:
                return (
                    img_np[y:y + crop_size, x:x + crop_size],
                    mask_np[y:y + crop_size, x:x + crop_size],
                )

        # 实在找不到，就随便裁一个
        y = random.randint(0, H - crop_size)
        x = random.randint(0, W - crop_size)
        return (
            img_np[y:y + crop_size, x:x + crop_size],
            mask_np[y:y + crop_size, x:x + crop_size],
        )

    def _augment(self, img: Image.Image, mask: Optional[Image.Image]):
        # 水平翻转
        if random.random() < 0.5:
            img = TF.hflip(img)
            if mask is not None:
                mask = TF.hflip(mask)
        # 垂直翻转
        if random.random() < 0.5:
            img = TF.vflip(img)
            if mask is not None:
                mask = TF.vflip(mask)
        # 90 度旋转
        if random.random() < 0.5:
            k = random.randint(0, 3)
            if k > 0:
                img = img.rotate(90 * k, expand=True)
                if mask is not None:
                    mask = mask.rotate(90 * k, expand=True)
        # 小角度旋转
        if random.random() < 0.5:
            angle = random.uniform(-self.cfg.ROT_ANGLE, self.cfg.ROT_ANGLE)
            img = TF.rotate(img, angle, interpolation=TF.InterpolationMode.BILINEAR, fill=0)
            if mask is not None:
                mask = TF.rotate(mask, angle, interpolation=TF.InterpolationMode.NEAREST, fill=0)
        # 轻微缩放
        if random.random() < 0.3:
            scale = random.uniform(*self.cfg.SCALE_RANGE)
            img = TF.affine(
                img, angle=0, translate=(0, 0), scale=scale, shear=0,
                interpolation=TF.InterpolationMode.BILINEAR, fill=0
            )
            if mask is not None:
                mask = TF.affine(
                    mask, angle=0, translate=(0, 0), scale=scale, shear=0,
                    interpolation=TF.InterpolationMode.NEAREST, fill=0
                )
        # 亮度/对比度
        if random.random() < 0.5:
            b = random.uniform(*self.cfg.BRIGHTNESS)
            c = random.uniform(*self.cfg.CONTRAST)
            img = TF.adjust_brightness(img, b)
            img = TF.adjust_contrast(img, c)

        return img, mask

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        img_path, mask_path = self.items[idx]

        # 灰度读入
        img_pil = Image.open(img_path).convert("L")
        mask_pil = Image.open(mask_path).convert("L") if mask_path is not None else None

        img_np = np.array(img_pil, dtype=np.uint8)
        mask_np = np.array(mask_pil, dtype=np.uint8) if mask_pil is not None else None

        # -------- 基于血管的随机裁剪（仅训练） --------
        if self.is_train and mask_np is not None and self.cfg.USE_VESSEL_CROP:
            if random.random() < self.cfg.CROP_PROB:
                img_np, mask_np = self.random_vessel_crop(
                    img_np, mask_np, crop_size=self.cfg.CROP_SIZE
                )

        # -------- retina-unet 风格预处理 --------
        if self.cfg.USE_RETINA_PREPROC:
            if self.is_train:
                gamma = random.uniform(*self.cfg.RETINA_GAMMA_TRAIN_RANGE)
            else:
                gamma = self.cfg.RETINA_GAMMA_EVAL
            img_np = self.retina_preprocess_gray(img_np, gamma=gamma)

        # 转回 PIL 做几何增强
        img_pil = Image.fromarray(img_np)
        if mask_np is not None:
            mask_pil = Image.fromarray(mask_np)

        if self.is_train:
            img_pil, mask_pil = self._augment(img_pil, mask_pil)

        # 统一 resize 到网络输入大小
        img_pil = TF.resize(
            img_pil,
            (self.img_size, self.img_size),
            interpolation=TF.InterpolationMode.BILINEAR
        )
        if mask_pil is not None:
            mask_pil = TF.resize(
                mask_pil,
                (self.img_size, self.img_size),
                interpolation=TF.InterpolationMode.NEAREST
            )

        # 转 tensor + normalize
        img_t = torch.from_numpy(np.array(img_pil, dtype=np.float32) / 255.0).unsqueeze(0)
        img_t = TF.normalize(img_t, [self.mean], [self.std])

        if mask_pil is None:
            return {
                "image": img_t,
                "img_path": str(img_path),
            }

        mask_np = np.array(mask_pil, dtype=np.uint8)
        # 你已确认：label 中 “血管是白的”
        vessel = (mask_np > 128).astype(np.float32)
        mask_t = torch.from_numpy(vessel).unsqueeze(0)

        return {
            "image": img_t,
            "mask": mask_t,
            "img_path": str(img_path),
            "mask_path": str(mask_path),
        }


# ==================== Model ====================
class ConvBnRelu(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, p=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=k, padding=p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv = ConvBnRelu(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class ResNet34UNet(nn.Module):
    """
    和你 predict_only.py 里使用的结构保持一致：
    - 1 通道输入
    - ResNet34 encoder + UNet decoder
    """
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        base = models.resnet34(weights=weights)

        self.enc0 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False),
            base.bn1,
            base.relu
        )
        if pretrained:
            self.enc0[0].weight.data = base.conv1.weight.data.mean(dim=1, keepdim=True)

        self.pool = base.maxpool
        self.enc1 = base.layer1
        self.enc2 = base.layer2
        self.enc3 = base.layer3
        self.enc4 = base.layer4

        self.center = ConvBnRelu(512, 512)
        self.dec4 = UpBlock(512, 512, 256)
        self.dec3 = UpBlock(256, 256, 128)
        self.dec2 = UpBlock(128, 128, 64)
        self.dec1 = UpBlock(64, 64, 64)

        self.head = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
        )

    def forward(self, x):
        x0 = self.enc0(x)                 # /2
        x1 = self.enc1(self.pool(x0))     # /4
        x2 = self.enc2(x1)                # /8
        x3 = self.enc3(x2)                # /16
        x4 = self.enc4(x3)                # /32

        c = self.center(x4)
        d4 = self.dec4(c, x4)
        d3 = self.dec3(d4, x3)
        d2 = self.dec2(d3, x2)
        d1 = self.dec1(d2, x1)

        out = F.interpolate(d1, scale_factor=2.0, mode="bilinear", align_corners=False)
        out = self.head(out)
        out = F.interpolate(out, scale_factor=2.0, mode="bilinear", align_corners=False)
        return out


# ==================== Loss ====================
def dice_coeff(prob: torch.Tensor, target: torch.Tensor, eps: float = 1e-6):
    prob = prob.contiguous()
    target = target.contiguous()
    inter = (prob * target).sum(dim=(2, 3))
    union = prob.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    dice = (2.0 * inter + eps) / (union + eps)
    return dice.mean()


class FocalTverskyLoss(nn.Module):
    """
    对细小血管/小目标更友好：
    alpha 较大 -> 更侧重减少 FN（漏检）
    beta 较小 -> FP 惩罚相对小一些，允许适当“长”一点
    """
    def __init__(self, alpha=0.7, beta=0.3, gamma=0.75):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def forward(self, logits, target):
        prob = torch.sigmoid(logits)
        prob = prob.contiguous()
        target = target.contiguous()

        tp = (prob * target).sum(dim=(2, 3))
        fp = (prob * (1 - target)).sum(dim=(2, 3))
        fn = ((1 - prob) * target).sum(dim=(2, 3))

        tversky = tp / (tp + self.alpha * fn + self.beta * fp + 1e-6)
        loss = torch.pow(1 - tversky, self.gamma)
        return loss.mean()


class CombinedLoss(nn.Module):
    """BCE + Focal Tversky"""
    def __init__(self, cfg: Config):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.ft = FocalTverskyLoss(
            alpha=cfg.FT_ALPHA, beta=cfg.FT_BETA, gamma=cfg.FT_GAMMA
        )

    def forward(self, logits, target):
        bce_loss = self.bce(logits, target)
        ft_loss = self.ft(logits, target)
        return 0.5 * bce_loss + 0.5 * ft_loss


# ==================== Train / Eval ====================
@torch.no_grad()
def evaluate(model, loader, device, cfg: Config):
    model.eval()
    losses, dices = [], []
    loss_fn = CombinedLoss(cfg)

    for batch in loader:
        img = batch["image"].to(device)
        mask = batch["mask"].to(device)

        logits = model(img)
        loss = loss_fn(logits, mask).item()

        prob = torch.sigmoid(logits)
        dice = dice_coeff((prob > 0.5).float(), mask).item()

        losses.append(loss)
        dices.append(dice)

    return float(np.mean(losses)), float(np.mean(dices))


def train_one_fold(fold_id, train_items, val_items, cfg: Config, device):
    seed_everything(cfg.SEED + fold_id)

    train_ds = FundusVesselDataset(train_items, img_size=cfg.IMG_SIZE, is_train=True, cfg=cfg)
    val_ds = FundusVesselDataset(val_items, img_size=cfg.IMG_SIZE, is_train=False, cfg=cfg)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True,
        num_workers=0, pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False,
        num_workers=0, pin_memory=(device.type == "cuda")
    )

    model = ResNet34UNet(pretrained=True).to(device)
    loss_fn = CombinedLoss(cfg)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.EPOCHS)

    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    out_dir = Path(cfg.OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / f"best_fold{fold_id}.pt"

    best_dice = -1.0

    for epoch in range(1, cfg.EPOCHS + 1):
        model.train()
        epoch_losses = []

        for batch in train_loader:
            img = batch["image"].to(device)
            mask = batch["mask"].to(device)

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                logits = model(img)
                loss = loss_fn(logits, mask)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            epoch_losses.append(loss.item())

        sch.step()
        val_loss, val_dice = evaluate(model, val_loader, device, cfg)

        print(
            f"[Fold {fold_id}] Epoch {epoch:03d}/{cfg.EPOCHS} | "
            f"TrainLoss {np.mean(epoch_losses):.4f} | "
            f"ValLoss {val_loss:.4f} | ValDice {val_dice:.4f}"
        )

        if val_dice > best_dice:
            best_dice = val_dice
            torch.save({"model": model.state_dict()}, best_path)
            print(f"  -> 保存最佳模型 (Dice: {best_dice:.4f})")

    return best_path


# ==================== Main ====================
def main():
    cfg = Config()
    seed_everything(cfg.SEED)

    base = Path(cfg.BASE_DIR)
    train_dir = base / "train"
    test_dir = base / "test"

    if not train_dir.exists() or not test_dir.exists():
        raise FileNotFoundError("未找到 train/test 目录，请检查 BASE_DIR")

    train_img_dir = train_dir / "image"
    train_mask_dir = train_dir / "label"

    pairs = build_pairs(train_img_dir, train_mask_dir)
    print(f"[Info] 训练样本对: {len(pairs)}")
    print(f"[Info] 输出目录 : {cfg.OUT_DIR}")

    out_dir = Path(cfg.OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Info] device: {device}")
    if device.type == "cuda":
        print(f"[Info] GPU: {torch.cuda.get_device_name(0)}")

    # K-fold 划分
    idxs = np.arange(len(pairs))
    rng = np.random.default_rng(cfg.SEED)
    rng.shuffle(idxs)
    folds = np.array_split(idxs, cfg.KFOLD)

    best_ckpts = []
    for fold_id in range(cfg.KFOLD):
        print(f"\n{'='*60}\n开始训练 Fold {fold_id}\n{'='*60}")
        val_idx = folds[fold_id]
        train_idx = np.concatenate([folds[i] for i in range(cfg.KFOLD) if i != fold_id])

        train_items = [pairs[i] for i in train_idx]
        val_items = [pairs[i] for i in val_idx]

        ckpt = train_one_fold(fold_id, train_items, val_items, cfg, device)
        best_ckpts.append(ckpt)

    print("\n训练完成，best_fold*.pt 已保存到：", cfg.OUT_DIR)
    print("之后请在 predict_only.py 中把 MODEL_DIR 改成这里，重新加载这些权重做预测。")


if __name__ == "__main__":
    main()