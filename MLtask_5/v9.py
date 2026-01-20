import os
import sys
import random
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.morphology import (
    remove_small_objects, remove_small_holes, disk, opening, skeletonize
)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from torchvision.models import ResNet34_Weights
import torchvision.transforms.functional as TF


# ==================== 配置参数 ====================
class Config:
    BASE_DIR = r"E:\MLtask_5\segmentation"
    OUT_DIR = r"E:\MLtask_5\output-v9"

    IMG_SIZE = 512
    EPOCHS = 100
    BATCH_SIZE = 4
    LR = 1e-3
    WEIGHT_DECAY = 1e-4
    KFOLD = 5
    SEED = 42

    USE_TTA = True

    # 多尺度预测
    USE_MULTISCALE = True
    MULTISCALE_SIZES = [480, 512, 544]

    # 二值化策略（更保细血管）
    USE_HYSTERESIS = True
    TH_LOW = 0.30      # ↓ 比原来 0.35 略低，弱血管更容易被“捞起来”
    TH_HIGH = 0.55

    # 后处理（保守：避免糊粗）
    USE_POSTPROCESS = True
    MIN_OBJ_SIZE = 5   # ↓ 原来 10，保留更小的一些细分支
    HOLE_AREA_TH = 15  # ↓ 原来 20
    OPEN_DISK = 1

    # ===== 端点桥接（把小点/小段连起来）=====
    USE_BRIDGE = True
    BRIDGE_MAX_DIST = 12           # 端点最大连接距离（像素）
    BRIDGE_COS_TH = 0.65           # 方向一致阈值（越大越严格，0.6~0.8）
    BRIDGE_MIN_MEAN_PROB = 0.22    # 连接线沿途平均概率阈值（越大越保守）
    BRIDGE_MIN_WEAK_FRAC = 0.55    # 沿连接线 prob>TH_LOW 的比例阈值
    BRIDGE_THICKNESS = 1           # 连接线粗细（1最保守）

    # ===== soft-clDice（连通性损失）=====
    # 先关掉，看能否恢复到你之前 0.78 左右
    USE_CLDICE = False             # 原来 True
    CLDICE_LAMBDA = 0.35
    CLDICE_ITER = 10

    # ===== 输出极性 =====
    # True: 血管=255，背景=0 （你现在习惯用的）
    OUTPUT_VESSEL_WHITE = True


# ==================== Utils ====================
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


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
        if img.stem in mask_map:
            pairs.append((img, mask_map[img.stem]))

    if len(pairs) == 0:
        raise RuntimeError("未找到匹配的图像-标签对，请检查文件名 stem 是否一致。")
    return pairs


def rle_encode_fortran(mask01: np.ndarray) -> str:
    """
    RLE：列优先(Fortran order)，从1开始
    mask01: 2D, 1 表示需要编码的区域（血管区域）
    """
    if mask01.ndim != 2:
        raise ValueError("mask01 must be 2D")
    pixels = mask01.T.flatten()  # Fortran order
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(map(str, runs))


def hysteresis_binarize(prob: np.ndarray, th_low=0.35, th_high=0.55) -> np.ndarray:
    """
    滞后阈值：强置信(prob>=th_high)做种子，弱置信(prob>=th_low)做候选
    只保留与种子连通的候选
    """
    strong = prob >= th_high
    weak = prob >= th_low

    labels, n = ndimage.label(weak)
    if n == 0:
        return np.zeros_like(prob, dtype=np.uint8)

    keep = np.unique(labels[strong])
    keep = keep[keep != 0]
    out = np.isin(labels, keep)
    return out.astype(np.uint8)


def _endpoint_dirs_from_skel(skel: np.ndarray):
    """
    给骨架端点估计局部方向：端点只有一个骨架邻居，方向=端点->邻居的反方向（延伸方向）
    返回 endpoints coords (N,2) 与 dirs (N,2) 单位向量 (dy,dx)
    """
    sk = skel.astype(np.uint8)
    # 邻域计数（8连通）
    neigh = ndimage.convolve(sk, np.ones((3, 3), dtype=np.uint8), mode="constant", cval=0) - sk
    endpoints = np.logical_and(sk == 1, neigh == 1)
    pts = np.argwhere(endpoints)  # (y,x)

    dirs = []
    for (y, x) in pts:
        y0, y1 = max(0, y - 1), min(sk.shape[0], y + 2)
        x0, x1 = max(0, x - 1), min(sk.shape[1], x + 2)
        patch = sk[y0:y1, x0:x1].copy()
        patch[y - y0, x - x0] = 0
        nb = np.argwhere(patch == 1)
        if len(nb) != 1:
            dirs.append((0.0, 0.0))
            continue
        ny, nx = nb[0]
        ny = ny + y0
        nx = nx + x0
        # 邻居 -> 端点 方向（端点延伸方向）
        dy = float(y - ny)
        dx = float(x - nx)
        nrm = (dy * dy + dx * dx) ** 0.5 + 1e-8
        dirs.append((dy / nrm, dx / nrm))
    return pts, np.array(dirs, dtype=np.float32)


def _line_points(y0, x0, y1, x1):
    """Bresenham 线段采样，返回沿线像素坐标列表"""
    points = []
    dy = abs(y1 - y0)
    dx = abs(x1 - x0)
    sy = 1 if y0 < y1 else -1
    sx = 1 if x0 < x1 else -1
    err = dx - dy
    y, x = y0, x0
    while True:
        points.append((y, x))
        if y == y1 and x == x1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy
    return points


def bridge_gaps(vessel01: np.ndarray, prob: np.ndarray, cfg: Config) -> np.ndarray:
    """
    端点桥接：把断裂的小点/小段连起来（方向一致 + prob支持）
    - 先 skeletonize(vessel01)
    - 找端点，配对最近端点（<=BRIDGE_MAX_DIST）
    - 方向约束：端点延伸方向要和连接向量对齐
    - prob约束：连接线沿途 mean(prob) 够大、且 prob>TH_LOW 的比例够大
    """
    if not cfg.USE_BRIDGE:
        return vessel01
    if vessel01.sum() == 0:
        return vessel01

    skel = skeletonize(vessel01.astype(bool))
    pts, dirs = _endpoint_dirs_from_skel(skel)
    if len(pts) < 2:
        return vessel01

    used = np.zeros(len(pts), dtype=bool)
    mask = vessel01.astype(np.uint8).copy()
    H, W = mask.shape

    for i in range(len(pts)):
        if used[i]:
            continue
        yi, xi = pts[i]
        di = dirs[i]
        if di[0] == 0 and di[1] == 0:
            continue

        # 找最近且未使用的端点
        best_j = -1
        best_d = 1e9
        for j in range(i + 1, len(pts)):
            if used[j]:
                continue
            yj, xj = pts[j]
            dy = float(yj - yi)
            dx = float(xj - xi)
            dist = (dy * dy + dx * dx) ** 0.5
            if dist < 2 or dist > cfg.BRIDGE_MAX_DIST:
                continue
            if dist < best_d:
                best_d = dist
                best_j = j

        if best_j < 0:
            continue

        yj, xj = pts[best_j]
        dj = dirs[best_j]
        if dj[0] == 0 and dj[1] == 0:
            continue

        # 方向一致约束
        vy = float(yj - yi)
        vx = float(xj - xi)
        vn = (vy * vy + vx * vx) ** 0.5 + 1e-8
        uy, ux = vy / vn, vx / vn

        # 端点i的延伸方向应该指向 j：dot(di, u) 大
        # 端点j的延伸方向应该指向 i：dot(dj, -u) 大
        cos1 = di[0] * uy + di[1] * ux
        cos2 = dj[0] * (-uy) + dj[1] * (-ux)
        if (cos1 < cfg.BRIDGE_COS_TH) or (cos2 < cfg.BRIDGE_COS_TH):
            continue

        # prob 支持：沿连接线采样
        pts_line = _line_points(int(yi), int(xi), int(yj), int(xj))
        ps = []
        weak_ok = 0
        for (yy, xx) in pts_line:
            if 0 <= yy < H and 0 <= xx < W:
                p = float(prob[yy, xx])
                ps.append(p)
                if p >= cfg.TH_LOW:
                    weak_ok += 1
        if len(ps) < 3:
            continue

        mean_p = float(np.mean(ps))
        weak_frac = weak_ok / (len(ps) + 1e-8)

        if mean_p < cfg.BRIDGE_MIN_MEAN_PROB:
            continue
        if weak_frac < cfg.BRIDGE_MIN_WEAK_FRAC:
            continue

        # 画线连接（细线，避免糊粗）
        cv2.line(
            mask,
            (int(xi), int(yi)),
            (int(xj), int(yj)),
            color=1,
            thickness=int(cfg.BRIDGE_THICKNESS),
            lineType=cv2.LINE_8
        )
        used[i] = True
        used[best_j] = True

    return mask.astype(np.uint8)


def postprocess(vessel01: np.ndarray, cfg: Config) -> np.ndarray:
    """
    后处理：保细血管（不做close，避免增粗）
    1) 去掉极小噪点连通域
    2) 填小孔
    3) very light opening 去毛刺
    """
    v = vessel01.astype(bool)
    v = remove_small_objects(v, min_size=cfg.MIN_OBJ_SIZE)
    v = remove_small_holes(v, area_threshold=cfg.HOLE_AREA_TH)
    if cfg.OPEN_DISK > 0:
        v = opening(v, disk(cfg.OPEN_DISK))
    return v.astype(np.uint8)


# ==================== Dataset ====================
class FundusVesselDataset(Dataset):
    def __init__(
        self,
        items: List[Tuple[Path, Optional[Path]]],
        img_size: int = 512,
        is_train: bool = True
    ):
        self.items = items
        self.img_size = img_size
        self.is_train = is_train
        self.mean = 0.5
        self.std = 0.5
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def __len__(self):
        return len(self.items)

    def _augment(self, img: Image.Image, mask: Optional[Image.Image]):
        if random.random() < 0.5:
            img = TF.hflip(img)
            if mask is not None:
                mask = TF.hflip(mask)

        if random.random() < 0.5:
            img = TF.vflip(img)
            if mask is not None:
                mask = TF.vflip(mask)

        if random.random() < 0.5:
            k = random.randint(0, 3)
            if k > 0:
                img = img.rotate(90 * k, expand=True)
                if mask is not None:
                    mask = mask.rotate(90 * k, expand=True)

        if random.random() < 0.5:
            angle = random.uniform(-25, 25)
            img = TF.rotate(img, angle, interpolation=TF.InterpolationMode.BILINEAR, fill=0)
            if mask is not None:
                mask = TF.rotate(mask, angle, interpolation=TF.InterpolationMode.NEAREST, fill=0)

        if random.random() < 0.3:
            scale = random.uniform(0.9, 1.1)
            img = TF.affine(
                img, angle=0, translate=(0, 0), scale=scale, shear=0,
                interpolation=TF.InterpolationMode.BILINEAR, fill=0
            )
            if mask is not None:
                mask = TF.affine(
                    mask, angle=0, translate=(0, 0), scale=scale, shear=0,
                    interpolation=TF.InterpolationMode.NEAREST, fill=0
                )

        if random.random() < 0.5:
            b = random.uniform(0.8, 1.2)
            c = random.uniform(0.8, 1.2)
            img = TF.adjust_brightness(img, b)
            img = TF.adjust_contrast(img, c)

        return img, mask

    def __getitem__(self, idx: int):
        img_path, mask_path = self.items[idx]
        img = Image.open(img_path).convert("L")
        mask = Image.open(mask_path).convert("L") if mask_path is not None else None

        orig_w, orig_h = img.size

        if self.is_train and random.random() < 0.7:
            img_np = np.array(img)
            img_np = self.clahe.apply(img_np)
            img = Image.fromarray(img_np)

        if self.is_train:
            img, mask = self._augment(img, mask)

        img = TF.resize(img, (self.img_size, self.img_size),
                        interpolation=TF.InterpolationMode.BILINEAR)

        if mask is not None:
            mask = TF.resize(mask, (self.img_size, self.img_size),
                             interpolation=TF.InterpolationMode.NEAREST)

        img_t = TF.to_tensor(img)
        img_t = TF.normalize(img_t, [self.mean], [self.std])

        if mask is None:
            return {
                "image": img_t,
                "img_path": str(img_path),
                "orig_h": orig_h,
                "orig_w": orig_w
            }

        mask_np = np.array(mask, dtype=np.uint8)
        # label 里血管是白的 -> 1
        vessel = (mask_np > 128).astype(np.float32)
        mask_t = torch.from_numpy(vessel).unsqueeze(0)

        return {
            "image": img_t,
            "mask": mask_t,
            "img_path": str(img_path),
            "mask_path": str(mask_path),
            "orig_h": orig_h,
            "orig_w": orig_w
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
    return ((2.0 * inter + eps) / (union + eps)).mean()


class FocalTverskyLoss(nn.Module):
    """
    alpha偏FN，beta偏FP：为了细血管不断，通常 alpha略大；
    但你反馈粗血管偏粗，所以把 beta 提一点压FP。
    """
    def __init__(self, alpha=0.6, beta=0.4, gamma=0.75):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def forward(self, logits, target):
        prob = torch.sigmoid(logits).contiguous()
        target = target.contiguous()

        tp = (prob * target).sum(dim=(2, 3))
        fp = (prob * (1 - target)).sum(dim=(2, 3))
        fn = ((1 - prob) * target).sum(dim=(2, 3))

        tversky = tp / (tp + self.alpha * fn + self.beta * fp + 1e-6)
        loss = torch.pow(1 - tversky, self.gamma)
        return loss.mean()


# ===== soft-clDice (differentiable skeleton) =====
def soft_erode(img: torch.Tensor) -> torch.Tensor:
    p1 = -F.max_pool2d(-img, kernel_size=(3, 1), stride=1, padding=(1, 0))
    p2 = -F.max_pool2d(-img, kernel_size=(1, 3), stride=1, padding=(0, 1))
    return torch.min(p1, p2)


def soft_dilate(img: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(img, kernel_size=3, stride=1, padding=1)


def soft_open(img: torch.Tensor) -> torch.Tensor:
    return soft_dilate(soft_erode(img))


def soft_skel(img: torch.Tensor, iter_: int) -> torch.Tensor:
    img1 = soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(iter_):
        img = soft_erode(img)
        img1 = soft_open(img)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


class SoftCLDiceLoss(nn.Module):
    def __init__(self, iter_=10, eps=1e-6):
        super().__init__()
        self.iter_ = iter_
        self.eps = eps

    def forward(self, prob: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # prob/target: [B,1,H,W] in [0,1]
        skel_p = soft_skel(prob, self.iter_)
        skel_t = soft_skel(target, self.iter_)

        tprec = (skel_p * target).sum(dim=(2, 3)) / (skel_p.sum(dim=(2, 3)) + self.eps)
        tsens = (skel_t * prob).sum(dim=(2, 3)) / (skel_t.sum(dim=(2, 3)) + self.eps)

        cldice = (2 * tprec * tsens) / (tprec + tsens + self.eps)
        loss = 1 - cldice
        return loss.mean()


class CombinedLoss(nn.Module):
    """
    改动点：
    - BCE 加 pos_weight（正类权重），帮助模型多关注细血管
    - clDice 按 cfg.USE_CLDICE 决定是否启用
    """
    def __init__(self, cfg: Config, device: torch.device, pos_weight: float = 3.0):
        super().__init__()
        self.cfg = cfg
        pw = torch.tensor([pos_weight], device=device)
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pw)
        self.ft = FocalTverskyLoss(alpha=0.6, beta=0.4, gamma=0.75)
        self.cldice = SoftCLDiceLoss(iter_=cfg.CLDICE_ITER) if cfg.USE_CLDICE else None

    def forward(self, logits, target):
        bce_loss = self.bce(logits, target)
        ft_loss = self.ft(logits, target)
        loss = 0.5 * bce_loss + 0.5 * ft_loss

        if self.cfg.USE_CLDICE and self.cldice is not None:
            prob = torch.sigmoid(logits)
            cl = self.cldice(prob, target)
            loss = loss + self.cfg.CLDICE_LAMBDA * cl

        return loss


# ==================== Train / Eval ====================
@torch.no_grad()
def evaluate(model, loader, device, cfg: Config):
    model.eval()
    losses, dices = [], []
    # 使用同样的 CombinedLoss（包含 pos_weight），但 eval 时不启用 clDice（cfg 里已关闭）
    loss_fn = CombinedLoss(cfg, device=device, pos_weight=3.0)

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

    train_ds = FundusVesselDataset(train_items, img_size=cfg.IMG_SIZE, is_train=True)
    val_ds = FundusVesselDataset(val_items, img_size=cfg.IMG_SIZE, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0, pin_memory=True)

    model = ResNet34UNet(pretrained=True).to(device)
    # 训练也用带 pos_weight 的 loss
    loss_fn = CombinedLoss(cfg, device=device, pos_weight=3.0)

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
            # 轻微裁剪梯度，防止小数据不稳定
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

            scaler.step(opt)
            scaler.update()

            epoch_losses.append(loss.item())

        sch.step()
        val_loss, val_dice = evaluate(model, val_loader, device, cfg)

        print(
            f"[Fold {fold_id}] Epoch {epoch:03d}/{cfg.EPOCHS} | "
            f"TrainLoss {np.mean(epoch_losses):.4f} | ValLoss {val_loss:.4f} | ValDice {val_dice:.4f}"
        )

        if val_dice > best_dice:
            best_dice = val_dice
            torch.save({"model": model.state_dict()}, best_path)
            print(f"  -> 保存最佳模型 (Dice: {best_dice:.4f})")

    return best_path


# ==================== Predict ====================
@torch.no_grad()
def predict_one_model(model, img, device, tta=True, multiscale=False, sizes=(480, 512, 544)):
    model.eval()
    img = img.to(device)

    def forward(x):
        return torch.sigmoid(model(x))

    probs = []

    if multiscale:
        for s in sizes:
            x = F.interpolate(img, size=(s, s), mode="bilinear", align_corners=False)
            p = forward(x)
            p = F.interpolate(p, size=img.shape[-2:], mode="bilinear", align_corners=False)
            probs.append(p)
    else:
        probs.append(forward(img))

    if tta:
        x = torch.flip(img, dims=[3])
        probs.append(torch.flip(forward(x), dims=[3]))
        x = torch.flip(img, dims=[2])
        probs.append(torch.flip(forward(x), dims=[2]))
        x = torch.flip(img, dims=[2, 3])
        probs.append(torch.flip(forward(x), dims=[2, 3]))

    return torch.stack(probs, dim=0).mean(dim=0)


# ==================== Main ====================
def main():
    cfg = Config()
    seed_everything(cfg.SEED)

    base = Path(cfg.BASE_DIR)
    train_dir = base / "train"
    test_dir = base / "test"

    if not train_dir.exists() or not test_dir.exists():
        raise FileNotFoundError("未找到 train/test 目录")

    out_dir = Path(cfg.OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_mask_dir = out_dir / "image"
    pred_mask_dir.mkdir(parents=True, exist_ok=True)

    train_img_dir = train_dir / "image"
    train_mask_dir = train_dir / "label"
    test_img_dir = test_dir / "image"

    pairs = build_pairs(train_img_dir, train_mask_dir)
    test_imgs = list_files_recursive(test_img_dir)

    print(f"[Info] 训练样本对: {len(pairs)}")
    print(f"[Info] 测试图像: {len(test_imgs)}")
    print(f"[Info] 输出目录: {cfg.OUT_DIR}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Info] device: {device}")
    if device.type == "cuda":
        print(f"[Info] GPU: {torch.cuda.get_device_name(0)}")

    # K折训练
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

    # 加载模型
    print(f"\n{'='*60}\n加载训练好的模型\n{'='*60}")
    models_list = []
    for ckpt in best_ckpts:
        m = ResNet34UNet(pretrained=False).to(device)
        sd = torch.load(ckpt, map_location=device)["model"]
        m.load_state_dict(sd, strict=True)
        m.eval()
        models_list.append(m)
        print(f"[Info] loaded: {ckpt.name}")

    # sample_submission顺序
    sample_csv = base / "sample_submission.csv"
    ids_order = None
    if sample_csv.exists():
        try:
            import pandas as pd
            df = pd.read_csv(sample_csv)
            if "Id" in df.columns:
                ids_order = df["Id"].astype(str).tolist()
                print(f"[Info] 使用 sample_submission.csv 的 Id 顺序，n={len(ids_order)}")
        except Exception as e:
            print(f"[Warn] 读取 sample_submission.csv 失败：{e}")

    # 建映射
    test_map = {}
    for p in test_imgs:
        test_map[p.name] = p
        test_map[p.stem] = p

    if ids_order is None:
        ids_order = [p.stem for p in test_imgs]

    test_items = [(test_map[_id], None) for _id in ids_order if _id in test_map]
    if len(test_items) != len(ids_order):
        missing = [x for x in ids_order if x not in test_map]
        print(f"[Warn] 有 {len(missing)} 个 Id 在 test 中没匹配到，示例：{missing[:5]}")
        test_items = [(p, None) for p in test_imgs]
        ids_order = [p.stem for p in test_imgs]

    test_ds = FundusVesselDataset(test_items, img_size=cfg.IMG_SIZE, is_train=False)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)

    results_id, results_rle = [], []

    print(f"\n{'='*60}\n开始预测\n{'='*60}")
    for i, batch in enumerate(test_loader):
        img = batch["image"]  # [1,1,S,S]
        img_path = Path(batch["img_path"][0])

        orig_h = int(batch["orig_h"][0]) if torch.is_tensor(batch["orig_h"]) else int(batch["orig_h"])
        orig_w = int(batch["orig_w"][0]) if torch.is_tensor(batch["orig_w"]) else int(batch["orig_w"])

        probs = []
        for m in models_list:
            p = predict_one_model(
                m, img, device,
                tta=cfg.USE_TTA,
                multiscale=cfg.USE_MULTISCALE,
                sizes=cfg.MULTISCALE_SIZES
            )
            probs.append(p)

        prob = torch.stack(probs, dim=0).mean(dim=0)  # [1,1,S,S]
        prob_up = F.interpolate(prob, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
        prob_np = prob_up[0, 0].detach().cpu().numpy()

        # 二值化
        if cfg.USE_HYSTERESIS:
            vessel01 = hysteresis_binarize(prob_np, th_low=cfg.TH_LOW, th_high=cfg.TH_HIGH)
        else:
            vessel01 = (prob_np > 0.5).astype(np.uint8)

        # 端点桥接
        if cfg.USE_BRIDGE:
            vessel01 = bridge_gaps(vessel01, prob_np, cfg)

        # 后处理
        if cfg.USE_POSTPROCESS:
            vessel01 = postprocess(vessel01, cfg)

        # 输出 PNG
        if cfg.OUTPUT_VESSEL_WHITE:
            # 血管白(255) 背景黑(0)
            pred_img = (vessel01 * 255).astype(np.uint8)
            vessel_mask01 = (pred_img == 255).astype(np.uint8)  # RLE编码白色
        else:
            # 血管=0 背景=255
            pred_img = ((1 - vessel01) * 255).astype(np.uint8)
            vessel_mask01 = (pred_img == 0).astype(np.uint8)    # RLE编码0像素

        save_path = pred_mask_dir / (img_path.stem + ".png")
        Image.fromarray(pred_img).save(save_path)

        # RLE
        rle = rle_encode_fortran(vessel_mask01)
        cur_id = ids_order[i] if i < len(ids_order) else img_path.stem

        results_id.append(cur_id)
        results_rle.append(rle)

        if (i + 1) % 5 == 0 or (i + 1) == len(test_loader):
            print(f"[Predict] {i+1}/{len(test_loader)} saved={save_path.name}")

    # submission
    print(f"\n{'='*60}\n生成 submission.csv\n{'='*60}")
    try:
        import pandas as pd
        sub = pd.DataFrame({"Id": results_id, "Predicted": results_rle})
        sub_path = out_dir / "submission.csv"
        sub.to_csv(sub_path, index=False, encoding="utf-8")
        print(f"[Done] submission.csv: {sub_path}")
        print(f"[Done] 预测PNG目录: {pred_mask_dir}")
    except Exception as e:
        print(f"[Error] 写CSV失败: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()