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
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.model_selection import KFold

import torchvision.models as models

warnings.filterwarnings("ignore")


# =========================================================
# Config (MAI-style StageB)
# =========================================================
class Config:
    # ---- paths ----
    DATA_ROOT = r"e:\MLtask_4\detection"  # <<< 改这里
    TRAIN_DIR = os.path.join(DATA_ROOT, "train")
    TEST_DIR = os.path.join(DATA_ROOT, "test")
    GT_CSV = os.path.join(DATA_ROOT, "fovea_localization_train_GT.csv")

    OUT_DIR = r"e:\MLtask_4\output_stageB_mai_style"  # <<< 改这里
    CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
    SUBMISSION_PATH = os.path.join(OUT_DIR, "submission.csv")

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SEED = 42

    # ---- StageA ckpt list (你已有的StageA，用来给ROI) ----
    # 下面是示例路径：你改成你本地真实的 StageA ckpt
    STAGEA_CKPTS = [
        r"E:\MLtask_4\output_best_roi_two_stage-early\checkpoints\stageA_best_fold1.pth",
        r"E:\MLtask_4\output_best_roi_two_stage-early\checkpoints\stageA_best_fold2.pth",
        r"E:\MLtask_4\output_best_roi_two_stage-early\checkpoints\stageA_best_fold3.pth",
    ]  # <<< 改这里（至少1个存在）

    # ---- StageA input size ----
    STAGEA_IMG = 512

    # ---- ROI for StageB ----
    ROI_IMG = 512
    ROI_MARGIN = 0.20  # 冲分常用 0.15~0.25

    # ---- Heatmap ----
    HM_SIZE = 256      # 256 很平衡；想冲更极限可 320（更慢）
    SIGMA = 6.0        # 🔧 眼底黄斑区纹理弱，用更大的高斯核（5-8）

    # ---- Training ----
    FOLDS = 3          # 先3折快；稳定后再5折
    TOPK = 3

    EPOCHS = 120
    BATCH_SIZE = 4     # 4050 建议 4；OOM就2
    LR = 5e-5          # 🔧 降低学习率，避免梯度爆炸
    WD = 1e-4
    PATIENCE = 15
    AMP = True
    NUM_WORKERS = 4

    # ---- Augmentation (眼底：不建议竖翻) ----
    AUG_HFLIP_P = 0.5
    AUG_ROT_P = 0.15
    AUG_ROT_DEG = 8
    AUG_BC_P = 0.3     # 🔧 提高对比度增强概率，突出黄斑纹理
    AUG_CLAHE = True   # 🔧 添加CLAHE增强暗区细节

    # ---- Loss weights ----
    # 🔧 针对眼底暗区特征弱的问题：强制热图产生峰值
    W_HM_MSE = 5.0     # 大幅提高热图MSE权重
    W_PEAK = 0.1       # 🔧 大幅降低峰值loss权重，避免梯度爆炸
    W_XY = 0.3         # 降低坐标loss，让模型专注学热图

    # ---- Decode / refine ----
    USE_TTA = True
    # "局部二次精修"：在热图最大点附近做局部soft-argmax（subpixel）
    USE_LOCAL_REFINE = False  # 🔧 关闭local_refine，先用纯DSNT稳定训练
    LOCAL_PATCH = 11
    LOCAL_BLEND = 0.15  # 0.0~0.3

    # ---- Dark refine (可选) ----
    USE_DARK_REFINE = True
    DARK_RADIUS = 20

    def __init__(self):
        os.makedirs(self.OUT_DIR, exist_ok=True)
        os.makedirs(self.CKPT_DIR, exist_ok=True)


# =========================================================
# Utils
# =========================================================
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


def load_gt_dict(gt_csv_path: str):
    df = pd.read_csv(gt_csv_path)
    gt = {}
    for _, row in df.iterrows():
        img_id = f"{int(row['data']):04d}"
        gt[img_id] = (float(row["Fovea_X"]), float(row["Fovea_Y"]))
    return gt


def normalize_rgb(img_rgb: np.ndarray):
    img = img_rgb.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    img = (img - mean) / std
    img = np.transpose(img, (2, 0, 1))
    return img


def mse_xy(pred_xy, gt_xy):
    """
    竞赛MSE定义：(dx^2 + dy^2) / 2
    pred_xy, gt_xy: (x, y) 原图像素坐标
    """
    dx = pred_xy[0] - gt_xy[0]
    dy = pred_xy[1] - gt_xy[1]
    return (dx * dx + dy * dy) / 2.0


def pad_to_square(rgb):
    h, w = rgb.shape[:2]
    s = max(h, w)
    top = (s - h) // 2
    bottom = s - h - top
    left = (s - w) // 2
    right = s - w - left
    sq = cv2.copyMakeBorder(rgb, top, bottom, left, right, borderType=cv2.BORDER_REFLECT_101)
    return sq, (left, top, s, w, h)


def clip_xyxy(xmin, ymin, xmax, ymax, w, h):
    xmin = float(np.clip(xmin, 0, w - 1))
    ymin = float(np.clip(ymin, 0, h - 1))
    xmax = float(np.clip(xmax, 0, w - 1))
    ymax = float(np.clip(ymax, 0, h - 1))
    if xmax <= xmin + 1:
        xmax = min(w - 1, xmin + 2)
    if ymax <= ymin + 1:
        ymax = min(h - 1, ymin + 2)
    return xmin, ymin, xmax, ymax


def bbox_to_cxcywh(b):
    xmin, ymin, xmax, ymax = b
    cx = (xmin + xmax) / 2.0
    cy = (ymin + ymax) / 2.0
    bw = (xmax - xmin)
    bh = (ymax - ymin)
    return cx, cy, bw, bh


def cxcywh_to_xyxy(cx, cy, bw, bh):
    xmin = cx - bw / 2.0
    ymin = cy - bh / 2.0
    xmax = cx + bw / 2.0
    ymax = cy + bh / 2.0
    return xmin, ymin, xmax, ymax


def gaussian_heatmap(h, w, cx, cy, sigma):
    xs = np.arange(w, dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
    return g.astype(np.float32)


def mse_xy(pred_xy, gt_xy):
    dx = pred_xy[0] - gt_xy[0]
    dy = pred_xy[1] - gt_xy[1]
    return (dx * dx + dy * dy) / 2.0


class PeakLoss(nn.Module):
    """强制热图产生明显峰值，避免输出平坦分布"""
    def forward(self, heatmap_sigmoid):
        # heatmap_sigmoid: [B,1,H,W] 已经sigmoid的热图
        B = heatmap_sigmoid.size(0)
        hm_flat = heatmap_sigmoid.view(B, -1)
        max_vals = hm_flat.max(dim=1)[0]  # [B] 每个样本的最大值
        # 惩罚最大值太小（希望max接近1）
        loss = (1.0 - max_vals).pow(2).mean()
        return loss


def refine_with_darkest_point(rgb, x_pred, y_pred, radius=20):
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    x0 = int(np.clip(x_pred, 0, w - 1))
    y0 = int(np.clip(y_pred, 0, h - 1))
    x1 = max(0, x0 - radius)
    x2 = min(w, x0 + radius + 1)
    y1 = max(0, y0 - radius)
    y2 = min(h, y0 + radius + 1)
    win = gray[y1:y2, x1:x2]
    if win.size == 0:
        return float(x_pred), float(y_pred)
    iy, ix = np.unravel_index(np.argmin(win), win.shape)
    return float(x1 + ix), float(y1 + iy)


# =========================================================
# StageA bbox model (load only)
# =========================================================
class ResNet18BBoxReg(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        m = models.resnet18(pretrained=pretrained)
        self.backbone = nn.Sequential(*list(m.children())[:-1])
        self.head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 4),
        )

    def forward(self, x):
        feat = self.backbone(x).flatten(1)
        out = torch.sigmoid(self.head(feat))  # cx,cy,bw,bh in [0,1]
        return out


@torch.no_grad()
def stageA_predict_bbox(cfg, stageA_models, rgb):
    H, W = rgb.shape[:2]
    sq, (pad_left, pad_top, sq_size, _, _) = pad_to_square(rgb)
    sq_rs = cv2.resize(sq, (cfg.STAGEA_IMG, cfg.STAGEA_IMG), interpolation=cv2.INTER_LINEAR)
    x = torch.from_numpy(normalize_rgb(sq_rs)).float().unsqueeze(0).to(cfg.DEVICE)

    preds = []
    for m in stageA_models:
        p = m(x)[0].detach().cpu().numpy()
        preds.append(p)
    p = np.mean(preds, axis=0).astype(np.float32)

    cx_n, cy_n, bw_n, bh_n = [float(np.clip(v, 0.02, 0.98)) for v in p]
    cx_det = cx_n * (cfg.STAGEA_IMG - 1)
    cy_det = cy_n * (cfg.STAGEA_IMG - 1)
    bw_det = bw_n * (cfg.STAGEA_IMG - 1)
    bh_det = bh_n * (cfg.STAGEA_IMG - 1)

    scale_back = sq_size / cfg.STAGEA_IMG
    cx_sq = cx_det * scale_back
    cy_sq = cy_det * scale_back
    bw_sq = bw_det * scale_back
    bh_sq = bh_det * scale_back

    xmin_sq, ymin_sq, xmax_sq, ymax_sq = cxcywh_to_xyxy(cx_sq, cy_sq, bw_sq, bh_sq)
    xmin = xmin_sq - pad_left
    xmax = xmax_sq - pad_left
    ymin = ymin_sq - pad_top
    ymax = ymax_sq - pad_top

    xmin, ymin, xmax, ymax = clip_xyxy(xmin, ymin, xmax, ymax, W, H)
    return [xmin, ymin, xmax, ymax]


# =========================================================
# Dataset: ROI + heatmap supervision
# =========================================================
class ROIHeatmapDataset(Dataset):
    def __init__(self, cfg, ids, gt_dict, stageA_models, folder, is_train=True):
        self.cfg = cfg
        self.ids = ids
        self.gt = gt_dict
        self.stageA_models = stageA_models
        self.folder = folder
        self.is_train = is_train

    def __len__(self):
        return len(self.ids)

    def _augment(self, img, x, y):
        cfg = self.cfg
        H, W = img.shape[:2]

        if random.random() < cfg.AUG_HFLIP_P:
            img = cv2.flip(img, 1)
            x = (W - 1) - x

        if random.random() < cfg.AUG_ROT_P:
            angle = random.uniform(-cfg.AUG_ROT_DEG, cfg.AUG_ROT_DEG)
            c = (W / 2, H / 2)
            M = cv2.getRotationMatrix2D(c, angle, 1.0)
            img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            px = M[0, 0] * x + M[0, 1] * y + M[0, 2]
            py = M[1, 0] * x + M[1, 1] * y + M[1, 2]
            x, y = float(px), float(py)

        if random.random() < cfg.AUG_BC_P:
            alpha = random.uniform(0.9, 1.1)
            beta = random.uniform(-10, 10)
            img = np.clip(alpha * img + beta, 0, 255).astype(np.uint8)
        
        # 🔧 CLAHE增强暗区细节（眼底专用）
        if hasattr(cfg, 'AUG_CLAHE') and cfg.AUG_CLAHE and random.random() < 0.5:
            lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            lab[:,:,0] = clahe.apply(lab[:,:,0])
            img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

        x = float(np.clip(x, 0, W - 1))
        y = float(np.clip(y, 0, H - 1))
        return img, x, y

    def __getitem__(self, idx):
        cfg = self.cfg
        img_id = self.ids[idx]
        path = find_image_path(self.folder, img_id)
        bgr = cv2.imread(path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        H0, W0 = rgb.shape[:2]

        # ROI from StageA
        xmin, ymin, xmax, ymax = stageA_predict_bbox(cfg, self.stageA_models, rgb)
        cx, cy, bw, bh = bbox_to_cxcywh([xmin, ymin, xmax, ymax])
        bw2 = bw * (1.0 + cfg.ROI_MARGIN)
        bh2 = bh * (1.0 + cfg.ROI_MARGIN)
        xmin2, ymin2, xmax2, ymax2 = cxcywh_to_xyxy(cx, cy, bw2, bh2)
        xmin2, ymin2, xmax2, ymax2 = clip_xyxy(xmin2, ymin2, xmax2, ymax2, W0, H0)

        roi = rgb[int(ymin2):int(ymax2), int(xmin2):int(xmax2)]
        if roi.size == 0:
            roi = rgb.copy()
            xmin2, ymin2, xmax2, ymax2 = 0, 0, W0 - 1, H0 - 1

        roi_rs = cv2.resize(roi, (cfg.ROI_IMG, cfg.ROI_IMG), interpolation=cv2.INTER_LINEAR)

        # map GT to ROI coords
        x_gt, y_gt = self.gt[img_id]
        rw = (xmax2 - xmin2)
        rh = (ymax2 - ymin2)
        x_in = (x_gt - xmin2) / max(rw, 1e-6) * (cfg.ROI_IMG - 1)
        y_in = (y_gt - ymin2) / max(rh, 1e-6) * (cfg.ROI_IMG - 1)
        x_in = float(np.clip(x_in, 0, cfg.ROI_IMG - 1))
        y_in = float(np.clip(y_in, 0, cfg.ROI_IMG - 1))

        if self.is_train:
            roi_rs, x_in, y_in = self._augment(roi_rs, x_in, y_in)

        # heatmap GT
        sx = cfg.HM_SIZE / cfg.ROI_IMG
        cx_hm = x_in * sx
        cy_hm = y_in * sx
        hm = gaussian_heatmap(cfg.HM_SIZE, cfg.HM_SIZE, cx_hm, cy_hm, cfg.SIGMA)
        hm_t = torch.from_numpy(hm).unsqueeze(0).float()

        # ===== 调试输出（前5个样本） =====
        if idx < 5:
            print(f"[DEBUG Sample {idx}] img_id={img_id}")
            print(f"  原图尺寸: W={W0}, H={H0}")
            print(f"  GT坐标(原图): x={x_gt:.1f}, y={y_gt:.1f}")
            print(f"  StageA预测bbox: ({xmin:.1f},{ymin:.1f}) -> ({xmax:.1f},{ymax:.1f})")
            print(f"  扩展后ROI: ({xmin2:.1f},{ymin2:.1f}) -> ({xmax2:.1f},{ymax2:.1f}) | 宽={rw:.1f}, 高={rh:.1f}")
            print(f"  GT映射到ROI: x_in={x_in:.1f}, y_in={y_in:.1f} (ROI_IMG={cfg.ROI_IMG})")
            print(f"  热图中心: cx_hm={cx_hm:.2f}, cy_hm={cy_hm:.2f} (HM_SIZE={cfg.HM_SIZE})")
            print(f"  GT是否在ROI内: {xmin2 <= x_gt <= xmax2 and ymin2 <= y_gt <= ymax2}")
            print()

        xy_t = torch.tensor([x_in / (cfg.ROI_IMG - 1), y_in / (cfg.ROI_IMG - 1)], dtype=torch.float32)
        img_t = torch.from_numpy(normalize_rgb(roi_rs)).float()

        meta = torch.tensor([xmin2, ymin2, xmax2, ymax2, W0, H0], dtype=torch.float32)
        return {"image": img_t, "hm": hm_t, "xy": xy_t, "meta": meta, "img_id": img_id}


# =========================================================
# Model: EfficientNet encoder + UNet-lite decoder -> heatmap logits
# (MAI-ish: EfficientUNet style)
# =========================================================
class ConvBNReLU(nn.Module):
    def __init__(self, in_c, out_c, k=3, s=1, p=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, k, s, p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.block(x)


class UpBlock(nn.Module):
    def __init__(self, in_c, skip_c, out_c):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_c, out_c, 2, 2)
        self.c1 = ConvBNReLU(out_c + skip_c, out_c)
        self.c2 = ConvBNReLU(out_c, out_c)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.c1(x)
        x = self.c2(x)
        return x


class EffB3_UNetHeatmap(nn.Module):
    """
    EfficientNet-B3 encoder (torchvision) + UNet-like decoder
    输出 heatmap logits [B,1,HM,HM]
    """
    def __init__(self, hm_size=256, pretrained=True):
        super().__init__()
        self.hm_size = hm_size

        # torchvision EfficientNet_B3
        enc = models.efficientnet_b3(pretrained=pretrained)
        self.encoder = enc.features  # Sequential

        # 选取几个尺度作为 skip（根据torchvision结构经验：下采样发生在部分block）
        # 我们用“通道数”固定的几个节点来抓特征
        self.idx_s1 = 2   # ~ /4
        self.idx_s2 = 3   # ~ /8
        self.idx_s3 = 5   # ~ /16
        self.idx_s4 = 7   # ~ /32 (最后)

        # 这些通道数是 torchvision efficientnet_b3 的常见配置
        # 若你环境版本不同导致通道不一致：报错时我再按实际features打印帮你改
        c1, c2, c3, c4 = 32, 48, 136, 384

        self.up3 = UpBlock(c4, c3, 256)
        self.up2 = UpBlock(256, c2, 128)
        self.up1 = UpBlock(128, c1, 64)

        self.up0 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 2, 2),
            ConvBNReLU(32, 32),
            nn.ConvTranspose2d(32, 16, 2, 2),
            ConvBNReLU(16, 16),
        )
        self.head = nn.Conv2d(16, 1, kernel_size=1)
        
        # 🔧 初始化最后一层bias为较小正数，避免初始热图太平
        nn.init.constant_(self.head.bias, 0.5)  # sigmoid(0.5)=0.62

    def forward(self, x):
        feats = []
        out = x
        for i, layer in enumerate(self.encoder):
            out = layer(out)
            if i in [self.idx_s1, self.idx_s2, self.idx_s3, self.idx_s4]:
                feats.append(out)

        s1, s2, s3, s4 = feats  # shallow -> deep

        d3 = self.up3(s4, s3)
        d2 = self.up2(d3, s2)
        d1 = self.up1(d2, s1)
        d0 = self.up0(d1)
        hm_full = self.head(d0)  # [B,1,ROI,ROI] logits approx

        hm = nn.functional.interpolate(hm_full, size=(self.hm_size, self.hm_size), mode="bilinear", align_corners=False)
        return hm


# =========================================================
# DSNT decode
# =========================================================
def dsnt_softargmax(hm_logits, eps=1e-6):
    """
    hm_logits: [B,1,H,W]
    return [B,2] in [0,1] (x,y)
    """
    B, _, H, W = hm_logits.shape
    hm = torch.sigmoid(hm_logits)
    hm = hm.view(B, -1)
    hm = hm / (hm.sum(dim=1, keepdim=True) + eps)

    xs = torch.linspace(0, 1, W, device=hm_logits.device)
    ys = torch.linspace(0, 1, H, device=hm_logits.device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    xx = xx.reshape(-1)
    yy = yy.reshape(-1)

    x = (hm * xx).sum(dim=1)
    y = (hm * yy).sum(dim=1)
    return torch.stack([x, y], dim=1)


@torch.no_grad()
def local_refine(hm_logits, patch=11, blend=0.15):
    """
    argmax -> local patch dsnt refine (subpixel)
    return [B,2] in [0,1]
    """
    B, _, H, W = hm_logits.shape
    hm = torch.sigmoid(hm_logits)
    idx = torch.argmax(hm.view(B, -1), dim=1)
    iy = (idx // W).long()
    ix = (idx % W).long()
    r = patch // 2

    coords = []
    for b in range(B):
        x0 = int(ix[b].item()); y0 = int(iy[b].item())
        x1 = max(0, x0 - r); x2 = min(W, x0 + r + 1)
        y1 = max(0, y0 - r); y2 = min(H, y0 + r + 1)

        pl = hm_logits[b:b+1, :, y1:y2, x1:x2]  # [1,1,ph,pw]
        c = dsnt_softargmax(pl)[0].cpu().numpy()  # [0,1] in patch
        ph = (y2 - y1); pw = (x2 - x1)
        gx = x1 + c[0] * (pw - 1)
        gy = y1 + c[1] * (ph - 1)

        if blend > 0:
            gx = (1 - blend) * gx + blend * x0
            gy = (1 - blend) * gy + blend * y0

        coords.append([gx / (W - 1), gy / (H - 1)])

    return torch.tensor(coords, dtype=torch.float32, device=hm_logits.device)


# =========================================================
# Train / Eval
# =========================================================
@torch.no_grad()
def eval_ids(cfg, model, ids, gt, stageA_models):
    model.eval()
    ds = ROIHeatmapDataset(cfg, ids, gt, stageA_models, cfg.TRAIN_DIR, is_train=False)
    total = 0.0
    for i in range(len(ds)):
        it = ds[i]
        x = it["image"].unsqueeze(0).to(cfg.DEVICE)
        meta = it["meta"].cpu().numpy()
        img_id = it["img_id"]

        hm_logits = model(x)
        if cfg.USE_LOCAL_REFINE:
            xy = local_refine(hm_logits, patch=cfg.LOCAL_PATCH, blend=cfg.LOCAL_BLEND)[0].cpu().numpy()
        else:
            xy = dsnt_softargmax(hm_logits)[0].cpu().numpy()
        
        # 🔧 Debug: 打印热图统计（前3个样本）
        if i < 3:
            hm_pred_sigmoid = torch.sigmoid(hm_logits[0, 0])
            max_val = hm_pred_sigmoid.max().item()
            min_val = hm_pred_sigmoid.min().item()
            max_pos = hm_pred_sigmoid.argmax()
            max_y, max_x = max_pos // hm_pred_sigmoid.size(1), max_pos % hm_pred_sigmoid.size(1)
            print(f"[VAL HM] Sample{i}: min={min_val:.4f} max={max_val:.4f} max_pos=({max_x},{max_y})")

        x_roi = xy[0] * (cfg.ROI_IMG - 1)
        y_roi = xy[1] * (cfg.ROI_IMG - 1)

        xmin2, ymin2, xmax2, ymax2, W0, H0 = meta
        rw = (xmax2 - xmin2); rh = (ymax2 - ymin2)
        x_orig = xmin2 + (x_roi / (cfg.ROI_IMG - 1)) * rw
        y_orig = ymin2 + (y_roi / (cfg.ROI_IMG - 1)) * rh

        if cfg.USE_DARK_REFINE:
            img_path = find_image_path(cfg.TRAIN_DIR, img_id)
            bgr = cv2.imread(img_path)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            x_orig, y_orig = refine_with_darkest_point(rgb, x_orig, y_orig, radius=cfg.DARK_RADIUS)

        x_gt, y_gt = gt[img_id]
        # 计算竞赛MSE: (dx^2 + dy^2) / 2
        mse = mse_xy((x_orig, y_orig), (x_gt, y_gt))
        total += mse

        # Debug: 打印前3个样本的完整坐标变换链
        if i < 3:
            print(f"[VAL-DEBUG #{i}] img_id={img_id}")
            print(f"  模型预测xy(归一化): x={xy[0]:.4f}, y={xy[1]:.4f}")
            print(f"  ROI坐标(像素): x_roi={x_roi:.2f}, y_roi={y_roi:.2f}")
            print(f"  ROI元信息: xmin2={xmin2:.1f}, ymin2={ymin2:.1f}, rw={rw:.1f}, rh={rh:.1f}")
            print(f"  反变换到原图: x_orig={x_orig:.2f}, y_orig={y_orig:.2f}")
            print(f"  GT坐标: x_gt={x_gt:.2f}, y_gt={y_gt:.2f}")
            print(f"  单个样本MSE: {mse:.2f}")
            print(f"  误差: dx={abs(x_orig-x_gt):.2f}, dy={abs(y_orig-y_gt):.2f}\n")

    avg_mse = total / max(len(ds), 1)
    return avg_mse  # 返回平均MSE（越小越好）


def train_one_fold(cfg, fold, tr_ids, va_ids, gt, stageA_models):
    device = cfg.DEVICE
    model = EffB3_UNetHeatmap(hm_size=cfg.HM_SIZE, pretrained=True).to(device)

    tr_ds = ROIHeatmapDataset(cfg, tr_ids, gt, stageA_models, cfg.TRAIN_DIR, is_train=True)
    tr_loader = DataLoader(
        tr_ds, batch_size=cfg.BATCH_SIZE, shuffle=True,
        num_workers=cfg.NUM_WORKERS, pin_memory=True, drop_last=True
    )

    opt = optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WD)
    sch = CosineAnnealingLR(opt, T_max=cfg.EPOCHS, eta_min=1e-6)

    hm_mse = nn.MSELoss()
    peak_loss_fn = PeakLoss()
    xy_l1 = nn.SmoothL1Loss()

    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.AMP and device.startswith("cuda")))

    best = 1e18
    bad = 0
    ckpt_path = os.path.join(cfg.CKPT_DIR, f"stageB_mai_fold{fold}.pth")

    for ep in range(1, cfg.EPOCHS + 1):
        model.train()
        running = 0.0
        pbar = tqdm(tr_loader, desc=f"[Fold {fold}] Ep {ep:03d}/{cfg.EPOCHS}", leave=False)

        for batch in pbar:
            img = batch["image"].to(device, non_blocking=True)
            hm_gt = batch["hm"].to(device, non_blocking=True)   # [B,1,HM,HM] float
            xy_gt = batch["xy"].to(device, non_blocking=True)   # [B,2] in [0,1]

            opt.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=(cfg.AMP and device.startswith("cuda"))):
                hm_logits = model(img)  # [B,1,HM,HM]
                hm_pred = torch.sigmoid(hm_logits)
                
                # 🔧 Debug: 打印热图统计（前2个样本）
                if ep <= 2:  # 只在前2个epoch打印
                    for bi in range(min(2, hm_pred.size(0))):
                        hm_sample = hm_pred[bi, 0]
                        max_val = hm_sample.max().item()
                        min_val = hm_sample.min().item()
                        mean_val = hm_sample.mean().item()
                        max_pos = hm_sample.argmax()
                        max_y, max_x = max_pos // hm_sample.size(1), max_pos % hm_sample.size(1)
                        print(f"[TRAIN HM] Ep{ep} Batch Sample{bi}: min={min_val:.4f} max={max_val:.4f} mean={mean_val:.4f} max_pos=({max_x},{max_y})")
                
                # Heatmap losses: MSE + Peak
                loss_mse = hm_mse(hm_pred, hm_gt)
                loss_peak = peak_loss_fn(hm_pred)

                # coordinate loss (DSNT)
                if cfg.USE_LOCAL_REFINE:
                    xy_pred = local_refine(hm_logits, patch=cfg.LOCAL_PATCH, blend=0.0)
                else:
                    xy_pred = dsnt_softargmax(hm_logits)

                loss_xy = xy_l1(xy_pred, xy_gt)

                loss = cfg.W_HM_MSE * loss_mse + cfg.W_PEAK * loss_peak + cfg.W_XY * loss_xy

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            
            # 🔧 梯度监控（前2个epoch）
            if ep <= 2:
                total_norm = 0.0
                for p in model.parameters():
                    if p.grad is not None:
                        param_norm = p.grad.data.norm(2)
                        total_norm += param_norm.item() ** 2
                total_norm = total_norm ** 0.5
                print(f"[GRAD] Ep{ep} Total grad norm: {total_norm:.4f}")
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            running += float(loss.item())
            pbar.set_postfix(loss=f"{loss.item():.4f}", mse=f"{loss_mse.item():.4f}",
                             peak=f"{loss_peak.item():.4f}", xy=f"{loss_xy.item():.4f}")

        sch.step()

        val_mse = eval_ids(cfg, model, va_ids, gt, stageA_models)
        print(f"[Fold {fold}] Epoch {ep:03d} | TrainLoss {running/len(tr_loader):.4f} | ValMSE {val_mse:.2f}")

        if val_mse < best:
            best = val_mse
            bad = 0
            torch.save({"model": model.state_dict()}, ckpt_path)
            print(f"  ✓ Save best MSE: {best:.2f}")
        else:
            bad += 1
            if bad >= cfg.PATIENCE:
                print(f"  Early stop (patience={cfg.PATIENCE})")
                break

    return ckpt_path, best


# =========================================================
# Inference / submission
# =========================================================
@torch.no_grad()
def predict_one(cfg, stageA_models, stageB_models, img_path):
    bgr = cv2.imread(img_path)
    if bgr is None:
        return (0.0, 0.0)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    H0, W0 = rgb.shape[:2]

    xmin, ymin, xmax, ymax = stageA_predict_bbox(cfg, stageA_models, rgb)
    cx, cy, bw, bh = bbox_to_cxcywh([xmin, ymin, xmax, ymax])
    bw2 = bw * (1.0 + cfg.ROI_MARGIN)
    bh2 = bh * (1.0 + cfg.ROI_MARGIN)
    xmin2, ymin2, xmax2, ymax2 = cxcywh_to_xyxy(cx, cy, bw2, bh2)
    xmin2, ymin2, xmax2, ymax2 = clip_xyxy(xmin2, ymin2, xmax2, ymax2, W0, H0)

    roi = rgb[int(ymin2):int(ymax2), int(xmin2):int(xmax2)]
    if roi.size == 0:
        roi = rgb.copy()
        xmin2, ymin2, xmax2, ymax2 = 0, 0, W0 - 1, H0 - 1

    def forward_roi(roi_rgb, flip=False):
        rr = cv2.resize(roi_rgb, (cfg.ROI_IMG, cfg.ROI_IMG), interpolation=cv2.INTER_LINEAR)
        if flip:
            rr = cv2.flip(rr, 1)
        x = torch.from_numpy(normalize_rgb(rr)).float().unsqueeze(0).to(cfg.DEVICE)

        coords = []
        for m in stageB_models:
            hm_logits = m(x)
            if cfg.USE_LOCAL_REFINE:
                xy = local_refine(hm_logits, patch=cfg.LOCAL_PATCH, blend=cfg.LOCAL_BLEND)[0].cpu().numpy()
            else:
                xy = dsnt_softargmax(hm_logits)[0].cpu().numpy()

            if flip:
                xy[0] = 1.0 - xy[0]
            coords.append(xy)

        return np.mean(coords, axis=0)

    c0 = forward_roi(roi, flip=False)
    if cfg.USE_TTA:
        c1 = forward_roi(roi, flip=True)
        c = 0.5 * (c0 + c1)
    else:
        c = c0

    x_roi = c[0] * (cfg.ROI_IMG - 1)
    y_roi = c[1] * (cfg.ROI_IMG - 1)

    rw = (xmax2 - xmin2); rh = (ymax2 - ymin2)
    x_orig = float(xmin2 + (x_roi / (cfg.ROI_IMG - 1)) * rw)
    y_orig = float(ymin2 + (y_roi / (cfg.ROI_IMG - 1)) * rh)

    if cfg.USE_DARK_REFINE:
        x_orig, y_orig = refine_with_darkest_point(rgb, x_orig, y_orig, radius=cfg.DARK_RADIUS)

    x_orig = float(np.clip(x_orig, 0, W0))
    y_orig = float(np.clip(y_orig, 0, H0))
    return (x_orig, y_orig)


def generate_submission(cfg, stageA_models, stageB_ckpts):
    stageB_models = []
    for p in stageB_ckpts:
        ck = torch.load(p, map_location=cfg.DEVICE)
        m = EffB3_UNetHeatmap(hm_size=cfg.HM_SIZE, pretrained=False).to(cfg.DEVICE)
        m.load_state_dict(ck["model"])
        m.eval()
        stageB_models.append(m)

    test_ids = list_image_ids(cfg.TEST_DIR)
    rows = []
    for img_id in tqdm(test_ids, desc="Infer"):
        img_path = find_image_path(cfg.TEST_DIR, img_id)
        if img_path is None:
            x, y = (0.0, 0.0)
        else:
            x, y = predict_one(cfg, stageA_models, stageB_models, img_path)

        img_id_int = int(img_id)
        rows.append({"ImageID": f"{img_id_int}_Fovea_X", "value": x})
        rows.append({"ImageID": f"{img_id_int}_Fovea_Y", "value": y})

    df = pd.DataFrame(rows)
    df.to_csv(cfg.SUBMISSION_PATH, index=False)
    print(f"✓ saved submission: {cfg.SUBMISSION_PATH}")


# =========================================================
# Main
# =========================================================
def main():
    cfg = Config()
    seed_everything(cfg.SEED)

    print("=" * 78)
    print("StageB MAI-style: EfficientNet encoder + UNet decoder + Heatmap + DSNT + refine")
    print("Device:", cfg.DEVICE)
    print(f"ROI={cfg.ROI_IMG}, HM={cfg.HM_SIZE}, SIGMA={cfg.SIGMA}, folds={cfg.FOLDS}, topK={cfg.TOPK}")
    print("=" * 78)

    # load GT
    gt = load_gt_dict(cfg.GT_CSV)
    train_ids = list_image_ids(cfg.TRAIN_DIR)

    # load StageA
    stageA_paths = [p for p in cfg.STAGEA_CKPTS if os.path.exists(p)]
    assert len(stageA_paths) > 0, "没找到 StageA ckpt，请在 Config.STAGEA_CKPTS 里填对路径"

    stageA_models = []
    for p in stageA_paths:
        ck = torch.load(p, map_location=cfg.DEVICE)
        m = ResNet18BBoxReg(pretrained=False).to(cfg.DEVICE)
        m.load_state_dict(ck["model"])
        m.eval()
        stageA_models.append(m)

    # train StageB (KFold)
    kf = KFold(n_splits=cfg.FOLDS, shuffle=True, random_state=cfg.SEED)
    ckpts = []
    scores = []
    for fold, (tr_idx, va_idx) in enumerate(kf.split(train_ids), start=1):
        tr_ids = [train_ids[i] for i in tr_idx]
        va_ids = [train_ids[i] for i in va_idx]
        ckpt, score = train_one_fold(cfg, fold, tr_ids, va_ids, gt, stageA_models)
        ckpts.append((ckpt, score))
        scores.append(score)

    ckpts = sorted(ckpts, key=lambda x: x[1])
    use_paths = [p for p, _ in ckpts[:cfg.TOPK]]
    print("Fold scores:", scores)
    print("Use StageB ckpts:", use_paths)

    # submission
    generate_submission(cfg, stageA_models, use_paths)
    print("=" * 78)
    print("Done.")
    print("=" * 78)


if __name__ == "__main__":
    main()