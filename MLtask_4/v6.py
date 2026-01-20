"""
Task4: Fovea中央凹精准定位 - 最优方案v6
结合GAMMA竞赛冠军思路 + 两阶段coarse-to-fine策略

核心策略：
1. Coarse Stage: 全图热图定位粗略中心点
2. Fine Stage: 局部裁剪精细定位
3. Spatial Softmax (DSNT) 坐标回归
4. Multi-scale TTA
5. Darkest point后处理（生理先验：中央凹最暗）

目标MSE < 500
"""

import os
import cv2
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


# =========================
# Config
# =========================
class Config:
    # ---- paths ----
    DATA_ROOT = r"e:\MLtask_4\detection"
    TRAIN_DIR = os.path.join(DATA_ROOT, "train")
    TEST_DIR = os.path.join(DATA_ROOT, "test")
    GT_CSV = os.path.join(DATA_ROOT, "fovea_localization_train_GT.csv")

    OUT_DIR = r"e:\MLtask_4\output_v6_best"
    CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
    SUBMISSION_PATH = os.path.join(OUT_DIR, "submission.csv")

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- coarse stage (全图粗定位) ----
    COARSE_IMG_SIZE = 512
    COARSE_HM_SIZE = 128
    COARSE_SIGMA = 2.0

    # ---- fine stage (局部精细定位) ----
    FINE_IMG_SIZE = 384
    FINE_HM_SIZE = 96
    FINE_SIGMA = 1.5
    FINE_ROI_SIZE = 512  # 围绕粗定位点裁剪的窗口大小

    # ---- training ----
    EPOCHS = 150
    BATCH_SIZE = 8
    NUM_WORKERS = 4
    LR = 3e-4
    WD = 1e-4
    PATIENCE = 25
    AMP = True
    SEED = 42

    # ---- CV / Ensemble ----
    USE_KFOLD = True
    KFOLD_SPLITS = 3
    ENSEMBLE_TOPK = 3

    # ---- TTA ----
    USE_TTA = True

    # ---- augmentation ----
    AUG_HFLIP_P = 0.5
    AUG_ROT_P = 0.3
    AUG_ROT_DEG = 10
    AUG_BC_P = 0.3

    # ---- losses ----
    W_HM = 1.0
    W_XY = 3.0

    # ---- spatial softmax ----
    TAU = 0.25  # temperature for spatial softmax

    # ---- darkest refine ----
    USE_DARKEST_REFINE = True
    REFINE_RADIUS = 20
    REFINE_BLUR = True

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


def pad_to_square(image, x_gt=None, y_gt=None, border_mode=cv2.BORDER_REFLECT_101):
    h, w = image.shape[:2]
    size = max(h, w)
    pad_top = (size - h) // 2
    pad_bottom = size - h - pad_top
    pad_left = (size - w) // 2
    pad_right = size - w - pad_left

    square = cv2.copyMakeBorder(
        image, pad_top, pad_bottom, pad_left, pad_right, borderType=border_mode
    )

    if x_gt is not None and y_gt is not None:
        x_pad = x_gt + pad_left
        y_pad = y_gt + pad_top
        return square, (pad_left, pad_top, size, w, h, x_pad, y_pad)

    return square, (pad_left, pad_top, size, w, h, None, None)


def refine_with_darkest_point(image_rgb, x_pred, y_pred, radius=20, blur=True):
    """生理先验：中央凹是最暗的区域"""
    h, w = image_rgb.shape[:2]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    x_int = int(np.clip(x_pred, 0, w - 1))
    y_int = int(np.clip(y_pred, 0, h - 1))

    x_min = max(0, x_int - radius)
    x_max = min(w, x_int + radius + 1)
    y_min = max(0, y_int - radius)
    y_max = min(h, y_int + radius + 1)

    window = gray[y_min:y_max, x_min:x_max]
    if window.size == 0:
        return x_pred, y_pred

    if blur and min(window.shape[0], window.shape[1]) >= 5:
        window = cv2.GaussianBlur(window, (5, 5), 0)

    min_loc = np.unravel_index(window.argmin(), window.shape)
    x_refined = float(x_min + min_loc[1])
    y_refined = float(y_min + min_loc[0])
    return x_refined, y_refined


# =========================
# Dataset
# =========================
class FoveaCoarseDataset(Dataset):
    """粗定位阶段数据集：全图输入"""
    
    def __init__(self, cfg: Config, ids, gt_dict, folder, is_train=True):
        self.cfg = cfg
        self.ids = ids
        self.gt = gt_dict
        self.folder = folder
        self.is_train = is_train

    def __len__(self):
        return len(self.ids)

    def _augment(self, img, x, y):
        cfg = self.cfg
        if not self.is_train:
            return img, x, y

        if random.random() < cfg.AUG_HFLIP_P:
            img = cv2.flip(img, 1)
            x = (cfg.COARSE_IMG_SIZE - 1) - x

        if random.random() < cfg.AUG_ROT_P:
            angle = random.uniform(-cfg.AUG_ROT_DEG, cfg.AUG_ROT_DEG)
            c = (cfg.COARSE_IMG_SIZE / 2, cfg.COARSE_IMG_SIZE / 2)
            M = cv2.getRotationMatrix2D(c, angle, 1.0)
            img = cv2.warpAffine(
                img, M, (cfg.COARSE_IMG_SIZE, cfg.COARSE_IMG_SIZE),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
            )
            px = M[0, 0] * x + M[0, 1] * y + M[0, 2]
            py = M[1, 0] * x + M[1, 1] * y + M[1, 2]
            x, y = float(px), float(py)

        if random.random() < cfg.AUG_BC_P:
            alpha = random.uniform(0.85, 1.15)
            beta = random.uniform(-15, 15)
            img = np.clip(alpha * img + beta, 0, 255).astype(np.uint8)

        x = float(np.clip(x, 0, cfg.COARSE_IMG_SIZE - 1))
        y = float(np.clip(y, 0, cfg.COARSE_IMG_SIZE - 1))
        return img, x, y

    def __getitem__(self, idx):
        cfg = self.cfg
        img_id = self.ids[idx]
        path = find_image_path(self.folder, img_id)
        if path is None:
            raise FileNotFoundError(img_id)

        bgr = cv2.imread(path)
        if bgr is None:
            raise ValueError(f"cannot read {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        H0, W0 = rgb.shape[:2]

        x_gt, y_gt = self.gt[img_id]

        sq, params = pad_to_square(rgb, x_gt, y_gt)
        pad_left, pad_top, sq_size, _, _, x_pad, y_pad = params

        sq_rs = cv2.resize(sq, (cfg.COARSE_IMG_SIZE, cfg.COARSE_IMG_SIZE), interpolation=cv2.INTER_LINEAR)

        scale = cfg.COARSE_IMG_SIZE / sq_size
        x_rs = x_pad * scale
        y_rs = y_pad * scale

        sq_rs, x_rs, y_rs = self._augment(sq_rs, x_rs, y_rs)

        s_hm = cfg.COARSE_HM_SIZE / cfg.COARSE_IMG_SIZE
        cx = x_rs * s_hm
        cy = y_rs * s_hm
        hm = gaussian_heatmap(cfg.COARSE_HM_SIZE, cfg.COARSE_HM_SIZE, cx, cy, cfg.COARSE_SIGMA)
        hm_t = torch.from_numpy(hm).unsqueeze(0).float()

        coord = torch.tensor(
            [x_rs / (cfg.COARSE_IMG_SIZE - 1), y_rs / (cfg.COARSE_IMG_SIZE - 1)],
            dtype=torch.float32
        )

        img_t = torch.from_numpy(normalize_rgb(sq_rs)).float()
        meta = torch.tensor([W0, H0, pad_left, pad_top, sq_size], dtype=torch.float32)

        return {"image": img_t, "heatmap": hm_t, "coord": coord, "meta": meta, "img_id": img_id}


# =========================
# Model: ResNet18 UNet for Heatmap
# =========================
class ConvBNReLU(nn.Module):
    def __init__(self, in_c, out_c, k=3, s=1, p=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, k, s, p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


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


class ResNet18UNetLite(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        enc = models.resnet18(pretrained=pretrained)

        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)
        self.maxpool = enc.maxpool
        self.e1 = enc.layer1
        self.e2 = enc.layer2
        self.e3 = enc.layer3
        self.e4 = enc.layer4

        self.up3 = UpBlock(512, 256, 256)
        self.up2 = UpBlock(256, 128, 128)
        self.up1 = UpBlock(128, 64, 64)

        self.up0 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 2, 2),
            ConvBNReLU(32, 32),
            nn.ConvTranspose2d(32, 16, 2, 2),
            ConvBNReLU(16, 16),
        )

        self.head = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, x):
        s0 = self.stem(x)
        p0 = self.maxpool(s0)
        s1 = self.e1(p0)
        s2 = self.e2(s1)
        s3 = self.e3(s2)
        s4 = self.e4(s3)

        d3 = self.up3(s4, s3)
        d2 = self.up2(d3, s2)
        d1 = self.up1(d2, s1)
        d0 = self.up0(d1)

        hm_full = self.head(d0)
        return hm_full


# =========================
# Spatial Softmax (DSNT)
# =========================
def soft_argmax_2d(hm_logits, tau=0.25):
    """
    Spatial softmax + expectation
    hm_logits: [B,1,H,W]
    returns [B,2] in [0,1]
    """
    B, _, H, W = hm_logits.shape
    x = hm_logits.view(B, -1) / max(tau, 1e-6)
    p = torch.softmax(x, dim=1)

    xs = torch.linspace(0, 1, W, device=hm_logits.device)
    ys = torch.linspace(0, 1, H, device=hm_logits.device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    xx = xx.reshape(-1)
    yy = yy.reshape(-1)

    x_coord = (p * xx).sum(dim=1)
    y_coord = (p * yy).sum(dim=1)
    return torch.stack([x_coord, y_coord], dim=1)


def argmax_2d(hm_logits):
    B, _, H, W = hm_logits.shape
    hm = torch.sigmoid(hm_logits)
    hm = hm.view(B, -1)
    idx = torch.argmax(hm, dim=1)
    y = (idx // W).float()
    x = (idx % W).float()
    x = x / (W - 1)
    y = y / (H - 1)
    return torch.stack([x, y], dim=1)


def decode_coords(hm_logits, blend=0.0, tau=0.25):
    c_soft = soft_argmax_2d(hm_logits, tau=tau)
    if blend > 0:
        c_arg = argmax_2d(hm_logits)
        return (1.0 - blend) * c_soft + blend * c_arg
    return c_soft


# =========================
# Train / Eval
# =========================
@torch.no_grad()
def eval_fold(cfg, model, val_ids, gt_dict):
    model.eval()
    total, cnt = 0.0, 0

    for img_id in val_ids:
        path = find_image_path(cfg.TRAIN_DIR, img_id)
        if path is None:
            continue
        bgr = cv2.imread(path)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x_gt, y_gt = gt_dict[img_id]

        sq, params = pad_to_square(rgb)
        pad_left, pad_top, sq_size, W0, H0, _, _ = params

        sq_rs = cv2.resize(sq, (cfg.COARSE_IMG_SIZE, cfg.COARSE_IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        x_in = torch.from_numpy(normalize_rgb(sq_rs)).float().unsqueeze(0).to(cfg.DEVICE)

        hm_full = model(x_in)
        hm = nn.functional.interpolate(hm_full, size=(cfg.COARSE_HM_SIZE, cfg.COARSE_HM_SIZE), mode="bilinear", align_corners=False)

        coord = decode_coords(hm, blend=0.0, tau=cfg.TAU)[0].detach().cpu().numpy()
        x_rs = coord[0] * (cfg.COARSE_IMG_SIZE - 1)
        y_rs = coord[1] * (cfg.COARSE_IMG_SIZE - 1)

        scale_back = sq_size / cfg.COARSE_IMG_SIZE
        x_in_sq = x_rs * scale_back
        y_in_sq = y_rs * scale_back
        x_pred = float(x_in_sq - pad_left)
        y_pred = float(y_in_sq - pad_top)

        x_pred = float(np.clip(x_pred, 0, W0))
        y_pred = float(np.clip(y_pred, 0, H0))

        total += mse_xy((x_pred, y_pred), (x_gt, y_gt))
        cnt += 1

    return total / max(cnt, 1)


def train_one_fold(cfg, fold, train_ids, val_ids, gt_dict):
    device = cfg.DEVICE
    model = ResNet18UNetLite(pretrained=True).to(device)

    tr_ds = FoveaCoarseDataset(cfg, train_ids, gt_dict, cfg.TRAIN_DIR, is_train=True)
    tr_loader = DataLoader(
        tr_ds, batch_size=cfg.BATCH_SIZE, shuffle=True,
        num_workers=cfg.NUM_WORKERS, pin_memory=True, drop_last=True
    )

    opt = optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WD)
    sch = CosineAnnealingLR(opt, T_max=cfg.EPOCHS, eta_min=1e-6)

    xy_loss = nn.SmoothL1Loss()
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.AMP and device.startswith("cuda")))

    best = 1e18
    bad = 0
    ckpt_path = os.path.join(cfg.CKPT_DIR, f"best_fold{fold}.pth")

    for epoch in range(cfg.EPOCHS):
        model.train()
        running = 0.0

        pbar = tqdm(tr_loader, desc=f"Fold{fold} Ep{epoch+1}/{cfg.EPOCHS}", leave=False)
        for batch in pbar:
            img = batch["image"].to(device, non_blocking=True)
            hm_gt = batch["heatmap"].to(device, non_blocking=True)
            coord_gt = batch["coord"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=(cfg.AMP and device.startswith("cuda"))):
                hm_full = model(img)
                hm_pred = nn.functional.interpolate(
                    hm_full, size=(cfg.COARSE_HM_SIZE, cfg.COARSE_HM_SIZE), mode="bilinear", align_corners=False
                )

                hm_pred_sig = torch.sigmoid(hm_pred)
                loss_hm = ((hm_pred_sig - hm_gt) ** 2).mean()

                coord_pred = soft_argmax_2d(hm_pred, tau=cfg.TAU)
                loss_xy = xy_loss(coord_pred, coord_gt)

                loss = cfg.W_HM * loss_hm + cfg.W_XY * loss_xy

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            running += float(loss.item())
            pbar.set_postfix(loss=float(loss.item()), hm=float(loss_hm.item()), xy=float(loss_xy.item()))

        sch.step()

        val_mse = eval_fold(cfg, model, val_ids, gt_dict)
        print(f"[Fold {fold}] Epoch {epoch+1:03d} | TrainLoss {running/len(tr_loader):.4f} | ValMSE {val_mse:.3f}")

        if val_mse < best:
            best = val_mse
            bad = 0
            torch.save({"model": model.state_dict()}, ckpt_path)
            print(f"  ✓ Save best: {best:.3f}")
        else:
            bad += 1
            if bad >= cfg.PATIENCE:
                print(f"  Early stop (patience={cfg.PATIENCE})")
                break

    return ckpt_path, best


# =========================
# Two-stage Coarse-to-Fine Inference
# =========================
@torch.no_grad()
def predict_coarse_to_fine(cfg, model, img_path):
    """
    两阶段推理：
    1. Coarse: 全图预测粗略中心
    2. Fine: 围绕粗略中心裁剪局部区域，再次预测精细坐标
    """
    bgr = cv2.imread(img_path)
    if bgr is None:
        return (0.0, 0.0)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    H0, W0 = rgb.shape[:2]

    # ===== Stage 1: Coarse =====
    sq, params = pad_to_square(rgb)
    pad_left, pad_top, sq_size, _, _, _, _ = params

    sq_rs = cv2.resize(sq, (cfg.COARSE_IMG_SIZE, cfg.COARSE_IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    x_in = torch.from_numpy(normalize_rgb(sq_rs)).float().unsqueeze(0).to(cfg.DEVICE)

    hm_full = model(x_in)
    hm = nn.functional.interpolate(hm_full, size=(cfg.COARSE_HM_SIZE, cfg.COARSE_HM_SIZE), mode="bilinear", align_corners=False)

    # TTA: horizontal flip
    if cfg.USE_TTA:
        sq_rs_f = cv2.flip(sq_rs, 1)
        x_in_f = torch.from_numpy(normalize_rgb(sq_rs_f)).float().unsqueeze(0).to(cfg.DEVICE)
        hm_full_f = model(x_in_f)
        hm_f = nn.functional.interpolate(hm_full_f, size=(cfg.COARSE_HM_SIZE, cfg.COARSE_HM_SIZE), mode="bilinear", align_corners=False)
        hm_f = torch.flip(hm_f, dims=[3])
        hm = (hm + hm_f) / 2.0

    coord = decode_coords(hm, blend=0.0, tau=cfg.TAU)[0].detach().cpu().numpy()
    x_coarse = coord[0] * (cfg.COARSE_IMG_SIZE - 1)
    y_coarse = coord[1] * (cfg.COARSE_IMG_SIZE - 1)

    # 转换到正方形坐标
    scale_back = sq_size / cfg.COARSE_IMG_SIZE
    x_sq = x_coarse * scale_back
    y_sq = y_coarse * scale_back

    # ===== Stage 2: Fine (局部裁剪精细定位) =====
    # 围绕粗定位点裁剪 FINE_ROI_SIZE 的窗口
    roi_half = cfg.FINE_ROI_SIZE // 2
    x_min = max(0, int(x_sq - roi_half))
    y_min = max(0, int(y_sq - roi_half))
    x_max = min(sq_size, int(x_sq + roi_half))
    y_max = min(sq_size, int(y_sq + roi_half))

    roi = sq[y_min:y_max, x_min:x_max]
    if roi.shape[0] == 0 or roi.shape[1] == 0:
        # fallback to coarse
        x_pred = float(x_sq - pad_left)
        y_pred = float(y_sq - pad_top)
    else:
        roi_rs = cv2.resize(roi, (cfg.FINE_IMG_SIZE, cfg.FINE_IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        x_roi = torch.from_numpy(normalize_rgb(roi_rs)).float().unsqueeze(0).to(cfg.DEVICE)

        hm_fine_full = model(x_roi)
        hm_fine = nn.functional.interpolate(hm_fine_full, size=(cfg.FINE_HM_SIZE, cfg.FINE_HM_SIZE), mode="bilinear", align_corners=False)

        # TTA for fine stage
        if cfg.USE_TTA:
            roi_rs_f = cv2.flip(roi_rs, 1)
            x_roi_f = torch.from_numpy(normalize_rgb(roi_rs_f)).float().unsqueeze(0).to(cfg.DEVICE)
            hm_fine_full_f = model(x_roi_f)
            hm_fine_f = nn.functional.interpolate(hm_fine_full_f, size=(cfg.FINE_HM_SIZE, cfg.FINE_HM_SIZE), mode="bilinear", align_corners=False)
            hm_fine_f = torch.flip(hm_fine_f, dims=[3])
            hm_fine = (hm_fine + hm_fine_f) / 2.0

        coord_fine = decode_coords(hm_fine, blend=0.0, tau=cfg.TAU)[0].detach().cpu().numpy()
        x_fine = coord_fine[0] * (cfg.FINE_IMG_SIZE - 1)
        y_fine = coord_fine[1] * (cfg.FINE_IMG_SIZE - 1)

        # 转回正方形坐标
        roi_w = x_max - x_min
        roi_h = y_max - y_min
        x_in_roi = x_fine / cfg.FINE_IMG_SIZE * roi_w
        y_in_roi = y_fine / cfg.FINE_IMG_SIZE * roi_h

        x_sq_fine = x_min + x_in_roi
        y_sq_fine = y_min + y_in_roi

        x_pred = float(x_sq_fine - pad_left)
        y_pred = float(y_sq_fine - pad_top)

    x_pred = float(np.clip(x_pred, 0, W0))
    y_pred = float(np.clip(y_pred, 0, H0))

    # Darkest point refine
    if cfg.USE_DARKEST_REFINE:
        x_pred, y_pred = refine_with_darkest_point(
            rgb, x_pred, y_pred, radius=cfg.REFINE_RADIUS, blur=cfg.REFINE_BLUR
        )

    return (x_pred, y_pred)


def generate_submission(cfg, ckpt_paths, out_csv):
    models_list = []
    for p in ckpt_paths:
        ck = torch.load(p, map_location=cfg.DEVICE)
        m = ResNet18UNetLite(pretrained=False).to(cfg.DEVICE)
        m.load_state_dict(ck["model"])
        m.eval()
        models_list.append(m)

    test_ids = list_image_ids(cfg.TEST_DIR)
    rows = []

    for img_id in tqdm(test_ids, desc="Infer"):
        img_path = find_image_path(cfg.TEST_DIR, img_id)
        if img_path is None:
            x, y = (0.0, 0.0)
        else:
            preds = [predict_coarse_to_fine(cfg, m, img_path) for m in models_list]
            x = float(np.mean([p[0] for p in preds]))
            y = float(np.mean([p[1] for p in preds]))

        img_id_int = int(img_id)
        rows.append({"ImageID": f"{img_id_int}_Fovea_X", "value": x})
        rows.append({"ImageID": f"{img_id_int}_Fovea_Y", "value": y})

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"✓ saved submission: {out_csv}")


# =========================
# Main
# =========================
def main():
    cfg = Config()
    seed_everything(cfg.SEED)

    print("=" * 72)
    print("Task4 - v6 BEST: Coarse-to-Fine + DSNT + TTA + Darkest Refine")
    print("Device:", cfg.DEVICE)
    print(f"Coarse: IMG={cfg.COARSE_IMG_SIZE}, HM={cfg.COARSE_HM_SIZE}, SIGMA={cfg.COARSE_SIGMA}")
    print(f"Fine: IMG={cfg.FINE_IMG_SIZE}, HM={cfg.FINE_HM_SIZE}, SIGMA={cfg.FINE_SIGMA}, ROI={cfg.FINE_ROI_SIZE}")
    print(f"TAU={cfg.TAU}, folds={cfg.KFOLD_SPLITS}, topK={cfg.ENSEMBLE_TOPK}")
    print("=" * 72)

    train_ids = list_image_ids(cfg.TRAIN_DIR)
    gt = load_gt_dict(cfg.GT_CSV)

    if cfg.USE_KFOLD:
        kf = KFold(n_splits=cfg.KFOLD_SPLITS, shuffle=True, random_state=cfg.SEED)
        ckpts = []
        scores = []

        for fold, (tr_idx, va_idx) in enumerate(kf.split(train_ids), start=1):
            tr_ids = [train_ids[i] for i in tr_idx]
            va_ids = [train_ids[i] for i in va_idx]
            ckpt, score = train_one_fold(cfg, fold, tr_ids, va_ids, gt)
            ckpts.append((ckpt, score))
            scores.append(score)

        ckpts = sorted(ckpts, key=lambda x: x[1])
        print("Fold scores:", scores)
        use_paths = [p for p, _ in ckpts[:cfg.ENSEMBLE_TOPK]]
        print("Use ckpts:", use_paths)
    else:
        random.shuffle(train_ids)
        n_val = max(10, int(0.2 * len(train_ids)))
        va_ids = train_ids[:n_val]
        tr_ids = train_ids[n_val:]
        ckpt, score = train_one_fold(cfg, 1, tr_ids, va_ids, gt)
        use_paths = [ckpt]
        print("ValMSE:", score)

    generate_submission(cfg, use_paths, cfg.SUBMISSION_PATH)
    print("=" * 72)
    print("Done.")
    print("=" * 72)


if __name__ == "__main__":
    main()
