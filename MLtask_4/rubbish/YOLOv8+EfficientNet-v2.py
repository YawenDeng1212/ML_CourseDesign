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


# =========================
# Config
# =========================
class Config:
    # ---- paths ----
    DATA_ROOT = r"e:\MLtask_4\detection"  # <<< 改这里
    TRAIN_DIR = os.path.join(DATA_ROOT, "train")
    TEST_DIR = os.path.join(DATA_ROOT, "test")
    GT_CSV = os.path.join(DATA_ROOT, "fovea_localization_train_GT.csv")

    OUT_DIR = r"e:\MLtask_4\output_heatmap_dsnt_best"  # <<< 改这里
    CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
    SUBMISSION_PATH = os.path.join(OUT_DIR, "submission.csv")

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- sizes ----
    # 稳进500：512/128 足够快
    # 想冲150：IMG_SIZE=640, HM_SIZE=160 or 192（更慢，但更精）
    IMG_SIZE = 640
    HM_SIZE = 160

    # ---- heatmap gaussian ----
    # sigma 小 -> 峰更尖，精度潜力更高；太小会训练难
    # 推荐：2.0 / 2.5 / 3.0 试
    SIGMA = 2.0

    # ---- training ----
    EPOCHS = 300
    BATCH_SIZE = 8       # 4050一般OK；OOM就改8/6
    NUM_WORKERS = 4
    LR = 8e-5            # 降低学习率提高稳定性
    WD = 1e-4
    PATIENCE = 50
    AMP = True

    # ---- CV / Ensemble ----
    USE_KFOLD = True
    KFOLD_SPLITS = 5
    ENSEMBLE_TOPK = 5     # 稳进500：3个就够；冲150可改5

    # ---- TTA ----
    USE_TTA = True        # 水平翻转TTA，几乎不费时

    # ---- augmentation ----
    # 医学眼底一般不建议 VerticalFlip，减小增强强度
    AUG_HFLIP_P = 0.5
    AUG_ROT_P = 0.2
    AUG_ROT_DEG = 8
    AUG_BC_P = 0.2
    
    # ---- prior constraints ----
    USE_CENTER_PRIOR = True    # 中心先验约束
    CENTER_WEIGHT = 3.0         # 中心区域权重
    USE_DARKEST_REFINE = True   # 邻域灰度最低点微调
    REFINE_RADIUS = 30          # 微调搜索半径（像素）

    # ---- loss weights ----
    # heatmap MSE + 坐标(soft-argmax) loss
    W_HM = 1.0
    W_XY = 3.0            # 想更贴近MSE可略增，比如2.5

    SEED = 42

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
    img = np.transpose(img, (2, 0, 1))  # CHW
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


def crop_center_square(image, x_gt=None, y_gt=None):
    """
    中心正方形裁剪（等比例缩放，避免拉伸）
    返回裁剪后的图像和坐标映射参数
    """
    h, w = image.shape[:2]
    size = min(h, w)
    
    # 计算裁剪起点（中心对齐）
    top = (h - size) // 2
    left = (w - size) // 2
    
    # 裁剪正方形
    cropped = image[top:top+size, left:left+size]
    
    # 映射GT坐标到裁剪后的坐标系
    if x_gt is not None and y_gt is not None:
        x_new = x_gt - left
        y_new = y_gt - top
        return cropped, (x_new, y_new, left, top, size)
    
    return cropped, (0, 0, left, top, size)


def restore_coords(x_pred, y_pred, crop_params, target_w, target_h):
    """
    将预测坐标从裁剪+缩放空间还原到原图坐标
    crop_params: (x_crop, y_crop, left, top, crop_size)
    """
    _, _, left, top, crop_size = crop_params
    
    # 从缩放空间还原到裁剪空间
    x_in_crop = x_pred
    y_in_crop = y_pred
    
    # 从裁剪空间还原到原图
    x_orig = x_in_crop + left
    y_orig = y_in_crop + top
    
    return x_orig, y_orig


def generate_center_prior_mask(h, w, center_weight=3.0):
    """
    生成中心先验mask：中心区域权重高，边缘权重低
    基于高斯分布，中心凹通常在图像中心区域
    """
    y, x = np.ogrid[:h, :w]
    cy, cx = h / 2, w / 2
    
    # 高斯权重，sigma为图像尺寸的1/4
    sigma = min(h, w) / 4.0
    mask = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma ** 2))
    
    # 归一化并增强中心权重
    mask = mask / mask.max()
    mask = mask * (center_weight - 1.0) + 1.0
    
    return mask.astype(np.float32)


def refine_with_darkest_point(image_rgb, x_pred, y_pred, radius=30):
    """
    邻域灰度最低点微调：中心凹附近通常是局部更暗区域
    在预测点附近搜索最暗点作为最终坐标
    """
    h, w = image_rgb.shape[:2]
    
    # 转灰度图
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    
    # 确定搜索窗口
    x_int = int(np.clip(x_pred, 0, w - 1))
    y_int = int(np.clip(y_pred, 0, h - 1))
    
    x_min = max(0, x_int - radius)
    x_max = min(w, x_int + radius + 1)
    y_min = max(0, y_int - radius)
    y_max = min(h, y_int + radius + 1)
    
    # 提取窗口
    window = gray[y_min:y_max, x_min:x_max]
    
    if window.size == 0:
        return x_pred, y_pred
    
    # 找最暗点（最小值）
    min_loc = np.unravel_index(window.argmin(), window.shape)
    
    # 转换回全图坐标
    x_refined = float(x_min + min_loc[1])
    y_refined = float(y_min + min_loc[0])
    
    return x_refined, y_refined


# =========================
# Dataset (full-image heatmap)
# =========================
class FoveaHeatmapDataset(Dataset):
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

        # HFlip
        if random.random() < cfg.AUG_HFLIP_P:
            img = cv2.flip(img, 1)
            x = (cfg.IMG_SIZE - 1) - x

        # small rotation (around center)
        if random.random() < cfg.AUG_ROT_P:
            angle = random.uniform(-cfg.AUG_ROT_DEG, cfg.AUG_ROT_DEG)
            c = (cfg.IMG_SIZE / 2, cfg.IMG_SIZE / 2)
            M = cv2.getRotationMatrix2D(c, angle, 1.0)
            img = cv2.warpAffine(
                img, M, (cfg.IMG_SIZE, cfg.IMG_SIZE),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
            )
            px = M[0, 0] * x + M[0, 1] * y + M[0, 2]
            py = M[1, 0] * x + M[1, 1] * y + M[1, 2]
            x, y = float(px), float(py)

        # brightness/contrast
        if random.random() < cfg.AUG_BC_P:
            alpha = random.uniform(0.9, 1.1)
            beta = random.uniform(-10, 10)
            img = np.clip(alpha * img + beta, 0, 255).astype(np.uint8)

        x = float(np.clip(x, 0, cfg.IMG_SIZE - 1))
        y = float(np.clip(y, 0, cfg.IMG_SIZE - 1))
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

        # 获取GT坐标
        x_gt, y_gt = self.gt[img_id]
        
        # 中心正方形裁剪（避免非等比例拉伸）
        rgb_square, (x_crop, y_crop, left, top, crop_size) = crop_center_square(rgb, x_gt, y_gt)
        
        # 等比例缩放到目标尺寸
        rgb_rs = cv2.resize(rgb_square, (cfg.IMG_SIZE, cfg.IMG_SIZE), interpolation=cv2.INTER_LINEAR)

        # 映射GT坐标到缩放后的空间
        scale = cfg.IMG_SIZE / crop_size
        x_rs = x_crop * scale
        y_rs = y_crop * scale

        # 数据增强
        rgb_rs, x_rs, y_rs = self._augment(rgb_rs, x_rs, y_rs)

        # 生成热图
        sx = cfg.HM_SIZE / cfg.IMG_SIZE
        cx = x_rs * sx
        cy = y_rs * sx
        hm = gaussian_heatmap(cfg.HM_SIZE, cfg.HM_SIZE, cx, cy, cfg.SIGMA)
        hm_t = torch.from_numpy(hm).unsqueeze(0).float()

        # 归一化坐标到[0,1]
        coord = torch.tensor(
            [x_rs / (cfg.IMG_SIZE - 1), y_rs / (cfg.IMG_SIZE - 1)],
            dtype=torch.float32
        )

        img_t = torch.from_numpy(normalize_rgb(rgb_rs)).float()
        # 保存原图尺寸和裁剪参数用于还原
        meta = torch.tensor([W0, H0, left, top, crop_size], dtype=torch.float32)
        return {"image": img_t, "heatmap": hm_t, "coord": coord, "meta": meta, "img_id": img_id}


# =========================
# Model: ResNet18 Encoder + Lite Decoder (UNet-ish)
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

        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)   # /2
        self.maxpool = enc.maxpool                                # /4
        self.e1 = enc.layer1                                      # /4  (64)
        self.e2 = enc.layer2                                      # /8  (128)
        self.e3 = enc.layer3                                      # /16 (256)
        self.e4 = enc.layer4                                      # /32 (512)

        self.up3 = UpBlock(512, 256, 256)  # /16
        self.up2 = UpBlock(256, 128, 128)  # /8
        self.up1 = UpBlock(128, 64, 64)    # /4

        self.up0 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 2, 2),   # /2
            ConvBNReLU(32, 32),
            nn.ConvTranspose2d(32, 16, 2, 2),   # /1
            ConvBNReLU(16, 16),
        )

        self.head = nn.Conv2d(16, 1, kernel_size=1)  # heatmap logits full res

    def forward(self, x):
        s0 = self.stem(x)          # 64, /2
        p0 = self.maxpool(s0)      # 64, /4
        s1 = self.e1(p0)           # 64, /4
        s2 = self.e2(s1)           # 128,/8
        s3 = self.e3(s2)           # 256,/16
        s4 = self.e4(s3)           # 512,/32

        d3 = self.up3(s4, s3)
        d2 = self.up2(d3, s2)
        d1 = self.up1(d2, s1)
        d0 = self.up0(d1)

        hm_full = self.head(d0)    # [B,1,IMG,IMG] logits
        return hm_full


# =========================
# Soft-argmax (DSNT-style)
# =========================
def soft_argmax_2d(hm_logits, eps=1e-6):
    """
    hm_logits: [B,1,H,W]
    Return coords_norm: [B,2] in [0,1] (x,y)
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
        H0, W0 = rgb.shape[:2]

        # 中心正方形裁剪
        rgb_square, crop_params = crop_center_square(rgb)
        rgb_rs = cv2.resize(rgb_square, (cfg.IMG_SIZE, cfg.IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        x = torch.from_numpy(normalize_rgb(rgb_rs)).float().unsqueeze(0).to(cfg.DEVICE)

        hm_full = model(x)
        hm = nn.functional.interpolate(hm_full, size=(cfg.HM_SIZE, cfg.HM_SIZE), mode="bilinear", align_corners=False)

        coord_hm = soft_argmax_2d(hm)[0].detach().cpu().numpy()
        x_rs = coord_hm[0] * (cfg.IMG_SIZE - 1)
        y_rs = coord_hm[1] * (cfg.IMG_SIZE - 1)

        # 从缩放空间还原到裁剪空间
        _, _, left, top, crop_size = crop_params
        scale = crop_size / cfg.IMG_SIZE
        x_in_crop = x_rs * scale
        y_in_crop = y_rs * scale
        
        # 还原到原图坐标
        x_pred = x_in_crop + left
        y_pred = y_in_crop + top
        
        # 邻域灰度最低点微调
        if cfg.USE_DARKEST_REFINE:
            x_pred, y_pred = refine_with_darkest_point(rgb, x_pred, y_pred, cfg.REFINE_RADIUS)

        x_gt, y_gt = gt_dict[img_id]
        total += mse_xy((x_pred, y_pred), (x_gt, y_gt))
        cnt += 1

    return total / max(cnt, 1)


def train_one_fold(cfg, fold, train_ids, val_ids, gt_dict):
    device = cfg.DEVICE
    model = ResNet18UNetLite(pretrained=True).to(device)

    tr_ds = FoveaHeatmapDataset(cfg, train_ids, gt_dict, cfg.TRAIN_DIR, is_train=True)
    va_ds = FoveaHeatmapDataset(cfg, val_ids, gt_dict, cfg.TRAIN_DIR, is_train=False)

    tr_loader = DataLoader(
        tr_ds, batch_size=cfg.BATCH_SIZE, shuffle=True,
        num_workers=cfg.NUM_WORKERS, pin_memory=True, drop_last=True
    )

    opt = optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WD)
    sch = CosineAnnealingLR(opt, T_max=cfg.EPOCHS, eta_min=1e-6)

    hm_loss = nn.MSELoss()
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
            hm_gt = batch["heatmap"].to(device, non_blocking=True)     # [B,1,HM,HM]
            coord_gt = batch["coord"].to(device, non_blocking=True)    # [B,2] in [0,1]

            opt.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=(cfg.AMP and device.startswith("cuda"))):
                hm_full = model(img)  # [B,1,IMG,IMG] logits
                hm_pred = nn.functional.interpolate(
                    hm_full, size=(cfg.HM_SIZE, cfg.HM_SIZE), mode="bilinear", align_corners=False
                )

                # heatmap loss (sigmoid output vs gaussian GT)
                hm_pred_sig = torch.sigmoid(hm_pred)
                loss_hm = hm_loss(hm_pred_sig, hm_gt)

                # DSNT-style coord loss (soft-argmax on logits)
                coord_pred = soft_argmax_2d(hm_pred)  # [B,2] in [0,1]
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
            torch.save(
                {"model": model.state_dict(),
                 "cfg": {"IMG_SIZE": cfg.IMG_SIZE, "HM_SIZE": cfg.HM_SIZE, "SIGMA": cfg.SIGMA}},
                ckpt_path
            )
            print(f"  ✓ Save best: {best:.3f}")
        else:
            bad += 1
            if bad >= cfg.PATIENCE:
                print(f"  Early stop (patience={cfg.PATIENCE})")
                break

    return ckpt_path, best


# =========================
# Inference / TTA / Submission
# =========================
@torch.no_grad()
def predict_one(cfg, model, img_path):
    bgr = cv2.imread(img_path)
    if bgr is None:
        return (0.0, 0.0)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    H0, W0 = rgb.shape[:2]

    def forward_rgb(rgb_in, crop_params_in):
        rgb_square, cp = crop_center_square(rgb_in)
        rgb_rs = cv2.resize(rgb_square, (cfg.IMG_SIZE, cfg.IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        x = torch.from_numpy(normalize_rgb(rgb_rs)).float().unsqueeze(0).to(cfg.DEVICE)
        hm_full = model(x)
        hm = nn.functional.interpolate(hm_full, size=(cfg.HM_SIZE, cfg.HM_SIZE), mode="bilinear", align_corners=False)
        return hm, cp

    hm, crop_params = forward_rgb(rgb, None)

    if cfg.USE_TTA:
        # 水平翻转TTA
        rgb_f = cv2.flip(rgb, 1)
        hm_f, _ = forward_rgb(rgb_f, None)
        hm_f = torch.flip(hm_f, dims=[3])
        hm = (hm + hm_f) / 2.0

    coord = soft_argmax_2d(hm)[0].detach().cpu().numpy()
    x_rs = coord[0] * (cfg.IMG_SIZE - 1)
    y_rs = coord[1] * (cfg.IMG_SIZE - 1)

    # 从缩放空间还原到裁剪空间
    _, _, left, top, crop_size = crop_params
    scale = crop_size / cfg.IMG_SIZE
    x_in_crop = x_rs * scale
    y_in_crop = y_rs * scale
    
    # 还原到原图坐标
    x_pred = float(x_in_crop + left)
    y_pred = float(y_in_crop + top)
    
    # 邻域灰度最低点微调
    if cfg.USE_DARKEST_REFINE:
        x_pred, y_pred = refine_with_darkest_point(rgb, x_pred, y_pred, cfg.REFINE_RADIUS)

    x_pred = float(np.clip(x_pred, 0, W0))
    y_pred = float(np.clip(y_pred, 0, H0))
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
            preds = [predict_one(cfg, m, img_path) for m in models_list]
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

    print("=" * 70)
    print("Task4 - Heatmap + Soft-argmax (DSNT-style) - Best Stable Baseline")
    print("Device:", cfg.DEVICE)
    print(f"IMG_SIZE={cfg.IMG_SIZE}, HM_SIZE={cfg.HM_SIZE}, SIGMA={cfg.SIGMA}")
    print("=" * 70)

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
    print("=" * 70)
    print("Done.")
    print("=" * 70)


if __name__ == "__main__":
    main()