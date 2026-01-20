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
from torch.utils.data import Dataset, DataLoader, get_worker_info
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.model_selection import KFold

import torchvision.models as models

warnings.filterwarnings("ignore")


# =========================================================
# Config
# =========================================================
class Config:
    # ---- paths ----
    DATA_ROOT = r"e:\MLtask_4\detection"  # <<< 改这里
    TRAIN_DIR = os.path.join(DATA_ROOT, "train")
    TEST_DIR = os.path.join(DATA_ROOT, "test")
    GT_CSV = os.path.join(DATA_ROOT, "fovea_localization_train_GT.csv")

    OUT_DIR = r"e:\MLtask_4\output_stageB_simcc"  # <<< 改这里
    CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
    SUBMISSION_PATH = os.path.join(OUT_DIR, "submission.csv")

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SEED = 42

    # ---- StageA ckpts (只加载，不训练) ----
    STAGEA_CKPTS = [
        r"e:\MLtask_4\output_best_roi_two_stage-early\checkpoints\stageA_best_fold1.pth",
        r"e:\MLtask_4\output_best_roi_two_stage-early\checkpoints\stageA_best_fold2.pth",
        r"e:\MLtask_4\output_best_roi_two_stage-early\checkpoints\stageA_best_fold3.pth",
    ]  # <<< 改这里（至少1个存在）

    # StageA 输入尺寸（按你 StageA 训练时的尺寸填写）
    STAGEA_IMG = 512

    # ---- ROI for StageB ----
    ROI_IMG = 512
    ROI_MARGIN = 0.80          # 训练/验证：大一些更稳
    ROI_MARGIN_TEST = 0.55     # 推理：小一些更精

    # 训练时 ROI jitter（解决 StageB 偏差的关键）
    JITTER_SHIFT = 0.04
    JITTER_SCALE = 0.06
    JITTER_MARGIN = (0.60, 1.00)

    # ---- SimCC ----
    SIMCC_SPLIT_RATIO = 2

    # sigma 用 ROI像素定义（越小越尖）
    LABEL_SIGMA_PX = 1.2

    # loss 权重：KL + (很小)坐标回归辅助
    W_KL = 1.0
    W_XY = 0.01

    # ---- Model ----
    BACKBONE = "b2"  # "b0"/"b2"/"b3"
    DROPOUT = 0.2

    # learnable logit scale（让分布变尖）
    INIT_LOGIT_SCALE = 8.0

    # ---- Training ----
    FOLDS = 3
    TOPK = 3
    EPOCHS = 80
    BATCH_SIZE = 4
    LR = 2e-4
    WD = 1e-4
    PATIENCE = 25
    AMP = True
    NUM_WORKERS = 4

    # ---- Augmentation（眼底不建议竖翻）----
    AUG_HFLIP_P = 0.5
    AUG_ROT_P = 0.15
    AUG_ROT_DEG = 8
    AUG_BC_P = 0.15

    # ---- Inference ----
    USE_TTA = True  # 仅HFlip
    USE_DARK_REFINE = True
    DARK_RADIUS = 18

    # ---- Logging / Debug (关键：默认不打断tqdm) ----
    DEBUG = False  # ✅ 默认False：保证同一个epoch进度条只占一行
    DEBUG_EPOCHS = 5
    DEBUG_SAMPLES = 3          # Dataset前N个样本打印
    DEBUG_VAL_SAMPLES = 3      # Val前N个样本打印
    DEBUG_TRAIN_BATCH0_EPOCHS = 3  # Train每个epoch的Batch0打印
    TQDM_MININTERVAL = 1.0     # tqdm刷新最小间隔（减少刷屏）
    TQDM_DYNAMIC_NCOLS = True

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


def refine_with_darkest_point(rgb, x_pred, y_pred, radius=18):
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


def gaussian_1d(L, mu, sigma):
    xs = np.arange(L, dtype=np.float32)
    g = np.exp(-0.5 * ((xs - mu) / max(float(sigma), 1e-6)) ** 2)
    g = g / (g.sum() + 1e-9)
    return g.astype(np.float32)


# =========================================================
# StageA model (bbox reg): output normalized cx,cy,bw,bh in [0,1]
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
        out = torch.sigmoid(self.head(feat))
        return out


@torch.no_grad()
def stageA_predict_bbox(cfg, stageA_models, rgb):
    H, W = rgb.shape[:2]
    sq, (pad_left, pad_top, sq_size, _, _) = pad_to_square(rgb)
    sq_rs = cv2.resize(sq, (cfg.STAGEA_IMG, cfg.STAGEA_IMG), interpolation=cv2.INTER_LINEAR)
    x = torch.from_numpy(normalize_rgb(sq_rs)).float().unsqueeze(0).to(cfg.DEVICE)

    preds = []
    for m in stageA_models:
        p = m(x)[0].detach().cpu().numpy().astype(np.float32)
        preds.append(p)
    p = np.mean(preds, axis=0)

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


@torch.no_grad()
def precompute_stageA_bboxes(cfg, ids, folder, stageA_models):
    bbox_dict = {}
    for img_id in tqdm(ids, desc="Precompute StageA bbox", dynamic_ncols=cfg.TQDM_DYNAMIC_NCOLS):
        p = find_image_path(folder, img_id)
        if p is None:
            continue
        bgr = cv2.imread(p)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        bbox = stageA_predict_bbox(cfg, stageA_models, rgb)
        bbox_dict[img_id] = bbox
    return bbox_dict


# =========================================================
# Dataset: ROI crop + SimCC label
# =========================================================
class ROISimCCDataset(Dataset):
    def __init__(self, cfg: Config, ids, gt_dict, folder, bbox_dict, is_train=True, epoch=0):
        self.cfg = cfg
        self.ids = ids
        self.gt = gt_dict
        self.folder = folder
        self.bbox_dict = bbox_dict
        self.is_train = is_train
        self.epoch = epoch

        self.Lx = cfg.ROI_IMG * cfg.SIMCC_SPLIT_RATIO
        self.Ly = cfg.ROI_IMG * cfg.SIMCC_SPLIT_RATIO

        # sigma_pix(ROI像素) -> sigma_bins(分箱)
        self.sigma_x = cfg.LABEL_SIGMA_PX * (self.Lx - 1) / (cfg.ROI_IMG - 1)
        self.sigma_y = cfg.LABEL_SIGMA_PX * (self.Ly - 1) / (cfg.ROI_IMG - 1)

    def __len__(self):
        return len(self.ids)

    def _augment_roi(self, roi, x, y):
        cfg = self.cfg
        H, W = roi.shape[:2]

        if random.random() < cfg.AUG_HFLIP_P:
            roi = cv2.flip(roi, 1)
            x = (W - 1) - x

        if random.random() < cfg.AUG_ROT_P:
            angle = random.uniform(-cfg.AUG_ROT_DEG, cfg.AUG_ROT_DEG)
            c = (W / 2, H / 2)
            M = cv2.getRotationMatrix2D(c, angle, 1.0)
            roi = cv2.warpAffine(roi, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            px = M[0, 0] * x + M[0, 1] * y + M[0, 2]
            py = M[1, 0] * x + M[1, 1] * y + M[1, 2]
            x, y = float(px), float(py)

        if random.random() < cfg.AUG_BC_P:
            alpha = random.uniform(0.9, 1.1)
            beta = random.uniform(-10, 10)
            roi = np.clip(alpha * roi + beta, 0, 255).astype(np.uint8)

        x = float(np.clip(x, 0, W - 1))
        y = float(np.clip(y, 0, H - 1))
        return roi, x, y

    def _roi_from_bbox(self, rgb, bbox, jitter=False):
        cfg = self.cfg
        H0, W0 = rgb.shape[:2]
        xmin, ymin, xmax, ymax = bbox

        cx, cy, bw, bh = bbox_to_cxcywh([xmin, ymin, xmax, ymax])

        if jitter and self.is_train:
            cx += random.uniform(-cfg.JITTER_SHIFT, cfg.JITTER_SHIFT) * bw
            cy += random.uniform(-cfg.JITTER_SHIFT, cfg.JITTER_SHIFT) * bh
            bw *= (1.0 + random.uniform(-cfg.JITTER_SCALE, cfg.JITTER_SCALE))
            bh *= (1.0 + random.uniform(-cfg.JITTER_SCALE, cfg.JITTER_SCALE))
            margin = random.uniform(cfg.JITTER_MARGIN[0], cfg.JITTER_MARGIN[1])
        else:
            margin = cfg.ROI_MARGIN

        bw2 = bw * (1.0 + margin)
        bh2 = bh * (1.0 + margin)
        xmin2, ymin2, xmax2, ymax2 = cxcywh_to_xyxy(cx, cy, bw2, bh2)
        xmin2, ymin2, xmax2, ymax2 = clip_xyxy(xmin2, ymin2, xmax2, ymax2, W0, H0)

        roi = rgb[int(ymin2):int(ymax2), int(xmin2):int(xmax2)]
        if roi.size == 0:
            roi = rgb.copy()
            xmin2, ymin2, xmax2, ymax2 = 0.0, 0.0, float(W0 - 1), float(H0 - 1)

        return roi, (xmin2, ymin2, xmax2, ymax2, W0, H0)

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

        bbox = self.bbox_dict.get(img_id, [0.0, 0.0, rgb.shape[1] - 1, rgb.shape[0] - 1])
        roi, meta = self._roi_from_bbox(rgb, bbox, jitter=True)
        roi_rs = cv2.resize(roi, (cfg.ROI_IMG, cfg.ROI_IMG), interpolation=cv2.INTER_LINEAR)

        if img_id in self.gt:
            x_gt, y_gt = self.gt[img_id]
        else:
            x_gt, y_gt = 0.0, 0.0

        xmin2, ymin2, xmax2, ymax2, W0, H0 = meta
        rw = (xmax2 - xmin2)
        rh = (ymax2 - ymin2)

        # map GT to ROI pixel coords
        x_in = (x_gt - xmin2) / max(rw, 1e-6) * (cfg.ROI_IMG - 1)
        y_in = (y_gt - ymin2) / max(rh, 1e-6) * (cfg.ROI_IMG - 1)
        x_in = float(np.clip(x_in, 0, cfg.ROI_IMG - 1))
        y_in = float(np.clip(y_in, 0, cfg.ROI_IMG - 1))

        if self.is_train:
            roi_rs, x_in, y_in = self._augment_roi(roi_rs, x_in, y_in)

        # bins mu in [0, L-1]
        x01 = x_in / (cfg.ROI_IMG - 1)
        y01 = y_in / (cfg.ROI_IMG - 1)
        mu_x = x01 * (self.Lx - 1)
        mu_y = y01 * (self.Ly - 1)

        tx = gaussian_1d(self.Lx, mu_x, self.sigma_x)
        ty = gaussian_1d(self.Ly, mu_y, self.sigma_y)

        img_t = torch.from_numpy(normalize_rgb(roi_rs)).float()
        tx_t = torch.from_numpy(tx).float()
        ty_t = torch.from_numpy(ty).float()

        xy = torch.tensor([x01, y01], dtype=torch.float32)
        meta_t = torch.tensor([xmin2, ymin2, xmax2, ymax2, W0, H0], dtype=torch.float32)

        # ✅ 关键：只允许主进程打印，避免打烂tqdm（NUM_WORKERS>0时worker会乱序print）
        wi = get_worker_info()
        if (
            cfg.DEBUG
            and (wi is None)  # 主进程
            and (self.epoch <= cfg.DEBUG_EPOCHS)
            and (idx < cfg.DEBUG_SAMPLES)
        ):
            print(f"[DEBUG Ep{self.epoch} Sample{idx}] img_id={img_id}")
            print(f"  原图尺寸: W={W0}, H={H0}")
            print(f"  GT坐标(原图): x={x_gt:.1f}, y={y_gt:.1f}")
            print(f"  ROI: ({xmin2:.1f},{ymin2:.1f}) -> ({xmax2:.1f},{ymax2:.1f}) | 宽={rw:.1f}, 高={rh:.1f}")
            print(f"  GT映射到ROI: x_in={x_in:.1f}, y_in={y_in:.1f} (ROI_IMG={cfg.ROI_IMG})")
            print(f"  SimCC mu: mu_x={mu_x:.2f}, mu_y={mu_y:.2f} (Lx={self.Lx}, Ly={self.Ly})")
            print(f"  sigma_bins: sx={self.sigma_x:.2f}, sy={self.sigma_y:.2f}")
            print(f"  tx peak: {tx.max():.4f} at {tx.argmax()}, ty peak: {ty.max():.4f} at {ty.argmax()}")
            print()

        return {"image": img_t, "tx": tx_t, "ty": ty_t, "xy": xy, "meta": meta_t, "img_id": img_id}


# =========================================================
# Model: EfficientNet + SimCC head
# =========================================================
class SimCCHead(nn.Module):
    def __init__(self, in_ch, Lx, Ly, dropout=0.2, grid=8, hidden=1024):
        super().__init__()
        self.grid = grid
        self.reduce = nn.Sequential(
            nn.Conv2d(in_ch, 256, kernel_size=1, bias=False),
            nn.GroupNorm(32, 256),  # BN -> GN
            nn.SiLU(inplace=True),
        )
        self.drop2d = nn.Dropout2d(0.10)
        self.pool = nn.AdaptiveAvgPool2d((grid, grid))

        self.mlp = nn.Sequential(
            nn.Flatten(1),
            nn.Linear(256 * grid * grid, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.fc_x = nn.Linear(hidden, Lx)
        self.fc_y = nn.Linear(hidden, Ly)

    def forward(self, feat):
        x = self.reduce(feat)
        x = self.drop2d(x)
        x = self.pool(x)
        x = self.mlp(x)
        return self.fc_x(x), self.fc_y(x)


class EffSimCC(nn.Module):
    def __init__(self, backbone, Lx, Ly, dropout=0.2, pretrained=True, init_logit_scale=8.0):
        super().__init__()
        if backbone == "b0":
            net = models.efficientnet_b0(pretrained=pretrained)
            out_ch = 1280
        elif backbone == "b2":
            net = models.efficientnet_b2(pretrained=pretrained)
            out_ch = 1408
        else:
            net = models.efficientnet_b3(pretrained=pretrained)
            out_ch = 1536

        self.encoder = net.features
        self.head = SimCCHead(out_ch, Lx, Ly, dropout=dropout)

        # learnable scale（让softmax更尖）
        self.logit_scale = nn.Parameter(torch.log(torch.tensor(float(init_logit_scale))))

    def forward(self, x):
        feat = self.encoder(x)
        logx, logy = self.head(feat)
        s = torch.exp(self.logit_scale).clamp(1.0, 30.0)
        return logx * s, logy * s


def simcc_expectation_to_roi_px(logit, roi_img: int):
    prob = torch.softmax(logit, dim=1)
    idx = torch.arange(prob.shape[1], device=prob.device, dtype=prob.dtype)
    exp_bins = (prob * idx).sum(dim=1)
    L = prob.shape[1]
    return exp_bins * (roi_img - 1) / (L - 1)


# =========================================================
# Train / Eval
# =========================================================
def kl_div_loss(logit, target):
    logp = torch.log_softmax(logit, dim=1)
    return nn.functional.kl_div(logp, target, reduction="batchmean")


@torch.no_grad()
def eval_fold(cfg, model, ids, gt, bbox_dict, epoch=0):
    model.eval()
    ds = ROISimCCDataset(cfg, ids, gt, cfg.TRAIN_DIR, bbox_dict, is_train=False, epoch=epoch)

    total = 0.0
    for i in range(len(ds)):
        it = ds[i]
        img_id = it["img_id"]
        x = it["image"].unsqueeze(0).to(cfg.DEVICE)
        meta = it["meta"].cpu().numpy()

        logx, logy = model(x)
        x_roi = simcc_expectation_to_roi_px(logx, cfg.ROI_IMG)[0].item()
        y_roi = simcc_expectation_to_roi_px(logy, cfg.ROI_IMG)[0].item()

        if cfg.DEBUG and epoch <= cfg.DEBUG_EPOCHS and i < cfg.DEBUG_VAL_SAMPLES:
            prob_x = torch.softmax(logx[0], dim=0)
            prob_y = torch.softmax(logy[0], dim=0)
            print(f"[VAL Ep{epoch} #{i}] img_id={img_id}")
            print(f"  模型预测ROI: x_roi={x_roi:.2f}, y_roi={y_roi:.2f}")
            print(f"  prob_x: max={prob_x.max().item():.4f} at bin={prob_x.argmax().item()}, "
                  f"prob_y: max={prob_y.max().item():.4f} at bin={prob_y.argmax().item()}")

        xmin2, ymin2, xmax2, ymax2, W0, H0 = meta
        rw = (xmax2 - xmin2)
        rh = (ymax2 - ymin2)
        x_orig = xmin2 + (x_roi / (cfg.ROI_IMG - 1)) * rw
        y_orig = ymin2 + (y_roi / (cfg.ROI_IMG - 1)) * rh

        if cfg.USE_DARK_REFINE:
            img_path = find_image_path(cfg.TRAIN_DIR, img_id)
            bgr = cv2.imread(img_path)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            x_orig, y_orig = refine_with_darkest_point(rgb, x_orig, y_orig, radius=cfg.DARK_RADIUS)

        x_gt, y_gt = gt[img_id]
        mse = mse_xy((x_orig, y_orig), (x_gt, y_gt))
        total += mse

        if cfg.DEBUG and epoch <= cfg.DEBUG_EPOCHS and i < cfg.DEBUG_VAL_SAMPLES:
            print(f"  反变换到原图: x_orig={x_orig:.2f}, y_orig={y_orig:.2f}")
            print(f"  GT坐标: x_gt={x_gt:.2f}, y_gt={y_gt:.2f}")
            print(f"  单个样本MSE: {mse:.2f}")
            print(f"  误差: dx={abs(x_orig-x_gt):.2f}, dy={abs(y_orig-y_gt):.2f}\n")

    return total / max(len(ds), 1)


def train_one_fold(cfg, fold, tr_ids, va_ids, gt, bbox_dict):
    device = cfg.DEVICE
    Lx = cfg.ROI_IMG * cfg.SIMCC_SPLIT_RATIO
    Ly = cfg.ROI_IMG * cfg.SIMCC_SPLIT_RATIO

    model = EffSimCC(
        cfg.BACKBONE, Lx, Ly,
        dropout=cfg.DROPOUT,
        pretrained=True,
        init_logit_scale=cfg.INIT_LOGIT_SCALE
    ).to(device)

    tr_ds = ROISimCCDataset(cfg, tr_ids, gt, cfg.TRAIN_DIR, bbox_dict, is_train=True, epoch=0)
    tr_loader = DataLoader(
        tr_ds, batch_size=cfg.BATCH_SIZE, shuffle=True,
        num_workers=cfg.NUM_WORKERS, pin_memory=True, drop_last=True
    )

    if cfg.DEBUG and cfg.NUM_WORKERS > 0:
        print("[INFO] DEBUG开启但NUM_WORKERS>0：Dataset内的逐样本DEBUG会被禁用（防止打烂tqdm）。"
              "若要看逐样本DEBUG，请将NUM_WORKERS=0。")

    opt = optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WD)
    sch = CosineAnnealingLR(opt, T_max=cfg.EPOCHS, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.AMP and device.startswith("cuda")))

    best = 1e18
    bad = 0
    ckpt_path = os.path.join(cfg.CKPT_DIR, f"stageB_simcc_fold{fold}.pth")

    for ep in range(1, cfg.EPOCHS + 1):
        model.train()
        tr_ds.epoch = ep
        running = 0.0

        pbar = tqdm(
            tr_loader,
            desc=f"[Fold {fold}] Ep {ep:03d}/{cfg.EPOCHS}",
            leave=False,
            mininterval=cfg.TQDM_MININTERVAL,
            dynamic_ncols=cfg.TQDM_DYNAMIC_NCOLS
        )

        for bi, batch in enumerate(pbar):
            img = batch["image"].to(device, non_blocking=True)
            tx = batch["tx"].to(device, non_blocking=True)
            ty = batch["ty"].to(device, non_blocking=True)
            xy = batch["xy"].to(device, non_blocking=True)   # [B,2] in [0,1]

            x_gt_roi = xy[:, 0] * (cfg.ROI_IMG - 1)
            y_gt_roi = xy[:, 1] * (cfg.ROI_IMG - 1)

            opt.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=(cfg.AMP and device.startswith("cuda"))):
                logx, logy = model(img)
                loss_kl = kl_div_loss(logx, tx) + kl_div_loss(logy, ty)

                x_roi_pred = simcc_expectation_to_roi_px(logx, cfg.ROI_IMG)
                y_roi_pred = simcc_expectation_to_roi_px(logy, cfg.ROI_IMG)
                loss_xy = nn.functional.smooth_l1_loss(x_roi_pred, x_gt_roi) + \
                          nn.functional.smooth_l1_loss(y_roi_pred, y_gt_roi)

                loss = cfg.W_KL * loss_kl + cfg.W_XY * loss_xy

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            running += float(loss.item())
            pbar.set_postfix(loss=float(loss.item()), kl=float(loss_kl.item()), xy=float(loss_xy.item()))

            # ✅ 关键：用tqdm.write，避免把进度条撕碎（且仅在DEBUG时输出）
            if cfg.DEBUG and ep <= cfg.DEBUG_TRAIN_BATCH0_EPOCHS and bi == 0:
                px0 = torch.softmax(logx[0], dim=0)
                py0 = torch.softmax(logy[0], dim=0)
                s = torch.exp(model.logit_scale).item()
                tqdm.write(
                    f"[TRAIN] Fold{fold} Ep{ep} Batch0: scale={s:.2f} | "
                    f"prob_x max={px0.max().item():.4f} at {px0.argmax().item()}, "
                    f"prob_y max={py0.max().item():.4f} at {py0.argmax().item()}"
                )

        sch.step()

        val_mse = eval_fold(cfg, model, va_ids, gt, bbox_dict, epoch=ep)
        print(f"[Fold {fold}] Epoch {ep:03d} | TrainLoss {running/len(tr_loader):.4f} | ValMSE {val_mse:.2f}")

        if val_mse < best:
            best = val_mse
            bad = 0
            torch.save({"model": model.state_dict()}, ckpt_path)
            print(f"  ✓ Save best: {best:.2f}")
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
def stageB_predict_one(cfg, model, roi_rgb, flip=False):
    rr = cv2.resize(roi_rgb, (cfg.ROI_IMG, cfg.ROI_IMG), interpolation=cv2.INTER_LINEAR)
    if flip:
        rr = cv2.flip(rr, 1)
    x = torch.from_numpy(normalize_rgb(rr)).float().unsqueeze(0).to(cfg.DEVICE)
    logx, logy = model(x)
    x_roi = simcc_expectation_to_roi_px(logx, cfg.ROI_IMG)[0].item()
    y_roi = simcc_expectation_to_roi_px(logy, cfg.ROI_IMG)[0].item()
    if flip:
        x_roi = (cfg.ROI_IMG - 1) - x_roi
    return x_roi, y_roi


@torch.no_grad()
def predict_one(cfg, stageA_models, stageB_models, bbox_dict_test, img_id):
    img_path = find_image_path(cfg.TEST_DIR, img_id)
    bgr = cv2.imread(img_path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    H0, W0 = rgb.shape[:2]

    bbox = bbox_dict_test.get(img_id, [0.0, 0.0, W0 - 1, H0 - 1])
    xmin, ymin, xmax, ymax = bbox
    cx, cy, bw, bh = bbox_to_cxcywh([xmin, ymin, xmax, ymax])

    # 推理用更小 margin
    bw2 = bw * (1.0 + cfg.ROI_MARGIN_TEST)
    bh2 = bh * (1.0 + cfg.ROI_MARGIN_TEST)
    xmin2, ymin2, xmax2, ymax2 = cxcywh_to_xyxy(cx, cy, bw2, bh2)
    xmin2, ymin2, xmax2, ymax2 = clip_xyxy(xmin2, ymin2, xmax2, ymax2, W0, H0)

    roi = rgb[int(ymin2):int(ymax2), int(xmin2):int(xmax2)]
    if roi.size == 0:
        roi = rgb.copy()
        xmin2, ymin2, xmax2, ymax2 = 0.0, 0.0, float(W0 - 1), float(H0 - 1)

    xs, ys = [], []
    for m in stageB_models:
        x0, y0 = stageB_predict_one(cfg, m, roi, flip=False)
        if cfg.USE_TTA:
            x1, y1 = stageB_predict_one(cfg, m, roi, flip=True)
            x0 = 0.5 * (x0 + x1)
            y0 = 0.5 * (y0 + y1)
        xs.append(x0)
        ys.append(y0)

    x_roi = float(np.mean(xs))
    y_roi = float(np.mean(ys))

    rw = (xmax2 - xmin2)
    rh = (ymax2 - ymin2)
    x_orig = float(xmin2 + (x_roi / (cfg.ROI_IMG - 1)) * rw)
    y_orig = float(ymin2 + (y_roi / (cfg.ROI_IMG - 1)) * rh)

    if cfg.USE_DARK_REFINE:
        x_orig, y_orig = refine_with_darkest_point(rgb, x_orig, y_orig, radius=cfg.DARK_RADIUS)

    x_orig = float(np.clip(x_orig, 0, W0))
    y_orig = float(np.clip(y_orig, 0, H0))
    return x_orig, y_orig


def generate_submission(cfg, stageA_models, stageB_ckpts):
    Lx = cfg.ROI_IMG * cfg.SIMCC_SPLIT_RATIO
    Ly = cfg.ROI_IMG * cfg.SIMCC_SPLIT_RATIO

    stageB_models = []
    for p in stageB_ckpts:
        ck = torch.load(p, map_location=cfg.DEVICE)
        m = EffSimCC(
            cfg.BACKBONE, Lx, Ly,
            dropout=cfg.DROPOUT,
            pretrained=False,
            init_logit_scale=cfg.INIT_LOGIT_SCALE
        ).to(cfg.DEVICE)
        m.load_state_dict(ck["model"])
        m.eval()
        stageB_models.append(m)

    test_ids = list_image_ids(cfg.TEST_DIR)
    bbox_dict_test = precompute_stageA_bboxes(cfg, test_ids, cfg.TEST_DIR, stageA_models)

    rows = []
    for img_id in tqdm(test_ids, desc="Infer", dynamic_ncols=cfg.TQDM_DYNAMIC_NCOLS):
        x, y = predict_one(cfg, stageA_models, stageB_models, bbox_dict_test, img_id)
        img_id_int = int(img_id)
        rows.append({"ImageID": f"{img_id_int}_Fovea_X", "value": x})
        rows.append({"ImageID": f"{img_id_int}_Fovea_Y", "value": y})

    df = pd.DataFrame(rows)
    df.to_csv(cfg.SUBMISSION_PATH, index=False)
    print(f"✓ saved submission: {cfg.SUBMISSION_PATH}")


# =========================================================
# Main
# =========================================================
def load_stageA_models(cfg):
    stageA_paths = [p for p in cfg.STAGEA_CKPTS if os.path.exists(p)]
    assert len(stageA_paths) > 0, "没找到 StageA ckpt，请在 Config.STAGEA_CKPTS 里填对路径"

    ms = []
    for p in stageA_paths:
        ck = torch.load(p, map_location=cfg.DEVICE)
        m = ResNet18BBoxReg(pretrained=False).to(cfg.DEVICE)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        m.load_state_dict(sd, strict=True)
        m.eval()
        ms.append(m)
    return ms


def main():
    cfg = Config()
    seed_everything(cfg.SEED)

    print("=" * 78)
    print("Two-Stage: StageA fixed (bbox) + StageB SimCC (learnable-scale + GN + small-aux)")
    print("Device:", cfg.DEVICE)
    print(f"ROI={cfg.ROI_IMG}, split_ratio={cfg.SIMCC_SPLIT_RATIO}, bins={cfg.ROI_IMG*cfg.SIMCC_SPLIT_RATIO}")
    print(f"SigmaPix={cfg.LABEL_SIGMA_PX}, W_XY={cfg.W_XY}, ROI_MARGIN_TEST={cfg.ROI_MARGIN_TEST}")
    print(f"Backbone={cfg.BACKBONE}, folds={cfg.FOLDS}, topK={cfg.TOPK}, AMP={cfg.AMP}")
    print(f"DEBUG={cfg.DEBUG} (想看DEBUG：设True，并建议NUM_WORKERS=0)")
    print("=" * 78)

    gt = load_gt_dict(cfg.GT_CSV)
    train_ids = list_image_ids(cfg.TRAIN_DIR)

    stageA_models = load_stageA_models(cfg)

    bbox_dict_train = precompute_stageA_bboxes(cfg, train_ids, cfg.TRAIN_DIR, stageA_models)

    kf = KFold(n_splits=cfg.FOLDS, shuffle=True, random_state=cfg.SEED)
    ckpts = []
    scores = []

    for fold, (tr_idx, va_idx) in enumerate(kf.split(train_ids), start=1):
        tr_ids = [train_ids[i] for i in tr_idx]
        va_ids = [train_ids[i] for i in va_idx]
        ckpt, score = train_one_fold(cfg, fold, tr_ids, va_ids, gt, bbox_dict_train)
        ckpts.append((ckpt, score))
        scores.append(score)

    ckpts = sorted(ckpts, key=lambda x: x[1])
    use_paths = [p for p, _ in ckpts[:cfg.TOPK]]
    print("Fold scores:", scores)
    print("Use StageB ckpts:", use_paths)

    generate_submission(cfg, stageA_models, use_paths)

    print("=" * 78)
    print("Done.")
    print("=" * 78)


if __name__ == "__main__":
    main()