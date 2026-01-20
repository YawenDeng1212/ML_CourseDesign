"""
v8.3: 基于 v8.2 的优化版本
主要改进:
1. 训练轮数: 80 -> 120 (更充分训练)
2. Sigma curriculum: start=2.0->1.5, end=1.0->0.7, decay=20->40 (更精细的渐进式训练)
3. Multi-margin测试: 3个margin -> 5个margin (更全面的ROI覆盖)
4. Loss权重: W_XY=0.01->0.05 (加强坐标回归约束)
5. 训练抖动参数调整: 更保守的jitter防止过度随机化
6. (可选) Backbone升级到b3, ROI分辨率提升到640 (需要GPU显存)
"""

import os
import random
import warnings
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader
from torch.utils.data import get_worker_info
from sklearn.model_selection import KFold
from torchvision import models
from tqdm import tqdm

warnings.filterwarnings("ignore")


# =========================================================
# Config
# =========================================================
class Config:
    # ==================== 路径 ====================
    TRAIN_DIR = r"/kaggle/input/task-4/detection/train"
    TEST_DIR = r"/kaggle/input/task-4/detection/test"
    GT_CSV = r"/kaggle/input/task-4/detection/fovea_localization_train_GT.csv"
    OUTPUT_DIR = r"/kaggle/working/"
    
    # ==================== 训练超参 ====================
    SEED = 42
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    FOLDS = 5
    TOPK = 4  # 取最优的2个fold模型做ensemble
    
    # ✅ 改进1: 训练轮数 80 -> 120
    EPOCHS = 130
    BATCH_SIZE = 4
    LR = 2e-4
    WD = 1e-4
    AMP = True  # 混合精度训练
    NUM_WORKERS = 2
    
    PATIENCE = 999  # 不启用early stop，训练到底
    
    # ==================== StageA (bbox预测) ====================
    STAGEA_IMG = 512
    STAGEA_CKPTS = [
        r"/kaggle/input/task4-1-models-a/checkpoints-A/stageA_best_fold1.pth",
        r"/kaggle/input/task4-1-models-a/checkpoints-A/stageA_best_fold2.pth",
        r"/kaggle/input/task4-1-models-a/checkpoints-A/stageA_best_fold3.pth",
        r"/kaggle/input/task4-1-models-a/checkpoints-A/stageA_best_fold4.pth",
        r"/kaggle/input/task4-1-models-a/checkpoints-A/stageA_best_fold5.pth",
    ]
    
    # ==================== StageB (SimCC坐标回归) ====================
    # ✅ 改进6: 可选升级 - 更大backbone和ROI分辨率 (需要GPU显存)
    # 保守配置 (显存不足时使用):
    BACKBONE = "b2"        # efficientnet-b2
    ROI_IMG = 512          # ROI裁剪后resize尺寸
    
    # 激进配置 (显存充足时取消注释):
    # BACKBONE = "b3"        # efficientnet-b3 (更强表征能力)
    # ROI_IMG = 640          # 更高分辨率 (保留更多细节)
    # BATCH_SIZE = 3         # 需要相应减小batch size
    
    SIMCC_SPLIT_RATIO = 2  # SimCC bins = ROI_IMG * SPLIT_RATIO (b2:1024, b3:1280)
    DROPOUT = 0.2
    INIT_LOGIT_SCALE = 8.0  # 用于logit缩放的初始值
    
    # ==================== ROI抽取策略 ====================
    ROI_MARGIN = 0.65  # 训练时bbox扩边倍数
    
    # ✅ 改进3: Multi-margin测试 3个 -> 5个 (更全面覆盖)
    ROI_MARGIN_TEST_LIST = [0.35, 0.45, 0.55, 0.65, 0.75]
    ROI_MARGIN_TEST_WEIGHTS = [0.1, 0.2, 0.4, 0.2, 0.1]  # 中心margin权重更高
    
    # ✅ 改进5: 训练抖动参数调整 (更保守，防止过度随机化)
    JITTER_SHIFT = 0.03    # 中心点随机偏移比例 (原0.04->0.03)
    JITTER_SCALE = 0.04    # bbox尺寸随机缩放比例 (原0.06->0.04)
    JITTER_MARGIN = (0.65, 0.95)  # margin随机范围 (原0.60-1.00 -> 0.65-0.95)
    
    # ==================== SimCC Sigma Curriculum ====================
    # ✅ 改进2: 更精细的sigma渐进式训练
    SIGMA_START_PX = 1.3   # 起始sigma(ROI像素) (原2.0->1.5)
    SIGMA_END_PX = 0.6     # 终止sigma(ROI像素) (原1.0->0.7)
    SIGMA_DECAY_EPOCHS = 40  # sigma衰减周期 (原20->40, 更平缓的过渡)
    
    def sigma_px_at_epoch(self, ep: int) -> float:
        """线性衰减: ep=1时=SIGMA_START_PX, ep>=SIGMA_DECAY_EPOCHS时=SIGMA_END_PX"""
        if ep <= 0:
            return float(self.SIGMA_START_PX)
        if ep >= self.SIGMA_DECAY_EPOCHS:
            return float(self.SIGMA_END_PX)
        alpha = (ep - 1) / max(self.SIGMA_DECAY_EPOCHS - 1, 1)
        return float(self.SIGMA_START_PX + alpha * (self.SIGMA_END_PX - self.SIGMA_START_PX))
    
    # ==================== 损失函数权重 ====================
    W_KL = 1.0    # KL散度损失 (SimCC主损失)
    # ✅ 改进4: 辅助坐标回归权重 0.01 -> 0.05 (加强回归约束)
    W_XY = 0.05
    
    # ==================== EMA (指数移动平均) ====================
    USE_EMA = True
    EMA_DECAY = 0.999
    USE_EMA_EVAL = True   # 验证时用EMA权重
    USE_EMA_INFER = True  # 推理时用EMA权重
    SAVE_EMA_IN_CKPT = True
    
    # ==================== 数据增强 ====================
    AUG_HFLIP_P = 0.5
    AUG_ROT_P = 0.3
    AUG_ROT_DEG = 8
    AUG_BC_P = 0.3  # 亮度对比度
    
    # ==================== 推理增强 ====================
    USE_TTA = True  # Test-Time Augmentation (水平翻转)
    USE_DARK_REFINE = True  # 在预测点附近搜索最暗点
    DARK_RADIUS = 18
    
    # ==================== SimCC peak-window expectation ====================
    USE_PEAK_WINDOW_IN_EVAL_INFER = True
    PEAK_WINDOW_BINS = 12  # peak附近±12个bins做期望计算
    
    # ==================== 输出 ====================
    @property
    def CKPT_DIR(self):
        d = os.path.join(self.OUTPUT_DIR, "checkpoints")
        os.makedirs(d, exist_ok=True)
        return d
    
    @property
    def SUBMISSION_PATH(self):
        return os.path.join(self.OUTPUT_DIR, "submission_v8.3.csv")
    
    # ==================== DEBUG ====================
    DEBUG = False  # 开启后会在训练/验证时打印逐样本详细信息
    DEBUG_EPOCHS = 2  # 前N个epoch打印DEBUG信息
    DEBUG_SAMPLES = 3  # 每个epoch打印前N个训练样本
    DEBUG_VAL_SAMPLES = 3  # 每次验证打印前N个验证样本
    DEBUG_TRAIN_BATCH0_EPOCHS = 3  # 前N个epoch打印训练第一个batch的概率分布信息
    
    # ==================== tqdm 显示 ====================
    TQDM_DYNAMIC_NCOLS = False
    TQDM_MININTERVAL = 0.5


# =========================================================
# Utils
# =========================================================
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def list_image_ids(folder):
    ids = []
    if os.path.exists(folder):
        for f in os.listdir(folder):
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
# EMA helper
# =========================================================
class ModelEMA:
    """Exponential Moving Average of model weights."""
    def __init__(self, model: nn.Module, decay: float = 0.999, device: str = None):
        self.decay = float(decay)
        self.ema = self._clone_model(model)
        self.ema.eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        if device is not None:
            self.ema.to(device)

    @staticmethod
    def _clone_model(model: nn.Module) -> nn.Module:
        import copy
        m = copy.deepcopy(model)
        return m

    @torch.no_grad()
    def update(self, model: nn.Module):
        d = self.decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if k in msd:
                nv = msd[k].detach()
                if v.dtype.is_floating_point:
                    v.mul_(d).add_(nv, alpha=(1.0 - d))
                else:
                    v.copy_(nv)

    def state_dict(self):
        return self.ema.state_dict()

    def load_state_dict(self, sd):
        self.ema.load_state_dict(sd, strict=True)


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
# ROI helpers (for eval/infer multi-margin)
# =========================================================
def crop_roi_from_bbox(cfg, rgb, bbox, margin):
    H0, W0 = rgb.shape[:2]
    xmin, ymin, xmax, ymax = bbox
    cx, cy, bw, bh = bbox_to_cxcywh([xmin, ymin, xmax, ymax])

    bw2 = bw * (1.0 + float(margin))
    bh2 = bh * (1.0 + float(margin))
    xmin2, ymin2, xmax2, ymax2 = cxcywh_to_xyxy(cx, cy, bw2, bh2)
    xmin2, ymin2, xmax2, ymax2 = clip_xyxy(xmin2, ymin2, xmax2, ymax2, W0, H0)

    roi = rgb[int(ymin2):int(ymax2), int(xmin2):int(xmax2)]
    if roi.size == 0:
        roi = rgb.copy()
        xmin2, ymin2, xmax2, ymax2 = 0.0, 0.0, float(W0 - 1), float(H0 - 1)

    meta = (xmin2, ymin2, xmax2, ymax2, W0, H0)
    return roi, meta


# =========================================================
# Dataset: ROI crop + SimCC label (sigma curriculum)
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

        self._update_sigma_bins()

    def _update_sigma_bins(self):
        cfg = self.cfg
        sigma_px = cfg.sigma_px_at_epoch(self.epoch) if self.is_train else float(cfg.SIGMA_END_PX)
        # sigma_pix(ROI像素) -> sigma_bins(分箱)
        self.sigma_x = float(sigma_px * (self.Lx - 1) / (cfg.ROI_IMG - 1))
        self.sigma_y = float(sigma_px * (self.Ly - 1) / (cfg.ROI_IMG - 1))

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)
        self._update_sigma_bins()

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

        wi = get_worker_info()
        if (
            cfg.DEBUG
            and (wi is None)
            and (self.epoch <= cfg.DEBUG_EPOCHS)
            and (idx < cfg.DEBUG_SAMPLES)
        ):
            print(f"[DEBUG Ep{self.epoch} Sample{idx}] img_id={img_id}")
            print(f"  sigma_px={cfg.sigma_px_at_epoch(self.epoch):.3f} | sigma_bins=({self.sigma_x:.2f},{self.sigma_y:.2f})")
            print(f"  原图尺寸: W={W0}, H={H0}")
            print(f"  GT坐标(原图): x={x_gt:.1f}, y={y_gt:.1f}")
            print(f"  ROI: ({xmin2:.1f},{ymin2:.1f}) -> ({xmax2:.1f},{ymax2:.1f}) | 宽={rw:.1f}, 高={rh:.1f}")
            print(f"  GT映射到ROI: x_in={x_in:.1f}, y_in={y_in:.1f} (ROI_IMG={cfg.ROI_IMG})")
            print(f"  SimCC mu: mu_x={mu_x:.2f}, mu_y={mu_y:.2f} (Lx={self.Lx}, Ly={self.Ly})")
            print(f"  tx peak: {tx.max():.4f} at {tx.argmax()}, ty peak: {ty.max():.4f} at {ty.argmax()}")
            print()

        return {"image": img_t, "tx": tx_t, "ty": ty_t, "xy": xy, "img_id": img_id}


# =========================================================
# Model: EfficientNet + SimCC head
# =========================================================
class SimCCHead(nn.Module):
    def __init__(self, in_ch, Lx, Ly, dropout=0.2, grid=8, hidden=1024):
        super().__init__()
        self.grid = grid
        self.reduce = nn.Sequential(
            nn.Conv2d(in_ch, 256, kernel_size=1, bias=False),
            nn.GroupNorm(32, 256),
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

        self.logit_scale = nn.Parameter(torch.log(torch.tensor(float(init_logit_scale))))

    def forward(self, x):
        feat = self.encoder(x)
        logx, logy = self.head(feat)
        s = torch.exp(self.logit_scale).clamp(1.0, 30.0)
        return logx * s, logy * s


def simcc_expectation_to_roi_px(logit, roi_img: int):
    """可反传：训练里用于aux回归"""
    prob = torch.softmax(logit, dim=1)
    idx = torch.arange(prob.shape[1], device=prob.device, dtype=prob.dtype)
    exp_bins = (prob * idx).sum(dim=1)
    L = prob.shape[1]
    return exp_bins * (roi_img - 1) / (L - 1)


@torch.no_grad()
def simcc_peak_window_expectation_to_roi_px(logit, roi_img: int, win: int = 12):
    """
    不可反传（用argmax）：仅用于 eval / infer
    避免全局期望被平坦尾部拖偏
    """
    prob = torch.softmax(logit, dim=1)  # [B,L]
    L = prob.shape[1]
    peak = torch.argmax(prob, dim=1)    # [B]
    idx_all = torch.arange(L, device=prob.device, dtype=prob.dtype)

    outs = []
    for b in range(prob.shape[0]):
        p = prob[b]
        pk = int(peak[b].item())
        s = max(0, pk - win)
        e = min(L, pk + win + 1)
        ps = p[s:e]
        ps = ps / (ps.sum() + 1e-9)
        idx = idx_all[s:e]
        exp_bins = (ps * idx).sum()
        outs.append(exp_bins)

    exp_bins = torch.stack(outs, dim=0)  # [B]
    return exp_bins * (roi_img - 1) / (L - 1)


# =========================================================
# Train / Eval
# =========================================================
def kl_div_loss(logit, target):
    logp = torch.log_softmax(logit, dim=1)
    return nn.functional.kl_div(logp, target, reduction="batchmean")


@torch.no_grad()
def stageB_predict_one(cfg, model, roi_rgb, flip=False):
    rr = cv2.resize(roi_rgb, (cfg.ROI_IMG, cfg.ROI_IMG), interpolation=cv2.INTER_LINEAR)
    if flip:
        rr = cv2.flip(rr, 1)
    x = torch.from_numpy(normalize_rgb(rr)).float().unsqueeze(0).to(cfg.DEVICE)
    logx, logy = model(x)

    if cfg.USE_PEAK_WINDOW_IN_EVAL_INFER:
        x_roi = simcc_peak_window_expectation_to_roi_px(logx, cfg.ROI_IMG, win=cfg.PEAK_WINDOW_BINS)[0].item()
        y_roi = simcc_peak_window_expectation_to_roi_px(logy, cfg.ROI_IMG, win=cfg.PEAK_WINDOW_BINS)[0].item()
    else:
        x_roi = simcc_expectation_to_roi_px(logx, cfg.ROI_IMG)[0].item()
        y_roi = simcc_expectation_to_roi_px(logy, cfg.ROI_IMG)[0].item()

    if flip:
        x_roi = (cfg.ROI_IMG - 1) - x_roi
    return float(x_roi), float(y_roi)


@torch.no_grad()
def eval_fold(cfg, model, ids, gt, bbox_dict, fold=0, epoch=0):
    """
    ✅ 验证尽量模拟LB推理：多margin + TTA + peak-window + dark refine
    """
    model.eval()
    total = 0.0

    margins = cfg.ROI_MARGIN_TEST_LIST if (cfg.ROI_MARGIN_TEST_LIST and len(cfg.ROI_MARGIN_TEST_LIST) > 0) else [cfg.ROI_MARGIN_TEST]
    weights = cfg.ROI_MARGIN_TEST_WEIGHTS
    if weights is None or len(weights) != len(margins):
        weights = [1.0 / len(margins)] * len(margins)
    ws = np.array(weights, dtype=np.float32)
    ws = ws / (ws.sum() + 1e-9)

    for i, img_id in enumerate(ids):
        img_path = find_image_path(cfg.TRAIN_DIR, img_id)
        bgr = cv2.imread(img_path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        H0, W0 = rgb.shape[:2]

        bbox = bbox_dict.get(img_id, [0.0, 0.0, W0 - 1, H0 - 1])

        xs, ys = [], []
        for mi, mrg in enumerate(margins):
            roi, meta = crop_roi_from_bbox(cfg, rgb, bbox, margin=mrg)
            # 多模型时外面会ensemble，这里只管单模型
            x0, y0 = stageB_predict_one(cfg, model, roi, flip=False)
            if cfg.USE_TTA:
                x1, y1 = stageB_predict_one(cfg, model, roi, flip=True)
                x0 = 0.5 * (x0 + x1)
                y0 = 0.5 * (y0 + y1)

            xmin2, ymin2, xmax2, ymax2, W0_, H0_ = meta
            rw = (xmax2 - xmin2)
            rh = (ymax2 - ymin2)
            x_orig = float(xmin2 + (x0 / (cfg.ROI_IMG - 1)) * rw)
            y_orig = float(ymin2 + (y0 / (cfg.ROI_IMG - 1)) * rh)
            xs.append(x_orig)
            ys.append(y_orig)

        x_orig = float(np.sum(ws * np.array(xs)))
        y_orig = float(np.sum(ws * np.array(ys)))

        if cfg.USE_DARK_REFINE:
            x_orig, y_orig = refine_with_darkest_point(rgb, x_orig, y_orig, radius=cfg.DARK_RADIUS)

        x_orig = float(np.clip(x_orig, 0, W0))
        y_orig = float(np.clip(y_orig, 0, H0))

        x_gt, y_gt = gt[img_id]
        mse = mse_xy((x_orig, y_orig), (x_gt, y_gt))
        total += mse

        if cfg.DEBUG and epoch <= cfg.DEBUG_EPOCHS and i < cfg.DEBUG_VAL_SAMPLES:
            print(f"[VAL Fold{fold} Ep{epoch} #{i}] img_id={img_id} mse={mse:.2f} | pred=({x_orig:.1f},{y_orig:.1f}) gt=({x_gt:.1f},{y_gt:.1f})")

    return total / max(len(ids), 1)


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

    ema = None
    if cfg.USE_EMA:
        ema = ModelEMA(model, decay=cfg.EMA_DECAY, device=device)

    tr_ds = ROISimCCDataset(cfg, tr_ids, gt, cfg.TRAIN_DIR, bbox_dict, is_train=True, epoch=0)
    tr_loader = DataLoader(
        tr_ds, batch_size=cfg.BATCH_SIZE, shuffle=True,
        num_workers=cfg.NUM_WORKERS, pin_memory=True, drop_last=True
    )

    if cfg.DEBUG and cfg.NUM_WORKERS > 0:
        print("[INFO] DEBUG开启但NUM_WORKERS>0：Dataset内逐样本DEBUG会被禁用（防止打烂tqdm）。想看逐样本DEBUG请将NUM_WORKERS=0。")

    opt = optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WD)
    sch = CosineAnnealingLR(opt, T_max=cfg.EPOCHS, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.AMP and device.startswith("cuda")))

    best = 1e18
    bad = 0
    ckpt_path = os.path.join(cfg.CKPT_DIR, f"stageB_simcc_fold{fold}.pth")

    for ep in range(1, cfg.EPOCHS + 1):
        model.train()
        tr_ds.set_epoch(ep)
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

                # 训练aux必须可反传：用全局expectation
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

            if ema is not None:
                ema.update(model)

            running += float(loss.item())
            pbar.set_postfix(loss=float(loss.item()), kl=float(loss_kl.item()), xy=float(loss_xy.item()),
                             sigma=float(cfg.sigma_px_at_epoch(ep)))

            if cfg.DEBUG and ep <= cfg.DEBUG_TRAIN_BATCH0_EPOCHS and bi == 0:
                px0 = torch.softmax(logx[0], dim=0)
                py0 = torch.softmax(logy[0], dim=0)
                s = torch.exp(model.logit_scale).item()
                tqdm.write(
                    f"[TRAIN] Fold{fold} Ep{ep} Batch0: scale={s:.2f} | "
                    f"prob_x max={px0.max().item():.4f} at {px0.argmax().item()} | "
                    f"prob_y max={py0.max().item():.4f} at {py0.argmax().item()} | "
                    f"sigma_px={cfg.sigma_px_at_epoch(ep):.3f}"
                )

        sch.step()

        eval_model = model
        if cfg.USE_EMA_EVAL and ema is not None:
            eval_model = ema.ema

        val_mse = eval_fold(cfg, eval_model, va_ids, gt, bbox_dict, fold=fold, epoch=ep)
        print(f"[Fold {fold}] Epoch {ep:03d} | TrainLoss {running/len(tr_loader):.4f} | ValMSE {val_mse:.2f}")

        if val_mse < best:
            best = val_mse
            bad = 0
            ck = {"model": model.state_dict()}
            if cfg.SAVE_EMA_IN_CKPT and ema is not None:
                ck["ema"] = ema.state_dict()
            torch.save(ck, ckpt_path)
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
def predict_one(cfg, stageA_models, stageB_models, bbox_dict_test, img_id):
    img_path = find_image_path(cfg.TEST_DIR, img_id)
    bgr = cv2.imread(img_path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    H0, W0 = rgb.shape[:2]

    bbox = bbox_dict_test.get(img_id, [0.0, 0.0, W0 - 1, H0 - 1])

    margins = cfg.ROI_MARGIN_TEST_LIST if (cfg.ROI_MARGIN_TEST_LIST and len(cfg.ROI_MARGIN_TEST_LIST) > 0) else [cfg.ROI_MARGIN_TEST]
    weights = cfg.ROI_MARGIN_TEST_WEIGHTS
    if weights is None or len(weights) != len(margins):
        weights = [1.0 / len(margins)] * len(margins)
    ws = np.array(weights, dtype=np.float32)
    ws = ws / (ws.sum() + 1e-9)

    # 每个margin得到一个(x_orig,y_orig)，最后加权平均
    xs_m, ys_m = [], []

    for mrg in margins:
        roi, meta = crop_roi_from_bbox(cfg, rgb, bbox, margin=mrg)

        xs, ys = [], []
        for m in stageB_models:
            x0, y0 = stageB_predict_one(cfg, m, roi, flip=False)
            if cfg.USE_TTA:
                x1, y1 = stageB_predict_one(cfg, m, roi, flip=True)
                x0 = 0.5 * (x0 + x1)
                y0 = 0.5 * (y0 + y1)
            xs.append(x0); ys.append(y0)

        x_roi = float(np.mean(xs))
        y_roi = float(np.mean(ys))

        xmin2, ymin2, xmax2, ymax2, W0_, H0_ = meta
        rw = (xmax2 - xmin2)
        rh = (ymax2 - ymin2)
        x_orig = float(xmin2 + (x_roi / (cfg.ROI_IMG - 1)) * rw)
        y_orig = float(ymin2 + (y_roi / (cfg.ROI_IMG - 1)) * rh)

        xs_m.append(x_orig)
        ys_m.append(y_orig)

    x_orig = float(np.sum(ws * np.array(xs_m)))
    y_orig = float(np.sum(ws * np.array(ys_m)))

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

        # ✅ 推理优先用EMA权重
        if cfg.USE_EMA_INFER and isinstance(ck, dict) and ("ema" in ck):
            m.load_state_dict(ck["ema"], strict=True)
        else:
            m.load_state_dict(ck["model"] if isinstance(ck, dict) else ck, strict=True)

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
    print("v8.3: 优化版 Two-Stage SimCC (Extended Training + Fine Sigma + Multi-Margin++)")
    print("Device:", cfg.DEVICE)
    print(f"ROI={cfg.ROI_IMG}, split_ratio={cfg.SIMCC_SPLIT_RATIO}, bins={cfg.ROI_IMG*cfg.SIMCC_SPLIT_RATIO}")
    print(f"✅ EPOCHS: 80 -> {cfg.EPOCHS} (更充分训练)")
    print(f"✅ Sigma(px): {cfg.SIGMA_START_PX} -> {cfg.SIGMA_END_PX} in {cfg.SIGMA_DECAY_EPOCHS} epochs (更精细渐进)")
    print(f"✅ Multi-margin: {len(cfg.ROI_MARGIN_TEST_LIST)} margins with weights {cfg.ROI_MARGIN_TEST_WEIGHTS}")
    print(f"✅ Loss weight: W_XY = {cfg.W_XY} (加强坐标回归约束)")
    print(f"✅ Jitter: shift={cfg.JITTER_SHIFT}, scale={cfg.JITTER_SCALE}, margin={cfg.JITTER_MARGIN} (更保守)")
    print(f"Backbone={cfg.BACKBONE}, folds={cfg.FOLDS}, topK={cfg.TOPK}, AMP={cfg.AMP}")
    print(f"EMA={cfg.USE_EMA} decay={cfg.EMA_DECAY} | peak-window={cfg.USE_PEAK_WINDOW_IN_EVAL_INFER} win={cfg.PEAK_WINDOW_BINS}")
    print(f"DEBUG={cfg.DEBUG} (想看逐样本DEBUG：设True，并建议NUM_WORKERS=0)")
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