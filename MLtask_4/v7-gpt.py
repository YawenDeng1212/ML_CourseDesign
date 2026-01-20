"""
Task4 Fovea Localization - BEST ROI Two-Stage (vFinal)
StageA: ResNet18 bbox reg (cx,cy,bw,bh) on pad-square image
StageB: EfficientNetV2-S xy reg inside ROI (multi-scale ROI + TTA + gated darkest refine)

你当前线上 test MSE≈46，下一步“更稳更好”的关键是：
1) StageB 推理做多尺度 ROI 融合（几乎白嫖、对40张test很划算）
2) Darkest refine 只在“确实可信”时触发（避免吸到血管/噪声暗点导致掉分）
3) StageB 训练增加 ROI jitter（位置/尺度微扰），增强泛化到 test 的能力

说明：
- 默认 3 折 + topK=3，4050 本地可接受；想更极限可改 5 折（更慢）
- StageB 用 EfficientNetV2-S：小样本更强、推理仍很快
- 保留 XML 先验 prior，StageA 预测不稳时 fallback

直接复制运行即可。
"""

import os
import cv2
import math
import random
import warnings
import numpy as np
import pandas as pd
from tqdm import tqdm
import xml.etree.ElementTree as ET

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.model_selection import KFold

import torchvision.models as tvm

warnings.filterwarnings("ignore")


# =========================
# Config
# =========================
class Config:
    # ---- paths ----
    DATA_ROOT = r"e:\MLtask_4\detection"  # <<< 改这里（包含 train/test/train_location）
    TRAIN_DIR = os.path.join(DATA_ROOT, "train")
    TEST_DIR = os.path.join(DATA_ROOT, "test")
    LOC_DIR = os.path.join(DATA_ROOT, "train_location")
    GT_CSV = os.path.join(DATA_ROOT, "fovea_localization_train_GT.csv")

    OUT_DIR = r"e:\MLtask_4\output_push25_dsnt"  # <<< 改这里
    CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
    SUBMISSION_PATH = os.path.join(OUT_DIR, "submission.csv")

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SEED = 42

    # ---- CV ----
    KFOLD_SPLITS = 3          # 3折更快；想更极限改5
    ENSEMBLE_TOPK = 3         # 用最好的K个fold模型做集成
    WEIGHTED_ENSEMBLE = True  # 按fold val分数加权（更稳）

    # ---- Stage A (bbox reg) ----
    DET_IMG = 512
    DET_EPOCHS = 60
    DET_BS = 8
    DET_LR = 2e-4
    DET_WD = 1e-4
    DET_PATIENCE = 12

    # ---- Stage B (fovea reg in ROI) ----
    ROI_IMG = 384
    ROI_MARGIN = 0.25         # 基础外扩比例（0.20~0.35都行）
    LOC_EPOCHS = 120
    LOC_BS = 8
    LOC_LR = 2e-4
    LOC_WD = 1e-4
    LOC_PATIENCE = 18

    # ---- StageB: ROI jitter (训练时随机抖动，提高泛化) ----
    ROI_JITTER_SHIFT = 0.06   # 以 ROI 宽高为尺度的随机平移比例（0.03~0.08）
    ROI_JITTER_SCALE = 0.10   # ROI 尺度随机缩放（0.05~0.15）
    ROI_JITTER_P = 0.80

    # ---- augmentation (轻量，稳) ----
    AUG_HFLIP = 0.5
    AUG_ROT = 0.12
    AUG_ROT_DEG = 7
    AUG_BC = 0.15

    # ---- TTA ----
    USE_TTA = True

    # ---- Multi-scale ROI inference (强烈建议开，几乎白嫖) ----
    USE_MULTI_SCALE_ROI = True
    ROI_SCALES = (0.90, 1.00, 1.10)  # 围绕 bbox 的不同尺度裁剪，再融合

    # ---- Darkest refine (门控：只在可信时触发，避免掉分) ----
    USE_DARKEST_REFINE = True
    REFINE_RADIUS = 18              # 搜索半径（像素，原图尺度）
    REFINE_MAX_SHIFT = 14           # refine 允许移动的最大距离（像素），超过则不改
    REFINE_MIN_IMPROVE = 6.0        # 预测点灰度 - 最暗点灰度 需 ≥ 该值才触发
    REFINE_BLUR = True              # 小窗口轻微高斯平滑，抑制噪声暗点

    # ---- speed ----
    NUM_WORKERS = 4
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
    for ext in [".jpg", ".png", ".JPG", ".PNG", ".jpeg", ".JPEG"]:
        p = os.path.join(folder, img_id + ext)
        if os.path.exists(p):
            return p
    return None


def normalize_rgb(img_rgb: np.ndarray):
    img = img_rgb.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    img = (img - mean) / std
    img = np.transpose(img, (2, 0, 1))  # CHW
    return img


def mse_xy(pred_xy, gt_xy):
    dx = pred_xy[0] - gt_xy[0]
    dy = pred_xy[1] - gt_xy[1]
    return (dx * dx + dy * dy) / 2.0


def pad_to_square(image_rgb):
    """Pad to square without cropping."""
    h, w = image_rgb.shape[:2]
    s = max(h, w)
    top = (s - h) // 2
    bottom = s - h - top
    left = (s - w) // 2
    right = s - w - left
    sq = cv2.copyMakeBorder(image_rgb, top, bottom, left, right, borderType=cv2.BORDER_REFLECT_101)
    return sq, (left, top, s, w, h)  # pad_left, pad_top, sq_size, orig_w, orig_h


def parse_xml_bbox(xml_path):
    """Return [xmin,ymin,xmax,ymax] in original image coords. If multiple objects, take union."""
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        bxs = []
        for obj in root.findall("object"):
            bb = obj.find("bndbox")
            if bb is None:
                continue
            xmin = float(bb.find("xmin").text)
            ymin = float(bb.find("ymin").text)
            xmax = float(bb.find("xmax").text)
            ymax = float(bb.find("ymax").text)
            bxs.append([xmin, ymin, xmax, ymax])
        if not bxs:
            return None
        bxs = np.array(bxs, dtype=np.float32)
        xmin, ymin = bxs[:, 0].min(), bxs[:, 1].min()
        xmax, ymax = bxs[:, 2].max(), bxs[:, 3].max()
        return [xmin, ymin, xmax, ymax]
    except:
        return None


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


def load_gt_dict(gt_csv_path: str):
    df = pd.read_csv(gt_csv_path)
    gt = {}
    for _, row in df.iterrows():
        img_id = f"{int(row['data']):04d}"
        gt[img_id] = (float(row["Fovea_X"]), float(row["Fovea_Y"]))
    return gt


def augment_light_xy(cfg, img, x, y):
    """Light aug with correct label transform for (x,y) in pixel space."""
    H, W = img.shape[:2]

    if random.random() < cfg.AUG_HFLIP:
        img = cv2.flip(img, 1)
        x = (W - 1) - x

    if random.random() < cfg.AUG_ROT:
        angle = random.uniform(-cfg.AUG_ROT_DEG, cfg.AUG_ROT_DEG)
        c = (W / 2, H / 2)
        M = cv2.getRotationMatrix2D(c, angle, 1.0)
        img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        px = M[0, 0] * x + M[0, 1] * y + M[0, 2]
        py = M[1, 0] * x + M[1, 1] * y + M[1, 2]
        x, y = float(px), float(py)

    if random.random() < cfg.AUG_BC:
        alpha = random.uniform(0.9, 1.1)
        beta = random.uniform(-10, 10)
        img = np.clip(alpha * img + beta, 0, 255).astype(np.uint8)

    x = float(np.clip(x, 0, W - 1))
    y = float(np.clip(y, 0, H - 1))
    return img, x, y


def augment_light_bbox(cfg, img, cx, cy):
    """
    BBox回归尽量别做旋转（否则 bbox 的宽高/位置变换近似会引入噪声）
    这里只做 HFlip + 亮度对比度，保持稳定。
    """
    H, W = img.shape[:2]

    if random.random() < cfg.AUG_HFLIP:
        img = cv2.flip(img, 1)
        cx = (W - 1) - cx

    if random.random() < cfg.AUG_BC:
        alpha = random.uniform(0.9, 1.1)
        beta = random.uniform(-10, 10)
        img = np.clip(alpha * img + beta, 0, 255).astype(np.uint8)

    cx = float(np.clip(cx, 0, W - 1))
    cy = float(np.clip(cy, 0, H - 1))
    return img, cx, cy


def compute_bbox_prior(cfg, train_ids):
    """Compute normalized bbox prior from XML in pad-square coordinate (cx,cy,bw,bh in [0,1])."""
    vals = []
    for img_id in train_ids:
        xml = os.path.join(cfg.LOC_DIR, f"{img_id}.xml")
        if not os.path.exists(xml):
            continue
        img_path = find_image_path(cfg.TRAIN_DIR, img_id)
        if img_path is None:
            continue
        bgr = cv2.imread(img_path)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        b = parse_xml_bbox(xml)
        if b is None:
            continue

        sq, (pad_left, pad_top, sq_size, _, _) = pad_to_square(rgb)
        xmin, ymin, xmax, ymax = b
        xmin += pad_left
        xmax += pad_left
        ymin += pad_top
        ymax += pad_top

        cx, cy, bw, bh = bbox_to_cxcywh([xmin, ymin, xmax, ymax])
        vals.append([cx / sq_size, cy / sq_size, bw / sq_size, bh / sq_size])

    vals = np.array(vals, dtype=np.float32)
    if len(vals) == 0:
        return {"cx": 0.5, "cy": 0.5, "bw": 0.8, "bh": 0.8}
    m = vals.mean(axis=0)
    return {"cx": float(m[0]), "cy": float(m[1]), "bw": float(m[2]), "bh": float(m[3])}


def gated_darkest_refine(cfg, rgb, x_pred, y_pred):
    """
    门控 darkest refine：
    - 在预测点附近找最暗点
    - 只有当：
      1) 最暗点相对预测点的位移 <= REFINE_MAX_SHIFT
      2) 预测点灰度 - 最暗点灰度 >= REFINE_MIN_IMPROVE（确实更暗）
    才更新坐标，否则保持原预测，避免被血管/噪声吸走。
    """
    if not cfg.USE_DARKEST_REFINE:
        return float(x_pred), float(y_pred)

    H, W = rgb.shape[:2]
    x0 = int(np.clip(x_pred, 0, W - 1))
    y0 = int(np.clip(y_pred, 0, H - 1))

    r = int(cfg.REFINE_RADIUS)
    x1 = max(0, x0 - r)
    x2 = min(W, x0 + r + 1)
    y1 = max(0, y0 - r)
    y2 = min(H, y0 + r + 1)

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    win = gray[y1:y2, x1:x2]
    if win.size == 0:
        return float(x_pred), float(y_pred)

    if cfg.REFINE_BLUR and min(win.shape[0], win.shape[1]) >= 5:
        win2 = cv2.GaussianBlur(win, (5, 5), 0)
    else:
        win2 = win

    min_pos = np.unravel_index(np.argmin(win2), win2.shape)
    yy, xx = int(min_pos[0]), int(min_pos[1])

    x_dark = x1 + xx
    y_dark = y1 + yy

    shift = math.sqrt((x_dark - x0) ** 2 + (y_dark - y0) ** 2)
    if shift > cfg.REFINE_MAX_SHIFT:
        return float(x_pred), float(y_pred)

    g_pred = float(gray[y0, x0])
    g_dark = float(gray[y_dark, x_dark])
    if (g_pred - g_dark) < cfg.REFINE_MIN_IMPROVE:
        return float(x_pred), float(y_pred)

    return float(x_dark), float(y_dark)


# =========================
# Stage A Dataset: bbox regression
# =========================
class BBoxRegDataset(Dataset):
    def __init__(self, cfg: Config, ids, is_train=True):
        self.cfg = cfg
        self.ids = ids
        self.is_train = is_train

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        cfg = self.cfg
        img_id = self.ids[idx]
        img_path = find_image_path(cfg.TRAIN_DIR, img_id)
        xml_path = os.path.join(cfg.LOC_DIR, f"{img_id}.xml")

        bgr = cv2.imread(img_path)
        if bgr is None:
            raise ValueError(f"cannot read {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        sq, (pad_left, pad_top, sq_size, _, _) = pad_to_square(rgb)
        sq_rs = cv2.resize(sq, (cfg.DET_IMG, cfg.DET_IMG), interpolation=cv2.INTER_LINEAR)
        scale = cfg.DET_IMG / sq_size

        b = parse_xml_bbox(xml_path)
        if b is None:
            xmin, ymin, xmax, ymax = 0, 0, sq_size - 1, sq_size - 1
        else:
            xmin, ymin, xmax, ymax = b
            xmin += pad_left
            xmax += pad_left
            ymin += pad_top
            ymax += pad_top

        xmin *= scale
        xmax *= scale
        ymin *= scale
        ymax *= scale
        cx, cy, bw, bh = bbox_to_cxcywh([xmin, ymin, xmax, ymax])

        if self.is_train:
            sq_rs, cx, cy = augment_light_bbox(cfg, sq_rs, cx, cy)

        img_t = torch.from_numpy(normalize_rgb(sq_rs)).float()
        tgt = torch.tensor(
            [cx / (cfg.DET_IMG - 1), cy / (cfg.DET_IMG - 1),
             bw / (cfg.DET_IMG - 1), bh / (cfg.DET_IMG - 1)],
            dtype=torch.float32
        )
        return {"image": img_t, "bbox": tgt, "img_id": img_id}


# =========================
# Stage B Dataset: ROI fovea regression
# =========================
class ROIRegDataset(Dataset):
    def __init__(self, cfg: Config, ids, gt_dict, bbox_source="xml", bbox_pred_dict=None, prior=None, is_train=True):
        self.cfg = cfg
        self.ids = ids
        self.gt = gt_dict
        self.is_train = is_train
        self.bbox_source = bbox_source
        self.bbox_pred = bbox_pred_dict or {}
        self.prior = prior

    def __len__(self):
        return len(self.ids)

    def _get_bbox_xyxy_orig(self, img_id, rgb):
        cfg = self.cfg
        H, W = rgb.shape[:2]

        if self.bbox_source == "pred" and img_id in self.bbox_pred:
            return self.bbox_pred[img_id]

        xml = os.path.join(cfg.LOC_DIR, f"{img_id}.xml")
        b = parse_xml_bbox(xml)
        if b is not None:
            return b

        if self.prior is None:
            return [0, 0, W - 1, H - 1]

        sq, (pad_left, pad_top, sq_size, _, _) = pad_to_square(rgb)
        cx = self.prior["cx"] * sq_size
        cy = self.prior["cy"] * sq_size
        bw = self.prior["bw"] * sq_size
        bh = self.prior["bh"] * sq_size
        xmin, ymin, xmax, ymax = cxcywh_to_xyxy(cx, cy, bw, bh)
        xmin -= pad_left
        xmax -= pad_left
        ymin -= pad_top
        ymax -= pad_top
        xmin, ymin, xmax, ymax = clip_xyxy(xmin, ymin, xmax, ymax, W, H)
        return [xmin, ymin, xmax, ymax]

    def _jitter_roi(self, xmin, ymin, xmax, ymax, W, H):
        """
        训练时对 ROI 做随机平移/缩放微扰，让 StageB 更泛化。
        """
        cfg = self.cfg
        if (not self.is_train) or (random.random() > cfg.ROI_JITTER_P):
            return xmin, ymin, xmax, ymax

        cx, cy, bw, bh = bbox_to_cxcywh([xmin, ymin, xmax, ymax])

        # scale jitter
        s = random.uniform(1.0 - cfg.ROI_JITTER_SCALE, 1.0 + cfg.ROI_JITTER_SCALE)
        bw2 = bw * s
        bh2 = bh * s

        # shift jitter
        sx = random.uniform(-cfg.ROI_JITTER_SHIFT, cfg.ROI_JITTER_SHIFT) * bw
        sy = random.uniform(-cfg.ROI_JITTER_SHIFT, cfg.ROI_JITTER_SHIFT) * bh
        cx2 = cx + sx
        cy2 = cy + sy

        xmin2, ymin2, xmax2, ymax2 = cxcywh_to_xyxy(cx2, cy2, bw2, bh2)
        xmin2, ymin2, xmax2, ymax2 = clip_xyxy(xmin2, ymin2, xmax2, ymax2, W, H)
        return xmin2, ymin2, xmax2, ymax2

    def __getitem__(self, idx):
        cfg = self.cfg
        img_id = self.ids[idx]
        img_path = find_image_path(cfg.TRAIN_DIR, img_id)

        bgr = cv2.imread(img_path)
        if bgr is None:
            raise ValueError(f"cannot read {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        H, W = rgb.shape[:2]

        x_gt, y_gt = self.gt[img_id]

        xmin, ymin, xmax, ymax = self._get_bbox_xyxy_orig(img_id, rgb)

        # expand margin
        cx, cy, bw, bh = bbox_to_cxcywh([xmin, ymin, xmax, ymax])
        bw2 = bw * (1.0 + cfg.ROI_MARGIN)
        bh2 = bh * (1.0 + cfg.ROI_MARGIN)
        xmin2, ymin2, xmax2, ymax2 = cxcywh_to_xyxy(cx, cy, bw2, bh2)
        xmin2, ymin2, xmax2, ymax2 = clip_xyxy(xmin2, ymin2, xmax2, ymax2, W, H)

        # jitter (train only)
        xmin2, ymin2, xmax2, ymax2 = self._jitter_roi(xmin2, ymin2, xmax2, ymax2, W, H)

        roi = rgb[int(ymin2):int(ymax2), int(xmin2):int(xmax2)]
        if roi.size == 0:
            roi = rgb.copy()
            xmin2, ymin2, xmax2, ymax2 = 0, 0, W - 1, H - 1

        roi_rs = cv2.resize(roi, (cfg.ROI_IMG, cfg.ROI_IMG), interpolation=cv2.INTER_LINEAR)

        # map GT into ROI resized coords
        rw = (xmax2 - xmin2)
        rh = (ymax2 - ymin2)
        x_in = (x_gt - xmin2) / max(rw, 1e-6) * (cfg.ROI_IMG - 1)
        y_in = (y_gt - ymin2) / max(rh, 1e-6) * (cfg.ROI_IMG - 1)
        x_in = float(np.clip(x_in, 0, cfg.ROI_IMG - 1))
        y_in = float(np.clip(y_in, 0, cfg.ROI_IMG - 1))

        if self.is_train:
            roi_rs, x_in, y_in = augment_light_xy(cfg, roi_rs, x_in, y_in)

        img_t = torch.from_numpy(normalize_rgb(roi_rs)).float()
        tgt = torch.tensor([x_in / (cfg.ROI_IMG - 1), y_in / (cfg.ROI_IMG - 1)], dtype=torch.float32)

        meta = torch.tensor([xmin2, ymin2, xmax2, ymax2, W, H], dtype=torch.float32)
        return {"image": img_t, "xy": tgt, "meta": meta, "img_id": img_id}


# =========================
# Models
# =========================
class ResNet18BBoxReg(nn.Module):
    """Predict bbox (cx,cy,bw,bh) in [0,1]"""
    def __init__(self, pretrained=True):
        super().__init__()
        if pretrained:
            w = tvm.ResNet18_Weights.IMAGENET1K_V1
            m = tvm.resnet18(weights=w)
        else:
            m = tvm.resnet18(weights=None)

        self.backbone = nn.Sequential(*list(m.children())[:-1])  # [B,512,1,1]
        self.head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 4)
        )

    def forward(self, x):
        feat = self.backbone(x).flatten(1)
        out = self.head(feat)
        out = torch.sigmoid(out)
        return out


class EffNetV2S_XYReg(nn.Module):
    """Predict fovea (x,y) in [0,1] inside ROI"""
    def __init__(self, pretrained=True):
        super().__init__()
        if pretrained:
            w = tvm.EfficientNet_V2_S_Weights.IMAGENET1K_V1
            m = tvm.efficientnet_v2_s(weights=w)
        else:
            m = tvm.efficientnet_v2_s(weights=None)

        in_f = m.classifier[1].in_features
        m.classifier = nn.Identity()
        self.backbone = m
        self.head = nn.Sequential(
            nn.Linear(in_f, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 2)
        )

    def forward(self, x):
        feat = self.backbone(x)
        out = self.head(feat)
        out = torch.sigmoid(out)
        return out


# =========================
# Eval
# =========================
@torch.no_grad()
def eval_bbox_mse(cfg, model, val_ids, device):
    model.eval()
    ds = BBoxRegDataset(cfg, val_ids, is_train=False)
    mse = 0.0
    cnt = 0
    for i in range(len(ds)):
        item = ds[i]
        x = item["image"].unsqueeze(0).to(device)
        gt = item["bbox"].cpu().numpy()
        pred = model(x)[0].detach().cpu().numpy()

        cx_gt = gt[0] * (cfg.DET_IMG - 1)
        cy_gt = gt[1] * (cfg.DET_IMG - 1)
        cx_pr = pred[0] * (cfg.DET_IMG - 1)
        cy_pr = pred[1] * (cfg.DET_IMG - 1)

        mse += ((cx_gt - cx_pr) ** 2 + (cy_gt - cy_pr) ** 2) / 2.0
        cnt += 1
    return mse / max(cnt, 1)


@torch.no_grad()
def eval_fovea_mse(cfg, model, val_ids, gt_dict, prior, device):
    model.eval()
    ds = ROIRegDataset(cfg, val_ids, gt_dict, bbox_source="xml", prior=prior, is_train=False)
    mse = 0.0
    cnt = 0
    for i in range(len(ds)):
        item = ds[i]
        x = item["image"].unsqueeze(0).to(device)
        meta = item["meta"].cpu().numpy()
        img_id = item["img_id"]
        pred = model(x)[0].detach().cpu().numpy()

        x_roi = pred[0] * (cfg.ROI_IMG - 1)
        y_roi = pred[1] * (cfg.ROI_IMG - 1)

        xmin, ymin, xmax, ymax, W, H = meta
        rw = (xmax - xmin)
        rh = (ymax - ymin)
        x_orig = xmin + x_roi / (cfg.ROI_IMG - 1) * rw
        y_orig = ymin + y_roi / (cfg.ROI_IMG - 1) * rh

        x_gt, y_gt = gt_dict[img_id]
        mse += mse_xy((x_orig, y_orig), (x_gt, y_gt))
        cnt += 1
    return mse / max(cnt, 1)


# =========================
# Stage A: train bbox reg with KFold
# =========================
def train_stageA_bbox(cfg: Config, train_ids):
    device = cfg.DEVICE
    print("\n" + "=" * 70)
    print("Stage A: BBox regression (ResNet18) from full image -> bbox (cx,cy,w,h)")
    print("=" * 70)

    kf = KFold(n_splits=cfg.KFOLD_SPLITS, shuffle=True, random_state=cfg.SEED)
    ckpts = []

    # Check if all checkpoints already exist
    all_exist = True
    for fold in range(1, cfg.KFOLD_SPLITS + 1):
        ckpt_path = os.path.join(cfg.CKPT_DIR, f"stageA_best_fold{fold}.pth")
        if not os.path.exists(ckpt_path):
            all_exist = False
            break
    
    if all_exist:
        print("✓ All StageA checkpoints found, skipping training...")
        for fold in range(1, cfg.KFOLD_SPLITS + 1):
            ckpt_path = os.path.join(cfg.CKPT_DIR, f"stageA_best_fold{fold}.pth")
            ck = torch.load(ckpt_path, map_location=device)
            best = ck.get("best", 0.0)
            ckpts.append((ckpt_path, best))
            print(f"  Fold {fold}: {ckpt_path} (score={best:.2f})")
        
        ckpts = sorted(ckpts, key=lambda x: x[1])
        use_paths = [p for p, _ in ckpts[:cfg.ENSEMBLE_TOPK]]
        use_scores = [s for _, s in ckpts[:cfg.ENSEMBLE_TOPK]]
        print("[StageA] Use ckpts:", use_paths)
        print("[StageA] Scores:", use_scores)
        return use_paths, use_scores

    for fold, (tr_idx, va_idx) in enumerate(kf.split(train_ids), start=1):
        tr_ids = [train_ids[i] for i in tr_idx]
        va_ids = [train_ids[i] for i in va_idx]

        model = ResNet18BBoxReg(pretrained=True).to(device)
        opt = optim.AdamW(model.parameters(), lr=cfg.DET_LR, weight_decay=cfg.DET_WD)
        sch = CosineAnnealingLR(opt, T_max=cfg.DET_EPOCHS, eta_min=1e-6)
        loss_fn = nn.SmoothL1Loss()
        scaler = torch.cuda.amp.GradScaler(enabled=(cfg.AMP and device.startswith("cuda")))

        tr_ds = BBoxRegDataset(cfg, tr_ids, is_train=True)
        tr_loader = DataLoader(
            tr_ds, batch_size=cfg.DET_BS, shuffle=True,
            num_workers=cfg.NUM_WORKERS, pin_memory=True, drop_last=True
        )

        best = 1e18
        bad = 0
        ckpt_path = os.path.join(cfg.CKPT_DIR, f"stageA_best_fold{fold}.pth")

        for ep in range(1, cfg.DET_EPOCHS + 1):
            model.train()
            total, n = 0.0, 0
            for batch in tr_loader:
                x = batch["image"].to(device, non_blocking=True)
                y = batch["bbox"].to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=(cfg.AMP and device.startswith("cuda"))):
                    pred = model(x)
                    loss = loss_fn(pred, y)

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()

                total += float(loss.item()) * x.size(0)
                n += x.size(0)

            tr_loss = total / max(n, 1)
            sch.step()

            val_metric = eval_bbox_mse(cfg, model, va_ids, device)
            print(f"[StageA Fold {fold}] Ep {ep:03d} | TrainLoss {tr_loss:.4f} | ValCenterMSE {val_metric:.2f}")

            if val_metric < best:
                best = val_metric
                bad = 0
                torch.save({"model": model.state_dict(), "best": float(best)}, ckpt_path)
                print(f"  ✓ Save best: {best:.2f}")
            else:
                bad += 1
                if bad >= cfg.DET_PATIENCE:
                    print(f"  Early stop (patience={cfg.DET_PATIENCE})")
                    break

        ckpts.append((ckpt_path, best))

    ckpts = sorted(ckpts, key=lambda x: x[1])
    use_paths = [p for p, _ in ckpts[:cfg.ENSEMBLE_TOPK]]
    use_scores = [s for _, s in ckpts[:cfg.ENSEMBLE_TOPK]]
    print("[StageA] Use ckpts:", use_paths)
    print("[StageA] Scores:", use_scores)
    return use_paths, use_scores


@torch.no_grad()
def predict_bbox_one(cfg, models_list, weights, rgb, prior):
    H, W = rgb.shape[:2]
    sq, (pad_left, pad_top, sq_size, _, _) = pad_to_square(rgb)
    sq_rs = cv2.resize(sq, (cfg.DET_IMG, cfg.DET_IMG), interpolation=cv2.INTER_LINEAR)
    x = torch.from_numpy(normalize_rgb(sq_rs)).float().unsqueeze(0).to(cfg.DEVICE)

    preds = []
    for m in models_list:
        out = m(x)[0].detach().cpu().numpy()
        preds.append(out)

    preds = np.stack(preds, axis=0)
    if weights is None:
        p = preds.mean(axis=0)
    else:
        w = np.array(weights, dtype=np.float32)
        w = w / (w.sum() + 1e-6)
        p = (preds * w[:, None]).sum(axis=0)

    cx_n, cy_n, bw_n, bh_n = [float(np.clip(v, 0.02, 0.98)) for v in p]
    if bw_n < 0.05 or bh_n < 0.05 or bw_n > 0.98 or bh_n > 0.98:
        cx_n, cy_n, bw_n, bh_n = prior["cx"], prior["cy"], prior["bw"], prior["bh"]

    cx_det = cx_n * (cfg.DET_IMG - 1)
    cy_det = cy_n * (cfg.DET_IMG - 1)
    bw_det = bw_n * (cfg.DET_IMG - 1)
    bh_det = bh_n * (cfg.DET_IMG - 1)

    scale_back = sq_size / cfg.DET_IMG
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


# =========================
# Stage B: train fovea reg in ROI with KFold
# =========================
def train_stageB_fovea(cfg: Config, train_ids, gt_dict, prior):
    device = cfg.DEVICE
    print("\n" + "=" * 70)
    print("Stage B: ROI fovea regression (EfficientNetV2-S) from ROI -> (x,y)")
    print("=" * 70)

    kf = KFold(n_splits=cfg.KFOLD_SPLITS, shuffle=True, random_state=cfg.SEED)
    ckpts = []

    # Check if all checkpoints already exist
    all_exist = True
    for fold in range(1, cfg.KFOLD_SPLITS + 1):
        ckpt_path = os.path.join(cfg.CKPT_DIR, f"stageB_best_fold{fold}.pth")
        if not os.path.exists(ckpt_path):
            all_exist = False
            break
    
    if all_exist:
        print("✓ All StageB checkpoints found, skipping training...")
        for fold in range(1, cfg.KFOLD_SPLITS + 1):
            ckpt_path = os.path.join(cfg.CKPT_DIR, f"stageB_best_fold{fold}.pth")
            ck = torch.load(ckpt_path, map_location=device)
            best = ck.get("best", 0.0)
            ckpts.append((ckpt_path, best))
            print(f"  Fold {fold}: {ckpt_path} (score={best:.3f})")
        
        ckpts = sorted(ckpts, key=lambda x: x[1])
        use_paths = [p for p, _ in ckpts[:cfg.ENSEMBLE_TOPK]]
        use_scores = [s for _, s in ckpts[:cfg.ENSEMBLE_TOPK]]
        print("[StageB] Use ckpts:", use_paths)
        print("[StageB] Scores:", use_scores)
        return use_paths, use_scores

    for fold, (tr_idx, va_idx) in enumerate(kf.split(train_ids), start=1):
        tr_ids = [train_ids[i] for i in tr_idx]
        va_ids = [train_ids[i] for i in va_idx]

        model = EffNetV2S_XYReg(pretrained=True).to(device)
        opt = optim.AdamW(model.parameters(), lr=cfg.LOC_LR, weight_decay=cfg.LOC_WD)
        sch = CosineAnnealingLR(opt, T_max=cfg.LOC_EPOCHS, eta_min=1e-6)
        loss_fn = nn.SmoothL1Loss()
        scaler = torch.cuda.amp.GradScaler(enabled=(cfg.AMP and device.startswith("cuda")))

        tr_ds = ROIRegDataset(cfg, tr_ids, gt_dict, bbox_source="xml", prior=prior, is_train=True)
        tr_loader = DataLoader(
            tr_ds, batch_size=cfg.LOC_BS, shuffle=True,
            num_workers=cfg.NUM_WORKERS, pin_memory=True, drop_last=True
        )

        best = 1e18
        bad = 0
        ckpt_path = os.path.join(cfg.CKPT_DIR, f"stageB_best_fold{fold}.pth")

        for ep in range(1, cfg.LOC_EPOCHS + 1):
            model.train()
            total, n = 0.0, 0
            for batch in tr_loader:
                x = batch["image"].to(device, non_blocking=True)
                y = batch["xy"].to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=(cfg.AMP and device.startswith("cuda"))):
                    pred = model(x)
                    loss = loss_fn(pred, y)

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()

                total += float(loss.item()) * x.size(0)
                n += x.size(0)

            tr_loss = total / max(n, 1)
            sch.step()

            val_mse = eval_fovea_mse(cfg, model, va_ids, gt_dict, prior, device)
            print(f"[StageB Fold {fold}] Ep {ep:03d} | TrainLoss {tr_loss:.4f} | ValMSE {val_mse:.3f}")

            if val_mse < best:
                best = val_mse
                bad = 0
                torch.save({"model": model.state_dict(), "best": float(best)}, ckpt_path)
                print(f"  ✓ Save best: {best:.3f}")
            else:
                bad += 1
                if bad >= cfg.LOC_PATIENCE:
                    print(f"  Early stop (patience={cfg.LOC_PATIENCE})")
                    break

        ckpts.append((ckpt_path, best))

    ckpts = sorted(ckpts, key=lambda x: x[1])
    use_paths = [p for p, _ in ckpts[:cfg.ENSEMBLE_TOPK]]
    use_scores = [s for _, s in ckpts[:cfg.ENSEMBLE_TOPK]]
    print("[StageB] Use ckpts:", use_paths)
    print("[StageB] Scores:", use_scores)
    return use_paths, use_scores


# =========================
# Inference
# =========================
@torch.no_grad()
def predict_fovea_one(cfg, bbox_models, bbox_weights, loc_models, loc_weights, img_path, prior):
    bgr = cv2.imread(img_path)
    if bgr is None:
        return (0.0, 0.0)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    H, W = rgb.shape[:2]

    # Stage A: bbox
    bbox = predict_bbox_one(cfg, bbox_models, bbox_weights, rgb, prior)
    xmin, ymin, xmax, ymax = bbox
    cx, cy, bw, bh = bbox_to_cxcywh([xmin, ymin, xmax, ymax])

    def forward_roi_crop(xmin2, ymin2, xmax2, ymax2):
        roi = rgb[int(ymin2):int(ymax2), int(xmin2):int(xmax2)]
        if roi.size == 0:
            roi = rgb.copy()
            xmin2_, ymin2_, xmax2_, ymax2_ = 0, 0, W - 1, H - 1
        else:
            xmin2_, ymin2_, xmax2_, ymax2_ = xmin2, ymin2, xmax2, ymax2

        def model_pred(roi_rgb, flip=False):
            rr = cv2.resize(roi_rgb, (cfg.ROI_IMG, cfg.ROI_IMG), interpolation=cv2.INTER_LINEAR)
            if flip:
                rr = cv2.flip(rr, 1)
            x = torch.from_numpy(normalize_rgb(rr)).float().unsqueeze(0).to(cfg.DEVICE)

            preds = []
            for m in loc_models:
                p = m(x)[0].detach().cpu().numpy()
                if flip:
                    p[0] = 1.0 - p[0]
                preds.append(p)
            preds = np.stack(preds, axis=0)

            if loc_weights is None:
                out = preds.mean(axis=0)
            else:
                w = np.array(loc_weights, dtype=np.float32)
                w = w / (w.sum() + 1e-6)
                out = (preds * w[:, None]).sum(axis=0)
            return out

        p0 = model_pred(roi, flip=False)
        if cfg.USE_TTA:
            p1 = model_pred(roi, flip=True)
            p = 0.5 * (p0 + p1)
        else:
            p = p0

        rw = (xmax2_ - xmin2_)
        rh = (ymax2_ - ymin2_)
        x_orig = float(xmin2_ + p[0] * rw)
        y_orig = float(ymin2_ + p[1] * rh)
        return x_orig, y_orig

    # Multi-scale ROI inference
    preds_xy = []
    scales = cfg.ROI_SCALES if cfg.USE_MULTI_SCALE_ROI else (1.0,)

    for sc in scales:
        bw_sc = bw * (1.0 + cfg.ROI_MARGIN) * sc
        bh_sc = bh * (1.0 + cfg.ROI_MARGIN) * sc
        xmin2, ymin2, xmax2, ymax2 = cxcywh_to_xyxy(cx, cy, bw_sc, bh_sc)
        xmin2, ymin2, xmax2, ymax2 = clip_xyxy(xmin2, ymin2, xmax2, ymax2, W, H)

        x_p, y_p = forward_roi_crop(xmin2, ymin2, xmax2, ymax2)
        preds_xy.append((x_p, y_p))

    x_orig = float(np.mean([p[0] for p in preds_xy]))
    y_orig = float(np.mean([p[1] for p in preds_xy]))

    x_orig = float(np.clip(x_orig, 0, W))
    y_orig = float(np.clip(y_orig, 0, H))

    # gated darkest refine (avoid hurting score)
    x_orig, y_orig = gated_darkest_refine(cfg, rgb, x_orig, y_orig)

    x_orig = float(np.clip(x_orig, 0, W))
    y_orig = float(np.clip(y_orig, 0, H))
    return x_orig, y_orig


@torch.no_grad()
def eval_end2end_on_train(cfg, bbox_ckpts, bbox_scores, loc_ckpts, loc_scores, prior):
    # 加载模型
    bbox_models = []
    for p in bbox_ckpts:
        ck = torch.load(p, map_location=cfg.DEVICE)
        m = ResNet18BBoxReg(pretrained=False).to(cfg.DEVICE)
        m.load_state_dict(ck["model"])
        m.eval()
        bbox_models.append(m)

    loc_models = []
    for p in loc_ckpts:
        ck = torch.load(p, map_location=cfg.DEVICE)
        m = EffNetV2S_XYReg(pretrained=False).to(cfg.DEVICE)
        m.load_state_dict(ck["model"])
        m.eval()
        loc_models.append(m)

    bbox_w = [1.0 / (s + 1e-6) for s in bbox_scores] if bbox_scores is not None else None
    loc_w  = [1.0 / (s + 1e-6) for s in loc_scores] if loc_scores is not None else None

    train_ids = list_image_ids(cfg.TRAIN_DIR)
    gt = load_gt_dict(cfg.GT_CSV)

    total = 0.0
    for img_id in tqdm(train_ids, desc="End2End-TrainCheck"):
        img_path = find_image_path(cfg.TRAIN_DIR, img_id)
        x, y = predict_fovea_one(cfg, bbox_models, bbox_w, loc_models, loc_w, img_path, prior)
        total += mse_xy((x, y), gt[img_id])

    m = total / max(len(train_ids), 1)
    print(f"[End2End proxy on TRAIN] MSE = {m:.3f}")
    return m

def generate_submission(cfg, bbox_ckpts, bbox_scores, loc_ckpts, loc_scores, prior):
    # load models
    bbox_models = []
    for p in bbox_ckpts:
        ck = torch.load(p, map_location=cfg.DEVICE)
        m = ResNet18BBoxReg(pretrained=False).to(cfg.DEVICE)
        m.load_state_dict(ck["model"])
        m.eval()
        bbox_models.append(m)

    loc_models = []
    for p in loc_ckpts:
        ck = torch.load(p, map_location=cfg.DEVICE)
        m = EffNetV2S_XYReg(pretrained=False).to(cfg.DEVICE)
        m.load_state_dict(ck["model"])
        m.eval()
        loc_models.append(m)

    # weights: smaller score => larger weight
    bbox_w = None
    loc_w = None
    if cfg.WEIGHTED_ENSEMBLE:
        bbox_w = [1.0 / (s + 1e-6) for s in bbox_scores]
        loc_w = [1.0 / (s + 1e-6) for s in loc_scores]

    test_ids = list_image_ids(cfg.TEST_DIR)
    rows = []

    for img_id in tqdm(test_ids, desc="Infer"):
        img_path = find_image_path(cfg.TEST_DIR, img_id)
        if img_path is None:
            x, y = (0.0, 0.0)
        else:
            x, y = predict_fovea_one(cfg, bbox_models, bbox_w, loc_models, loc_w, img_path, prior)

        img_id_int = int(img_id)
        rows.append({"ImageID": f"{img_id_int}_Fovea_X", "value": x})
        rows.append({"ImageID": f"{img_id_int}_Fovea_Y", "value": y})

    df = pd.DataFrame(rows)
    df.to_csv(cfg.SUBMISSION_PATH, index=False)
    print(f"✓ saved submission: {cfg.SUBMISSION_PATH}")


# =========================
# Main
# =========================
def main():
    cfg = Config()
    seed_everything(cfg.SEED)

    print("=" * 72)
    print("BEST ROI Two-Stage vFinal:")
    print("  StageA: ResNet18 bbox-reg")
    print("  StageB: EfficientNetV2-S xy-reg + ROI jitter(train) + Multi-scale ROI(test) + TTA + GatedDarkRefine")
    print("Device:", cfg.DEVICE)
    print(f"Folds={cfg.KFOLD_SPLITS}, DET_IMG={cfg.DET_IMG}, ROI_IMG={cfg.ROI_IMG}, ROI_MARGIN={cfg.ROI_MARGIN}")
    print(f"MultiScaleROI={cfg.USE_MULTI_SCALE_ROI}, ROI_SCALES={cfg.ROI_SCALES}, TTA={cfg.USE_TTA}")
    print(f"DarkRefine={cfg.USE_DARKEST_REFINE}, r={cfg.REFINE_RADIUS}, maxShift={cfg.REFINE_MAX_SHIFT}, minImprove={cfg.REFINE_MIN_IMPROVE}")
    print("=" * 72)

    train_ids = list_image_ids(cfg.TRAIN_DIR)
    gt = load_gt_dict(cfg.GT_CSV)

    prior = compute_bbox_prior(cfg, train_ids)
    print("Prior ROI (normalized in pad-square):", prior)

    # Stage A
    bbox_ckpts, bbox_scores = train_stageA_bbox(cfg, train_ids)

    # Stage B
    loc_ckpts, loc_scores = train_stageB_fovea(cfg, train_ids, gt, prior)

    # 端到端代理评估（强烈建议先看这个再决定是否提交！）
    eval_end2end_on_train(cfg, bbox_ckpts, bbox_scores, loc_ckpts, loc_scores, prior)

    # Submission
    generate_submission(cfg, bbox_ckpts, bbox_scores, loc_ckpts, loc_scores, prior)

    print("=" * 72)
    print("Done.")
    print("=" * 72)

# ====== 推荐的“保守推理参数”组合（只影响推理/提交，不影响训练）======
# 如需更稳，直接取消下方注释：
# Config.ROI_MARGIN = 0.40
# Config.USE_MULTI_SCALE_ROI = True
# Config.ROI_SCALES = (1.00, 1.35, 1.70)
# Config.USE_DARKEST_REFINE = False


if __name__ == "__main__":
    main()