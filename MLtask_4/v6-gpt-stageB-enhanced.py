"""
v6-gpt-stageB-enhanced.py
基于v6-gpt.py，只升级StageB，StageA保持不变

改动：
1. StageB模型：EfficientNet-B0 -> EfficientNet-B2
2. ROI分辨率：384 -> 512
3. 训练参数：调整lr/epochs/patience适配B2
4. Loss函数：SmoothL1 + MSE混合（更稳）

使用方法：
1. 确保已有训练好的StageA模型（stageA_best_fold*.pth）
2. 直接运行重训StageB（不训练StageA）
3. 生成新的submission.csv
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
    LOC_DIR = os.path.join(DATA_ROOT, "train_location")
    GT_CSV = os.path.join(DATA_ROOT, "fovea_localization_train_GT.csv")

    OUT_DIR = r"e:\MLtask_4\output_best_roi_two_stage"
    CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
    SUBMISSION_PATH = os.path.join(OUT_DIR, "submission_stageB_enhanced.csv")

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SEED = 42

    # ---- CV ----
    KFOLD_SPLITS = 5          # 使用5折
    ENSEMBLE_TOPK = 5         # 用全部5折

    # ---- Stage A (bbox reg) ----
    DET_IMG = 512

    # ---- Stage B (fovea reg in ROI) ---- ✅ 升级配置
    ROI_IMG = 512             # ✅ 384 -> 512
    ROI_MARGIN = 0.25         # 先保持0.25，后续可网格搜索0.15/0.25/0.35
    
    LOC_EPOCHS = 140          # ✅ 给足训练时间
    LOC_BS = 6                # ✅ B2更大，显存够用6，不够改4
    LOC_LR = 1.5e-4           # ✅ B2更大，lr稍小更稳
    LOC_WD = 1e-4
    LOC_PATIENCE = 22         # ✅ 加大耐心，避免早停

    # ---- augmentation (轻量，稳) ----
    AUG_HFLIP = 0.5
    AUG_ROT = 0.15
    AUG_ROT_DEG = 8
    AUG_BC = 0.15

    # ---- TTA ----
    USE_TTA = True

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
    for ext in [".jpg", ".png", ".JPG", ".PNG"]:
        p = os.path.join(folder, img_id + ext)
        if os.path.exists(p):
            return p
    return None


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


def pad_to_square(image_rgb):
    """Pad to square without cropping."""
    h, w = image_rgb.shape[:2]
    s = max(h, w)
    top = (s - h) // 2
    bottom = s - h - top
    left = (s - w) // 2
    right = s - w - left
    sq = cv2.copyMakeBorder(image_rgb, top, bottom, left, right, borderType=cv2.BORDER_REFLECT_101)
    return sq, (left, top, s, w, h)


def parse_xml_bbox(xml_path):
    """Return [xmin,ymin,xmax,ymax] in original image coords."""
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


def augment_light(cfg, img, x=None, y=None, mode="xy"):
    """Light aug with correct label transform."""
    H, W = img.shape[:2]

    # hflip
    if random.random() < cfg.AUG_HFLIP:
        img = cv2.flip(img, 1)
        if x is not None:
            if mode == "xy":
                x = (W - 1) - x
            else:
                x = (W - 1) - x

    # rotation
    if random.random() < cfg.AUG_ROT:
        angle = random.uniform(-cfg.AUG_ROT_DEG, cfg.AUG_ROT_DEG)
        c = (W / 2, H / 2)
        M = cv2.getRotationMatrix2D(c, angle, 1.0)
        img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        if x is not None and y is not None:
            px = M[0, 0] * x + M[0, 1] * y + M[0, 2]
            py = M[1, 0] * x + M[1, 1] * y + M[1, 2]
            x, y = float(px), float(py)

    # brightness/contrast
    if random.random() < cfg.AUG_BC:
        alpha = random.uniform(0.9, 1.1)
        beta = random.uniform(-10, 10)
        img = np.clip(alpha * img + beta, 0, 255).astype(np.uint8)

    if x is not None and y is not None:
        x = float(np.clip(x, 0, W - 1))
        y = float(np.clip(y, 0, H - 1))
    return img, x, y


def compute_bbox_prior(cfg, train_ids):
    """Compute normalized bbox prior from XML."""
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
        xmin += pad_left; xmax += pad_left
        ymin += pad_top;  ymax += pad_top
        cx, cy, bw, bh = bbox_to_cxcywh([xmin, ymin, xmax, ymax])
        vals.append([cx / sq_size, cy / sq_size, bw / sq_size, bh / sq_size])

    vals = np.array(vals, dtype=np.float32)
    if len(vals) == 0:
        return {"cx": 0.5, "cy": 0.5, "bw": 0.8, "bh": 0.8}
    m = vals.mean(axis=0)
    return {"cx": float(m[0]), "cy": float(m[1]), "bw": float(m[2]), "bh": float(m[3])}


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
        xmin -= pad_left; xmax -= pad_left
        ymin -= pad_top;  ymax -= pad_top
        xmin, ymin, xmax, ymax = clip_xyxy(xmin, ymin, xmax, ymax, W, H)
        return [xmin, ymin, xmax, ymax]

    def __getitem__(self, idx):
        cfg = self.cfg
        img_id = self.ids[idx]
        img_path = find_image_path(cfg.TRAIN_DIR, img_id)

        bgr = cv2.imread(img_path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        H, W = rgb.shape[:2]

        x_gt, y_gt = self.gt[img_id]

        xmin, ymin, xmax, ymax = self._get_bbox_xyxy_orig(img_id, rgb)

        cx, cy, bw, bh = bbox_to_cxcywh([xmin, ymin, xmax, ymax])
        bw2 = bw * (1.0 + cfg.ROI_MARGIN)
        bh2 = bh * (1.0 + cfg.ROI_MARGIN)
        xmin2, ymin2, xmax2, ymax2 = cxcywh_to_xyxy(cx, cy, bw2, bh2)
        xmin2, ymin2, xmax2, ymax2 = clip_xyxy(xmin2, ymin2, xmax2, ymax2, W, H)

        roi = rgb[int(ymin2):int(ymax2), int(xmin2):int(xmax2)]
        if roi.size == 0:
            roi = rgb.copy()
            xmin2, ymin2, xmax2, ymax2 = 0, 0, W - 1, H - 1

        roi_rs = cv2.resize(roi, (cfg.ROI_IMG, cfg.ROI_IMG), interpolation=cv2.INTER_LINEAR)

        rw = (xmax2 - xmin2)
        rh = (ymax2 - ymin2)
        x_in = (x_gt - xmin2) / max(rw, 1e-6) * (cfg.ROI_IMG - 1)
        y_in = (y_gt - ymin2) / max(rh, 1e-6) * (cfg.ROI_IMG - 1)
        x_in = float(np.clip(x_in, 0, cfg.ROI_IMG - 1))
        y_in = float(np.clip(y_in, 0, cfg.ROI_IMG - 1))

        if self.is_train:
            roi_rs, x_in, y_in = augment_light(cfg, roi_rs, x_in, y_in, mode="xy")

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
        m = models.resnet18(pretrained=pretrained)
        self.backbone = nn.Sequential(*list(m.children())[:-1])
        self.head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 4)
        )

    def forward(self, x):
        feat = self.backbone(x).flatten(1)
        out = self.head(feat)
        return torch.sigmoid(out)


class EfficientNetB2XYReg(nn.Module):
    """✅ 升级：EfficientNet-B2 预测fovea (x,y) in [0,1] inside ROI"""
    def __init__(self, pretrained=True):
        super().__init__()
        m = models.efficientnet_b2(pretrained=pretrained)
        # efficientnet_b2 classifier: Sequential(Dropout, Linear)
        in_f = m.classifier[1].in_features
        m.classifier = nn.Identity()
        self.backbone = m
        self.head = nn.Sequential(
            nn.Linear(in_f, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(512, 2)
        )

    def forward(self, x):
        feat = self.backbone(x)
        out = self.head(feat)
        return torch.sigmoid(out)


# =========================
# Train helpers
# =========================
@torch.no_grad()
def eval_fovea_mse(cfg, model, val_ids, gt_dict, prior, device):
    """Evaluate fovea location on original pixels using XML ROI."""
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
# Stage B: train fovea reg in ROI with KFold
# =========================
def train_stageB_fovea(cfg: Config, train_ids, gt_dict, prior):
    device = cfg.DEVICE
    print("\n" + "=" * 70)
    print("Stage B: ROI fovea regression (EffNet-B2 + ROI512) from ROI -> (x,y)")
    print("=" * 70)

    kf = KFold(n_splits=cfg.KFOLD_SPLITS, shuffle=True, random_state=cfg.SEED)
    ckpts = []

    for fold, (tr_idx, va_idx) in enumerate(kf.split(train_ids), start=1):
        tr_ids = [train_ids[i] for i in tr_idx]
        va_ids = [train_ids[i] for i in va_idx]

        # ✅ 使用EfficientNet-B2
        model = EfficientNetB2XYReg(pretrained=True).to(device)
        opt = optim.AdamW(model.parameters(), lr=cfg.LOC_LR, weight_decay=cfg.LOC_WD)
        sch = CosineAnnealingLR(opt, T_max=cfg.LOC_EPOCHS, eta_min=1e-6)
        
        # ✅ 混合Loss：SmoothL1 + MSE（更稳）
        smooth = nn.SmoothL1Loss()
        mse_loss = nn.MSELoss()
        
        def loss_fn(pred, tgt):
            return 0.7 * smooth(pred, tgt) + 0.3 * mse_loss(pred, tgt)
        
        scaler = torch.cuda.amp.GradScaler(enabled=(cfg.AMP and device.startswith("cuda")))

        tr_ds = ROIRegDataset(cfg, tr_ids, gt_dict, bbox_source="xml", prior=prior, is_train=True)
        tr_loader = DataLoader(tr_ds, batch_size=cfg.LOC_BS, shuffle=True,
                               num_workers=cfg.NUM_WORKERS, pin_memory=True, drop_last=True)

        best = 1e18
        bad = 0
        ckpt_path = os.path.join(cfg.CKPT_DIR, f"stageB_B2_best_fold{fold}.pth")

        for ep in range(1, cfg.LOC_EPOCHS + 1):
            model.train()
            total = 0.0
            n = 0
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
            print(f"[StageB-B2 Fold {fold}] Ep {ep:03d} | TrainLoss {tr_loss:.4f} | ValMSE {val_mse:.3f}")

            if val_mse < best:
                best = val_mse
                bad = 0
                torch.save({"model": model.state_dict()}, ckpt_path)
                print(f"  ✓ Save best: {best:.3f}")
            else:
                bad += 1
                if bad >= cfg.LOC_PATIENCE:
                    print(f"  Early stop (patience={cfg.LOC_PATIENCE})")
                    break

        ckpts.append((ckpt_path, best))

    ckpts = sorted(ckpts, key=lambda x: x[1])
    use_paths = [p for p, _ in ckpts[:cfg.ENSEMBLE_TOPK]]
    print("[StageB-B2] Use ckpts:", use_paths)
    return use_paths


# =========================
# Inference
# =========================
@torch.no_grad()
def predict_bbox_one(cfg, models_list, rgb, prior):
    """Predict bbox in original coords."""
    H, W = rgb.shape[:2]
    sq, (pad_left, pad_top, sq_size, _, _) = pad_to_square(rgb)
    sq_rs = cv2.resize(sq, (cfg.DET_IMG, cfg.DET_IMG), interpolation=cv2.INTER_LINEAR)
    x = torch.from_numpy(normalize_rgb(sq_rs)).float().unsqueeze(0).to(cfg.DEVICE)

    preds = []
    for m in models_list:
        out = m(x)[0].detach().cpu().numpy()
        preds.append(out)
    p = np.mean(preds, axis=0)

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


@torch.no_grad()
def predict_fovea_one(cfg, bbox_models, loc_models, img_path, prior):
    bgr = cv2.imread(img_path)
    if bgr is None:
        return (0.0, 0.0)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    H, W = rgb.shape[:2]

    bbox = predict_bbox_one(cfg, bbox_models, rgb, prior)
    xmin, ymin, xmax, ymax = bbox

    cx, cy, bw, bh = bbox_to_cxcywh([xmin, ymin, xmax, ymax])
    bw2 = bw * (1.0 + cfg.ROI_MARGIN)
    bh2 = bh * (1.0 + cfg.ROI_MARGIN)
    xmin2, ymin2, xmax2, ymax2 = cxcywh_to_xyxy(cx, cy, bw2, bh2)
    xmin2, ymin2, xmax2, ymax2 = clip_xyxy(xmin2, ymin2, xmax2, ymax2, W, H)

    roi = rgb[int(ymin2):int(ymax2), int(xmin2):int(xmax2)]
    if roi.size == 0:
        roi = rgb.copy()
        xmin2, ymin2, xmax2, ymax2 = 0, 0, W - 1, H - 1

    def forward_once(roi_rgb, flip=False):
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
        return np.mean(preds, axis=0)

    p0 = forward_once(roi, flip=False)
    if cfg.USE_TTA:
        p1 = forward_once(roi, flip=True)
        p = 0.5 * (p0 + p1)
    else:
        p = p0

    rw = (xmax2 - xmin2)
    rh = (ymax2 - ymin2)
    x_orig = float(xmin2 + p[0] * rw)
    y_orig = float(ymin2 + p[1] * rh)

    x_orig = float(np.clip(x_orig, 0, W))
    y_orig = float(np.clip(y_orig, 0, H))
    return x_orig, y_orig


def generate_submission(cfg, bbox_ckpts, loc_ckpts, prior):
    """生成提交文件"""
    print("\n加载StageA模型...")
    bbox_models = []
    for p in bbox_ckpts:
        if not os.path.exists(p):
            print(f"⚠️  StageA模型不存在: {p}")
            continue
        ck = torch.load(p, map_location=cfg.DEVICE)
        m = ResNet18BBoxReg(pretrained=False).to(cfg.DEVICE)
        m.load_state_dict(ck["model"])
        m.eval()
        bbox_models.append(m)
        print(f"  ✓ {os.path.basename(p)}")

    print("\n加载StageB-B2模型...")
    loc_models = []
    for p in loc_ckpts:
        if not os.path.exists(p):
            print(f"⚠️  StageB模型不存在: {p}")
            continue
        ck = torch.load(p, map_location=cfg.DEVICE)
        # ✅ 使用EfficientNet-B2加载
        m = EfficientNetB2XYReg(pretrained=False).to(cfg.DEVICE)
        m.load_state_dict(ck["model"])
        m.eval()
        loc_models.append(m)
        print(f"  ✓ {os.path.basename(p)}")

    if len(bbox_models) == 0 or len(loc_models) == 0:
        print("\n❌ 错误：没有找到有效模型！")
        return

    test_ids = list_image_ids(cfg.TEST_DIR)
    rows = []

    print(f"\n开始推理 {len(test_ids)} 张测试图像...")
    for img_id in tqdm(test_ids, desc="Infer"):
        img_path = find_image_path(cfg.TEST_DIR, img_id)
        if img_path is None:
            x, y = (0.0, 0.0)
        else:
            x, y = predict_fovea_one(cfg, bbox_models, loc_models, img_path, prior)

        img_id_int = int(img_id)
        rows.append({"ImageID": f"{img_id_int}_Fovea_X", "value": x})
        rows.append({"ImageID": f"{img_id_int}_Fovea_Y", "value": y})

    df = pd.DataFrame(rows)
    df.to_csv(cfg.SUBMISSION_PATH, index=False)
    print(f"\n✓ 保存提交文件: {cfg.SUBMISSION_PATH}")


# =========================
# Main
# =========================
def main():
    cfg = Config()
    seed_everything(cfg.SEED)

    print("=" * 80)
    print("Upgrade StageB: EffNet-B2 + ROI512 (StageA保持不变)")
    print("=" * 80)
    print(f"Device: {cfg.DEVICE}")
    print(f"ROI_IMG: {cfg.ROI_IMG} (384->512)")
    print(f"ROI_MARGIN: {cfg.ROI_MARGIN}")
    print(f"LOC_BS: {cfg.LOC_BS}, LOC_LR: {cfg.LOC_LR}")
    print("=" * 80)

    train_ids = list_image_ids(cfg.TRAIN_DIR)
    gt = load_gt_dict(cfg.GT_CSV)

    prior = compute_bbox_prior(cfg, train_ids)
    print(f"\nPrior ROI: {prior}")

    # ====== StageA: 直接使用已训练好的模型（不重训）======
    print("\n查找已有StageA模型...")
    bbox_ckpts = []
    for fold in range(1, cfg.KFOLD_SPLITS + 1):
        p = os.path.join(cfg.CKPT_DIR, f"stageA_best_fold{fold}.pth")
        if os.path.exists(p):
            bbox_ckpts.append(p)
            print(f"  ✓ fold{fold}: {os.path.basename(p)}")
    
    if len(bbox_ckpts) == 0:
        print("\n❌ 错误：未找到StageA模型！请确认以下文件存在：")
        print(f"   {cfg.CKPT_DIR}/stageA_best_fold*.pth")
        return
    
    print(f"\n找到 {len(bbox_ckpts)} 个StageA模型，将重用")

    # ====== StageB: 训练新的B2模型 ======
    print("\n开始训练StageB (EfficientNet-B2 + ROI512)...")
    loc_ckpts = train_stageB_fovea(cfg, train_ids, gt, prior)

    # ====== 生成提交 ======
    generate_submission(cfg, bbox_ckpts, loc_ckpts, prior)

    print("\n" + "=" * 80)
    print("完成！改动说明：")
    print("  1. StageB模型：EfficientNet-B0 -> EfficientNet-B2")
    print("  2. ROI分辨率：384 -> 512")
    print("  3. Loss函数：0.7*SmoothL1 + 0.3*MSE")
    print("  4. 训练参数：lr=1.5e-4, epochs=140, patience=22")
    print("\n下一步：提交 submission_stageB_enhanced.csv 查看分数")
    print("=" * 80)


if __name__ == "__main__":
    main()
