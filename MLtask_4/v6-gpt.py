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
    DATA_ROOT = r"e:\MLtask_4\detection"  # <<< 改这里（包含 train/test/train_location）
    TRAIN_DIR = os.path.join(DATA_ROOT, "train")
    TEST_DIR = os.path.join(DATA_ROOT, "test")
    LOC_DIR = os.path.join(DATA_ROOT, "train_location")
    GT_CSV = os.path.join(DATA_ROOT, "fovea_localization_train_GT.csv")

    OUT_DIR = r"e:\MLtask_4\output_best_roi_two_stage"  # <<< 改这里
    CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
    SUBMISSION_PATH = os.path.join(OUT_DIR, "submission.csv")

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SEED = 42

    # ---- CV ----
    KFOLD_SPLITS = 3          # 默认3折更快；想更极限改5
    ENSEMBLE_TOPK = 3         # 用最好的K个fold模型做集成

    # ---- Stage A (bbox reg) ----
    DET_IMG = 512
    DET_EPOCHS = 60
    DET_BS = 8
    DET_LR = 2e-4
    DET_WD = 1e-4
    DET_PATIENCE = 12

    # ---- Stage B (fovea reg in ROI) ----
    ROI_IMG = 384
    ROI_MARGIN = 0.25         # ROI外扩比例（强烈推荐0.2~0.35）
    LOC_EPOCHS = 120
    LOC_BS = 8
    LOC_LR = 2e-4
    LOC_WD = 1e-4
    LOC_PATIENCE = 18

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


def augment_light(cfg, img, x=None, y=None, mode="xy"):
    """Light aug with correct label transform for either (x,y) or bbox cxcywh (all in pixel space of resized image)."""
    H, W = img.shape[:2]

    # hflip
    if random.random() < cfg.AUG_HFLIP:
        img = cv2.flip(img, 1)
        if x is not None:
            if mode == "xy":
                x = (W - 1) - x
            else:  # bbox: x is cx
                x = (W - 1) - x

    # small rotation around center (affects x,y only; bbox reg uses mild rotation too but approx ok)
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
        H, W = rgb.shape[:2]
        b = parse_xml_bbox(xml)
        if b is None:
            continue
        # map bbox into pad-square coords
        sq, (pad_left, pad_top, sq_size, _, _) = pad_to_square(rgb)
        xmin, ymin, xmax, ymax = b
        xmin += pad_left; xmax += pad_left
        ymin += pad_top;  ymax += pad_top
        cx, cy, bw, bh = bbox_to_cxcywh([xmin, ymin, xmax, ymax])
        vals.append([cx / sq_size, cy / sq_size, bw / sq_size, bh / sq_size])

    vals = np.array(vals, dtype=np.float32)
    if len(vals) == 0:
        # fallback
        return {"cx": 0.5, "cy": 0.5, "bw": 0.8, "bh": 0.8}
    m = vals.mean(axis=0)
    return {"cx": float(m[0]), "cy": float(m[1]), "bw": float(m[2]), "bh": float(m[3])}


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
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        sq, (pad_left, pad_top, sq_size, _, _) = pad_to_square(rgb)
        sq_rs = cv2.resize(sq, (cfg.DET_IMG, cfg.DET_IMG), interpolation=cv2.INTER_LINEAR)
        scale = cfg.DET_IMG / sq_size

        b = parse_xml_bbox(xml_path)
        if b is None:
            # shouldn't happen normally
            # use whole image as bbox
            xmin, ymin, xmax, ymax = 0, 0, sq_size - 1, sq_size - 1
        else:
            xmin, ymin, xmax, ymax = b
            xmin += pad_left; xmax += pad_left
            ymin += pad_top;  ymax += pad_top

        # scale bbox to resized square space
        xmin *= scale; xmax *= scale
        ymin *= scale; ymax *= scale
        cx, cy, bw, bh = bbox_to_cxcywh([xmin, ymin, xmax, ymax])

        if self.is_train:
            # light aug; bbox center transforms approx ok
            sq_rs, cx, cy = augment_light(cfg, sq_rs, cx, cy, mode="bbox")

        img_t = torch.from_numpy(normalize_rgb(sq_rs)).float()

        # normalized bbox targets in [0,1]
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
        """
        bbox_source:
          - "xml": training uses XML bbox
          - "pred": use predicted bbox (e.g., for validation consistency or debug)
        """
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
            # pred bbox in original coords
            return self.bbox_pred[img_id]

        # default xml
        xml = os.path.join(cfg.LOC_DIR, f"{img_id}.xml")
        b = parse_xml_bbox(xml)
        if b is not None:
            return b

        # fallback to prior (normalized in pad-square) mapped to orig
        if self.prior is None:
            # whole image
            return [0, 0, W - 1, H - 1]

        sq, (pad_left, pad_top, sq_size, _, _) = pad_to_square(rgb)
        cx = self.prior["cx"] * sq_size
        cy = self.prior["cy"] * sq_size
        bw = self.prior["bw"] * sq_size
        bh = self.prior["bh"] * sq_size
        xmin, ymin, xmax, ymax = cxcywh_to_xyxy(cx, cy, bw, bh)
        # map back to orig: subtract padding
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

        # get bbox in original coords
        xmin, ymin, xmax, ymax = self._get_bbox_xyxy_orig(img_id, rgb)

        # expand margin
        cx, cy, bw, bh = bbox_to_cxcywh([xmin, ymin, xmax, ymax])
        bw2 = bw * (1.0 + cfg.ROI_MARGIN)
        bh2 = bh * (1.0 + cfg.ROI_MARGIN)
        xmin2, ymin2, xmax2, ymax2 = cxcywh_to_xyxy(cx, cy, bw2, bh2)
        xmin2, ymin2, xmax2, ymax2 = clip_xyxy(xmin2, ymin2, xmax2, ymax2, W, H)

        # crop ROI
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
            roi_rs, x_in, y_in = augment_light(cfg, roi_rs, x_in, y_in, mode="xy")

        img_t = torch.from_numpy(normalize_rgb(roi_rs)).float()

        # normalized target in [0,1]
        tgt = torch.tensor([x_in / (cfg.ROI_IMG - 1), y_in / (cfg.ROI_IMG - 1)], dtype=torch.float32)

        # meta to restore back to original coords at inference time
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
        out = torch.sigmoid(out)  # [0,1]
        return out


class EfficientNetB0XYReg(nn.Module):
    """Predict fovea (x,y) in [0,1] inside ROI"""
    def __init__(self, pretrained=True):
        super().__init__()
        m = models.efficientnet_b0(pretrained=pretrained)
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
        out = torch.sigmoid(out)  # [0,1]
        return out


# =========================
# Train helpers
# =========================
def train_epoch(model, loader, opt, scaler, loss_fn, device, amp=True):
    model.train()
    total = 0.0
    n = 0
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["target"].to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=(amp and device.startswith("cuda"))):
            pred = model(x)
            loss = loss_fn(pred, y)

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        total += float(loss.item()) * x.size(0)
        n += x.size(0)
    return total / max(n, 1)


@torch.no_grad()
def eval_bbox_mse(cfg, model, val_ids, device):
    """Evaluate bbox reg by comparing center distance in resized DET space (rough metric)."""
    model.eval()
    ds = BBoxRegDataset(cfg, val_ids, is_train=False)
    mse = 0.0
    cnt = 0
    for i in range(len(ds)):
        item = ds[i]
        x = item["image"].unsqueeze(0).to(device)
        gt = item["bbox"].cpu().numpy()
        pred = model(x)[0].detach().cpu().numpy()
        # center error only (scaled to DET pixels)
        cx_gt = gt[0] * (cfg.DET_IMG - 1)
        cy_gt = gt[1] * (cfg.DET_IMG - 1)
        cx_pr = pred[0] * (cfg.DET_IMG - 1)
        cy_pr = pred[1] * (cfg.DET_IMG - 1)
        mse += ((cx_gt - cx_pr) ** 2 + (cy_gt - cy_pr) ** 2) / 2.0
        cnt += 1
    return mse / max(cnt, 1)


@torch.no_grad()
def eval_fovea_mse(cfg, model, val_ids, gt_dict, prior, device):
    """Evaluate fovea location on original pixels using XML ROI (train-like)."""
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

        # pred in ROI resized coords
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

    for fold, (tr_idx, va_idx) in enumerate(kf.split(train_ids), start=1):
        tr_ids = [train_ids[i] for i in tr_idx]
        va_ids = [train_ids[i] for i in va_idx]

        model = ResNet18BBoxReg(pretrained=True).to(device)
        opt = optim.AdamW(model.parameters(), lr=cfg.DET_LR, weight_decay=cfg.DET_WD)
        sch = CosineAnnealingLR(opt, T_max=cfg.DET_EPOCHS, eta_min=1e-6)
        loss_fn = nn.SmoothL1Loss()
        scaler = torch.cuda.amp.GradScaler(enabled=(cfg.AMP and device.startswith("cuda")))

        tr_ds = BBoxRegDataset(cfg, tr_ids, is_train=True)
        tr_loader = DataLoader(tr_ds, batch_size=cfg.DET_BS, shuffle=True,
                               num_workers=cfg.NUM_WORKERS, pin_memory=True, drop_last=True)

        best = 1e18
        bad = 0
        ckpt_path = os.path.join(cfg.CKPT_DIR, f"stageA_best_fold{fold}.pth")

        for ep in range(1, cfg.DET_EPOCHS + 1):
            # adapt loader keys
            for_batch = []
            # lightweight wrapper: create a generator mapping to common keys
            # (avoid rewriting train_epoch)
            # We'll just do loop inline for speed/clarity:
            model.train()
            total = 0.0
            n = 0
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
                torch.save({"model": model.state_dict()}, ckpt_path)
                print(f"  ✓ Save best: {best:.2f}")
            else:
                bad += 1
                if bad >= cfg.DET_PATIENCE:
                    print(f"  Early stop (patience={cfg.DET_PATIENCE})")
                    break

        ckpts.append((ckpt_path, best))

    ckpts = sorted(ckpts, key=lambda x: x[1])
    use_paths = [p for p, _ in ckpts[:cfg.ENSEMBLE_TOPK]]
    print("[StageA] Use ckpts:", use_paths)
    return use_paths


@torch.no_grad()
def predict_bbox_one(cfg, models_list, rgb, prior):
    """
    Predict bbox in original coords for a given image rgb.
    If prediction seems degenerate, fallback to prior.
    """
    H, W = rgb.shape[:2]
    sq, (pad_left, pad_top, sq_size, _, _) = pad_to_square(rgb)
    sq_rs = cv2.resize(sq, (cfg.DET_IMG, cfg.DET_IMG), interpolation=cv2.INTER_LINEAR)
    x = torch.from_numpy(normalize_rgb(sq_rs)).float().unsqueeze(0).to(cfg.DEVICE)

    preds = []
    for m in models_list:
        out = m(x)[0].detach().cpu().numpy()  # [cx,cy,bw,bh] in [0,1] for DET space
        preds.append(out)
    p = np.mean(preds, axis=0)

    # sanity clamp
    cx_n, cy_n, bw_n, bh_n = [float(np.clip(v, 0.02, 0.98)) for v in p]
    # fallback if too tiny/too huge
    if bw_n < 0.05 or bh_n < 0.05 or bw_n > 0.98 or bh_n > 0.98:
        cx_n, cy_n, bw_n, bh_n = prior["cx"], prior["cy"], prior["bw"], prior["bh"]

    # map from DET normalized -> pad-square pixels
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

    # map to original coords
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
    print("Stage B: ROI fovea regression (EffNet-B0) from ROI -> (x,y)")
    print("=" * 70)

    kf = KFold(n_splits=cfg.KFOLD_SPLITS, shuffle=True, random_state=cfg.SEED)
    ckpts = []

    for fold, (tr_idx, va_idx) in enumerate(kf.split(train_ids), start=1):
        tr_ids = [train_ids[i] for i in tr_idx]
        va_ids = [train_ids[i] for i in va_idx]

        model = EfficientNetB0XYReg(pretrained=True).to(device)
        opt = optim.AdamW(model.parameters(), lr=cfg.LOC_LR, weight_decay=cfg.LOC_WD)
        sch = CosineAnnealingLR(opt, T_max=cfg.LOC_EPOCHS, eta_min=1e-6)
        loss_fn = nn.SmoothL1Loss()
        scaler = torch.cuda.amp.GradScaler(enabled=(cfg.AMP and device.startswith("cuda")))

        tr_ds = ROIRegDataset(cfg, tr_ids, gt_dict, bbox_source="xml", prior=prior, is_train=True)
        tr_loader = DataLoader(tr_ds, batch_size=cfg.LOC_BS, shuffle=True,
                               num_workers=cfg.NUM_WORKERS, pin_memory=True, drop_last=True)

        best = 1e18
        bad = 0
        ckpt_path = os.path.join(cfg.CKPT_DIR, f"stageB_best_fold{fold}.pth")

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
            print(f"[StageB Fold {fold}] Ep {ep:03d} | TrainLoss {tr_loss:.4f} | ValMSE {val_mse:.3f}")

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
    print("[StageB] Use ckpts:", use_paths)
    return use_paths


@torch.no_grad()
def predict_fovea_one(cfg, bbox_models, loc_models, img_path, prior):
    bgr = cv2.imread(img_path)
    if bgr is None:
        return (0.0, 0.0)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    H, W = rgb.shape[:2]

    # Stage A: bbox
    bbox = predict_bbox_one(cfg, bbox_models, rgb, prior)
    xmin, ymin, xmax, ymax = bbox

    # expand ROI
    cx, cy, bw, bh = bbox_to_cxcywh([xmin, ymin, xmax, ymax])
    bw2 = bw * (1.0 + cfg.ROI_MARGIN)
    bh2 = bh * (1.0 + cfg.ROI_MARGIN)
    xmin2, ymin2, xmax2, ymax2 = cxcywh_to_xyxy(cx, cy, bw2, bh2)
    xmin2, ymin2, xmax2, ymax2 = clip_xyxy(xmin2, ymin2, xmax2, ymax2, W, H)

    roi = rgb[int(ymin2):int(ymax2), int(xmin2):int(xmax2)]
    if roi.size == 0:
        roi = rgb.copy()
        xmin2, ymin2, xmax2, ymax2 = 0, 0, W - 1, H - 1

    # TTA + ensemble
    def forward_once(roi_rgb, flip=False):
        rr = cv2.resize(roi_rgb, (cfg.ROI_IMG, cfg.ROI_IMG), interpolation=cv2.INTER_LINEAR)
        if flip:
            rr = cv2.flip(rr, 1)
        x = torch.from_numpy(normalize_rgb(rr)).float().unsqueeze(0).to(cfg.DEVICE)
        preds = []
        for m in loc_models:
            p = m(x)[0].detach().cpu().numpy()  # [0,1]
            if flip:
                p[0] = 1.0 - p[0]  # unflip x
            preds.append(p)
        return np.mean(preds, axis=0)

    p0 = forward_once(roi, flip=False)
    if cfg.USE_TTA:
        p1 = forward_once(roi, flip=True)
        p = 0.5 * (p0 + p1)
    else:
        p = p0

    # map back to original
    rw = (xmax2 - xmin2)
    rh = (ymax2 - ymin2)
    x_orig = float(xmin2 + p[0] * rw)
    y_orig = float(ymin2 + p[1] * rh)

    x_orig = float(np.clip(x_orig, 0, W))
    y_orig = float(np.clip(y_orig, 0, H))
    return x_orig, y_orig


def generate_submission(cfg, bbox_ckpts, loc_ckpts, prior):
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
        m = EfficientNetB0XYReg(pretrained=False).to(cfg.DEVICE)
        m.load_state_dict(ck["model"])
        m.eval()
        loc_models.append(m)

    test_ids = list_image_ids(cfg.TEST_DIR)
    rows = []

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
    print(f"✓ saved submission: {cfg.SUBMISSION_PATH}")


# =========================
# Main
# =========================
def main():
    cfg = Config()
    seed_everything(cfg.SEED)

    print("=" * 72)
    print("BEST ROI Two-Stage: StageA bbox-reg (ResNet18) + StageB ROI xy-reg (EffNetB0)")
    print("Device:", cfg.DEVICE)
    print(f"Folds={cfg.KFOLD_SPLITS}, DET_IMG={cfg.DET_IMG}, ROI_IMG={cfg.ROI_IMG}, ROI_MARGIN={cfg.ROI_MARGIN}")
    print("=" * 72)

    train_ids = list_image_ids(cfg.TRAIN_DIR)
    gt = load_gt_dict(cfg.GT_CSV)

    # compute bbox prior (for stability)
    prior = compute_bbox_prior(cfg, train_ids)
    print("Prior ROI (normalized in pad-square):", prior)

    # Stage A
    bbox_ckpts = train_stageA_bbox(cfg, train_ids)

    # Stage B
    loc_ckpts = train_stageB_fovea(cfg, train_ids, gt, prior)

    # Submission
    generate_submission(cfg, bbox_ckpts, loc_ckpts, prior)

    print("=" * 72)
    print("Done.")
    print("=" * 72)


if __name__ == "__main__":
    main()