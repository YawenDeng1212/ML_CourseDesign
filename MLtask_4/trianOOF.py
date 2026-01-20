import os
import random
import warnings

import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
from torch.utils.data import get_worker_info
from sklearn.model_selection import KFold
from torchvision import models
from tqdm import tqdm

warnings.filterwarnings("ignore")


# =========================================================
# Config
# 记得把这里的 BACKBONE / ROI_IMG / SIMCC_SPLIT_RATIO
# 改成你训练 StageB 时用的那一套参数，否则会维度不匹配。
# =========================================================
class Config:
    # 路径
    TRAIN_DIR = r"/kaggle/input/task-4/detection/train"
    GT_CSV = r"/kaggle/input/task-4/detection/fovea_localization_train_GT.csv"
    OUTPUT_DIR = r"/kaggle/working/"

    # 设备 & KFold
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SEED = 42
    FOLDS = 5

    # ========= StageA =========
    STAGEA_IMG = 512
    STAGEA_CKPTS = [
        r"/kaggle/input/task4-1-models-a/checkpoints-A/stageA_best_fold1.pth",
        r"/kaggle/input/task4-1-models-a/checkpoints-A/stageA_best_fold2.pth",
        r"/kaggle/input/task4-1-models-a/checkpoints-A/stageA_best_fold3.pth",
        r"/kaggle/input/task4-1-models-a/checkpoints-A/stageA_best_fold4.pth",
        r"/kaggle/input/task4-1-models-a/checkpoints-A/stageA_best_fold5.pth",
    ]

    # ========= StageB =========
    # ★ 这里一定要和训练 StageB 的配置保持一致 ★
    BACKBONE = "b2"          # 比如你当时用的是 b2
    ROI_IMG = 512            # 比如当时 ROI=512
    SIMCC_SPLIT_RATIO = 2    # 比如当时 bins=ROI_IMG*2

    DROPOUT = 0.2
    INIT_LOGIT_SCALE = 8.0

    # 多 margin 测试
    ROI_MARGIN_TEST_LIST = [0.35, 0.45, 0.55, 0.65, 0.75]
    ROI_MARGIN_TEST_WEIGHTS = [0.1, 0.2, 0.4, 0.2, 0.1]

    # TTA / 暗点 refine / peak-window
    USE_TTA = True
    USE_DARK_REFINE = True
    DARK_RADIUS = 18

    USE_PEAK_WINDOW_IN_EVAL_INFER = True
    PEAK_WINDOW_BINS = 12

    # EMA 推理权重
    USE_EMA_INFER = True

    # tqdm
    TQDM_DYNAMIC_NCOLS = False

    @property
    def OOF_PATH(self):
        return os.path.join(self.OUTPUT_DIR, "train_oof_predictions.csv")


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


def pad_to_square(rgb):
    h, w = rgb.shape[:2]
    s = max(h, w)
    top = (s - h) // 2
    bottom = s - h - top
    left = (s - w) // 2
    right = s - w - left
    sq = cv2.copyMakeBorder(
        rgb, top, bottom, left, right, borderType=cv2.BORDER_REFLECT_101
    )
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


# =========================================================
# StageA model & bbox 预测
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
# ROI helpers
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
# StageB: EfficientNet + SimCC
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
    prob = torch.softmax(logit, dim=1)
    idx = torch.arange(prob.shape[1], device=prob.device, dtype=prob.dtype)
    exp_bins = (prob * idx).sum(dim=1)
    L = prob.shape[1]
    return exp_bins * (roi_img - 1) / (L - 1)


@torch.no_grad()
def simcc_peak_window_expectation_to_roi_px(logit, roi_img: int, win: int = 12):
    prob = torch.softmax(logit, dim=1)
    L = prob.shape[1]
    peak = torch.argmax(prob, dim=1)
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

    exp_bins = torch.stack(outs, dim=0)
    return exp_bins * (roi_img - 1) / (L - 1)


@torch.no_grad()
def stageB_predict_one(cfg, model, roi_rgb, flip=False):
    rr = cv2.resize(roi_rgb, (cfg.ROI_IMG, cfg.ROI_IMG), interpolation=cv2.INTER_LINEAR)
    if flip:
        rr = cv2.flip(rr, 1)
    x = torch.from_numpy(normalize_rgb(rr)).float().unsqueeze(0).to(cfg.DEVICE)
    logx, logy = model(x)

    if cfg.USE_PEAK_WINDOW_IN_EVAL_INFER:
        x_roi = simcc_peak_window_expectation_to_roi_px(
            logx, cfg.ROI_IMG, win=cfg.PEAK_WINDOW_BINS
        )[0].item()
        y_roi = simcc_peak_window_expectation_to_roi_px(
            logy, cfg.ROI_IMG, win=cfg.PEAK_WINDOW_BINS
        )[0].item()
    else:
        x_roi = simcc_expectation_to_roi_px(logx, cfg.ROI_IMG)[0].item()
        y_roi = simcc_expectation_to_roi_px(logy, cfg.ROI_IMG)[0].item()

    if flip:
        x_roi = (cfg.ROI_IMG - 1) - x_roi
    return float(x_roi), float(y_roi)


# =========================================================
# 加载模型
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


def load_stageB_model_for_fold(cfg, ckpt_path, use_ema=True):
    device = cfg.DEVICE
    Lx = cfg.ROI_IMG * cfg.SIMCC_SPLIT_RATIO
    Ly = cfg.ROI_IMG * cfg.SIMCC_SPLIT_RATIO

    ck = torch.load(ckpt_path, map_location=device)
    m = EffSimCC(
        cfg.BACKBONE, Lx, Ly,
        dropout=cfg.DROPOUT,
        pretrained=False,
        init_logit_scale=cfg.INIT_LOGIT_SCALE
    ).to(device)

    if use_ema and isinstance(ck, dict) and ("ema" in ck):
        m.load_state_dict(ck["ema"], strict=True)
    else:
        m.load_state_dict(ck["model"] if isinstance(ck, dict) else ck, strict=True)

    m.eval()
    return m


# =========================================================
# OOF 导出
# =========================================================
@torch.no_grad()
def export_train_oof(cfg, stageA_models, ckpt_paths, out_csv_path):
    """
    导出 train 集的 OOF 预测：
    - 每个样本只用“没见过它的那个 fold 模型”预测
    - 推理流程尽量和 test 一致
    """
    device = cfg.DEVICE
    gt = load_gt_dict(cfg.GT_CSV)
    train_ids = list_image_ids(cfg.TRAIN_DIR)

    kf = KFold(n_splits(cfg.FOLDS), shuffle=True, random_state=cfg.SEED)

    rows = []
    all_dx2, all_dy2 = [], []

    margins = cfg.ROI_MARGIN_TEST_LIST if (cfg.ROI_MARGIN_TEST_LIST and len(cfg.ROI_MARGIN_TEST_LIST) > 0) \
        else [cfg.ROI_MARGIN_TEST]
    weights = cfg.ROI_MARGIN_TEST_WEIGHTS
    if weights is None or len(weights) != len(margins):
        weights = [1.0 / len(margins)] * len(margins)
    ws = np.array(weights, dtype=np.float32)
    ws = ws / (ws.sum() + 1e-9)

    for fold, (tr_idx, va_idx) in enumerate(kf.split(train_ids), start=1):
        va_ids = [train_ids[i] for i in va_idx]
        print(f"[OOF] Fold {fold}: val size = {len(va_ids)}")

        # 1) 对当前 fold 的 StageB 模型
        stageB_model = load_stageB_model_for_fold(
            cfg, ckpt_paths[fold - 1], use_ema=cfg.USE_EMA_INFER
        )

        # 2) 对当前 fold 的 val_ids 预计算 bbox
        bbox_dict_val = precompute_stageA_bboxes(
            cfg, va_ids, cfg.TRAIN_DIR, stageA_models
        )

        # 3) 在 val_ids 上跑一次推理
        pbar = tqdm(va_ids, desc=f"OOF Fold{fold}", dynamic_ncols=cfg.TQDM_DYNAMIC_NCOLS)
        for img_id in pbar:
            img_path = find_image_path(cfg.TRAIN_DIR, img_id)
            bgr = cv2.imread(img_path)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            H0, W0 = rgb.shape[:2]

            bbox = bbox_dict_val.get(img_id, [0.0, 0.0, W0 - 1, H0 - 1])

            xs_m, ys_m = [], []

            for mrg in margins:
                roi, meta = crop_roi_from_bbox(cfg, rgb, bbox, margin=mrg)

                x0, y0 = stageB_predict_one(cfg, stageB_model, roi, flip=False)
                if cfg.USE_TTA:
                    x1, y1 = stageB_predict_one(cfg, stageB_model, roi, flip=True)
                    x0 = 0.5 * (x0 + x1)
                    y0 = 0.5 * (y0 + y1)

                xmin2, ymin2, xmax2, ymax2, W0_, H0_ = meta
                rw = (xmax2 - xmin2)
                rh = (ymax2 - ymin2)
                x_orig = float(xmin2 + (x0 / (cfg.ROI_IMG - 1)) * rw)
                y_orig = float(ymin2 + (y0 / (cfg.ROI_IMG - 1)) * rh)

                xs_m.append(x_orig)
                ys_m.append(y_orig)

            x_pred = float(np.sum(ws * np.array(xs_m)))
            y_pred = float(np.sum(ws * np.array(ys_m)))

            if cfg.USE_DARK_REFINE:
                x_pred, y_pred = refine_with_darkest_point(
                    rgb, x_pred, y_pred, radius=cfg.DARK_RADIUS
                )

            x_pred = float(np.clip(x_pred, 0, W0 - 1))
            y_pred = float(np.clip(y_pred, 0, H0 - 1))

            x_gt, y_gt = gt[img_id]
            dx2 = (x_pred - x_gt) ** 2
            dy2 = (y_pred - y_gt) ** 2

            all_dx2.append(dx2)
            all_dy2.append(dy2)

            rows.append({
                "img_id": img_id,
                "fold": fold,
                "x_gt": x_gt,
                "y_gt": y_gt,
                "x_pred": x_pred,
                "y_pred": y_pred,
                "dx2": dx2,
                "dy2": dy2,
            })

    dx2_arr = np.array(all_dx2, dtype=np.float64)
    dy2_arr = np.array(all_dy2, dtype=np.float64)
    mse_kaggle_like = (dx2_arr.mean() + dy2_arr.mean()) / 2.0

    print(f"[OOF] Kaggle-like MSE on train = {mse_kaggle_like:.2f}")

    df = pd.DataFrame(rows)
    df.to_csv(out_csv_path, index=False)
    print(f"[OOF] Saved train OOF predictions to: {out_csv_path}")


# =========================================================
# Main
# =========================================================
def main():
    cfg = Config()
    seed_everything(cfg.SEED)

    print("Device:", cfg.DEVICE)

    # 1) 加载 StageA 模型
    stageA_models = load_stageA_models(cfg)

    # 2) 填好你训练时的 5 个 StageB ckpt 路径
    #    比如你之前训练时是保存到 /kaggle/working/checkpoints/stageB_simcc_foldX.pth
    CKPT_PATHS = [
        r"/kaggle/input/your-stageb-models/stageB_simcc_fold1.pth",
        r"/kaggle/input/your-stageb-models/stageB_simcc_fold2.pth",
        r"/kaggle/input/your-stageb-models/stageB_simcc_fold3.pth",
        r"/kaggle/input/your-stageb-models/stageB_simcc_fold4.pth",
        r"/kaggle/input/your-stageb-models/stageB_simcc_fold5.pth",
    ]

    assert len(CKPT_PATHS) == cfg.FOLDS, "CKPT_PATHS 数量必须等于 FOLDS"

    export_train_oof(cfg, stageA_models, CKPT_PATHS, cfg.OOF_PATH)


if __name__ == "__main__":
    main()