"""
predict_only.py
仅预测脚本 - 适配 ResNet34UNet(1通道) 训练权重（best_fold*.pt）

输出：
1) OUT_DIR/image/*.png  (血管=255，背景=0)
2) OUT_DIR/submission.csv (RLE 列优先 Fortran order，编码白色血管区域)

和之前区别：
- 删掉了所有“强制连通”的逻辑（端点直线补线、A* 接主干等）
- 只用滞后阈值 + 轻量后处理，尽量避免直线乱连
"""

import sys
from pathlib import Path
from typing import List, Dict

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from torchvision.models import ResNet34_Weights
import torchvision.transforms.functional as TF

# ---------- Optional deps ----------
try:
    from scipy import ndimage
    SCIPY_OK = True
except Exception:
    SCIPY_OK = False

try:
    from skimage.morphology import (
        remove_small_objects, remove_small_holes, disk, opening
    )
    SKIMAGE_OK = True
except Exception:
    SKIMAGE_OK = False


# ==================== Config ====================
class Config:
    BASE_DIR = r"E:\MLtask_5\segmentation"
    MODEL_DIR = r"E:\MLtask_5\output-v8"   # 改成你现在的模型目录
    OUT_DIR   = r"E:\MLtask_5\output-v8"   # 预测输出目录

    MODEL_NAMES = [
        "best_fold0.pt",
        "best_fold1.pt",
        "best_fold2.pt",
        "best_fold3.pt",
        "best_fold4.pt",
    ]

    IMG_SIZE = 512
    BATCH_SIZE = 1

    # ---- 推理增强 ----
    USE_TTA = True
    USE_MULTISCALE = False
    MULTISCALE_SIZES = [480, 512, 544]

    # ---- 二值化（只保细，不强连通） ----
    USE_HYSTERESIS = True         # 用滞后阈值；False 时是简单 >0.5
    TH_LOW  = 0.35
    TH_HIGH = 0.55

    # 可选：自适应高阈值（在特别淡的细血管图上有时更稳）
    USE_ADAPTIVE_HIGH = False
    ADAPTIVE_HIGH_PERCENTILE = 98.5
    ADAPTIVE_LOW_GAP = 0.18       # TH_LOW = TH_HIGH - gap

    # ---- 后处理（很轻，避免增粗与乱连） ----
    USE_POSTPROCESS = True
    MIN_OBJ_SIZE = 10             # 去掉非常小的噪点
    HOLE_AREA_TH = 20             # 填小孔
    OPEN_DISK = 1                 # 轻微 opening，去毛刺，不做 close


# ==================== Utils ====================
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def list_files_recursive(root: Path, exts=IMG_EXTS) -> List[Path]:
    files = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            files.append(p)
    return sorted(files)


def rle_encode_fortran(mask01: np.ndarray) -> str:
    """
    RLE：列优先(Fortran order)，从1开始
    mask01: 2D, 1 表示需要编码的区域（这里：血管=白）
    """
    if mask01.ndim != 2:
        raise ValueError("mask01 must be 2D")
    pixels = mask01.T.flatten()  # Fortran 顺序
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(map(str, runs))


def hysteresis_binarize(prob: np.ndarray, th_low: float, th_high: float) -> np.ndarray:
    """
    滞后阈值：
    - prob >= th_high 的像素作为“强种子”
    - prob >= th_low 的像素作为“候选”
    - 保留与强种子连通的候选像素
    """
    if not SCIPY_OK:
        # 没 scipy 就退化成简单阈值
        return (prob > 0.5).astype(np.uint8)

    strong = prob >= th_high
    weak   = prob >= th_low

    labels, n = ndimage.label(weak)
    if n == 0:
        return np.zeros_like(prob, dtype=np.uint8)

    keep = np.unique(labels[strong])
    keep = keep[keep != 0]
    out = np.isin(labels, keep)
    return out.astype(np.uint8)


def postprocess(vessel01: np.ndarray, cfg: Config) -> np.ndarray:
    """
    轻量后处理：
    1) 去小噪点
    2) 填小孔
    3) 小 opening 去毛刺
    不做 close / skeleton / A*，避免直线乱连和增粗
    """
    if not SKIMAGE_OK:
        return vessel01

    v = vessel01.astype(bool)
    v = remove_small_objects(v, min_size=cfg.MIN_OBJ_SIZE)
    v = remove_small_holes(v, area_threshold=cfg.HOLE_AREA_TH)
    if cfg.OPEN_DISK > 0:
        v = opening(v, disk(cfg.OPEN_DISK))
    return v.astype(np.uint8)


# ==================== Dataset ====================
class TestDataset(Dataset):
    """
    与训练保持一致：
    - 灰度
    - resize 到 IMG_SIZE
    - normalize mean=0.5, std=0.5
    返回 orig_h/orig_w 为整数，避免 DataLoader 拆 tuple 出 bug
    """
    def __init__(self, img_paths: List[Path], img_size: int = 512):
        self.img_paths = img_paths
        self.img_size = img_size
        self.mean = 0.5
        self.std = 0.5

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx: int):
        img_path = self.img_paths[idx]
        img = Image.open(img_path).convert("L")
        orig_w, orig_h = img.size  # 注意 PIL 是 (W,H)

        img = TF.resize(
            img,
            (self.img_size, self.img_size),
            interpolation=TF.InterpolationMode.BILINEAR
        )
        img_t = TF.to_tensor(img)
        img_t = TF.normalize(img_t, [self.mean], [self.std])

        return {
            "image": img_t,
            "img_path": str(img_path),
            "orig_h": orig_h,
            "orig_w": orig_w,
        }


# ==================== Model: ResNet34UNet 1ch ====================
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
            # 从 RGB conv1 平均到单通道上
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
        x0 = self.enc0(x)
        x1 = self.enc1(self.pool(x0))
        x2 = self.enc2(x1)
        x3 = self.enc3(x2)
        x4 = self.enc4(x3)

        c = self.center(x4)
        d4 = self.dec4(c, x4)
        d3 = self.dec3(d4, x3)
        d2 = self.dec2(d3, x2)
        d1 = self.dec1(d2, x1)

        out = F.interpolate(d1, scale_factor=2.0, mode="bilinear", align_corners=False)
        out = self.head(out)
        out = F.interpolate(out, scale_factor=2.0, mode="bilinear", align_corners=False)
        return out


# ==================== Predict core ====================
@torch.no_grad()
def predict_one_model(model, img, device, cfg: Config):
    """
    单模型 + 可选 TTA、多尺度，输出概率图 [1,1,H,W]
    """
    model.eval()
    img = img.to(device)

    def forward(x):
        return torch.sigmoid(model(x))

    probs = []

    # 多尺度
    if cfg.USE_MULTISCALE:
        for s in cfg.MULTISCALE_SIZES:
            x = F.interpolate(img, size=(s, s), mode="bilinear", align_corners=False)
            p = forward(x)
            p = F.interpolate(p, size=img.shape[-2:], mode="bilinear", align_corners=False)
            probs.append(p)
    else:
        probs.append(forward(img))

    # TTA
    if cfg.USE_TTA:
        # hflip
        x = torch.flip(img, dims=[3])
        probs.append(torch.flip(forward(x), dims=[3]))
        # vflip
        x = torch.flip(img, dims=[2])
        probs.append(torch.flip(forward(x), dims=[2]))
        # hvflip
        x = torch.flip(img, dims=[2, 3])
        probs.append(torch.flip(forward(x), dims=[2, 3]))

    prob = torch.stack(probs, dim=0).mean(dim=0)  # [1,1,H,W]
    return prob


# ==================== Main ====================
def main():
    cfg = Config()

    base = Path(cfg.BASE_DIR)
    model_dir = Path(cfg.MODEL_DIR)
    out_dir = Path(cfg.OUT_DIR)
    test_dir = base / "test" / "image"

    print(f"[Info] BASE_DIR : {base}")
    print(f"[Info] MODEL_DIR: {model_dir}")
    print(f"[Info] TEST_DIR : {test_dir}")
    print(f"[Info] OUT_DIR  : {out_dir}")
    print(f"[Info] SCIPY_OK={SCIPY_OK}  SKIMAGE_OK={SKIMAGE_OK}")

    if not test_dir.exists():
        raise FileNotFoundError(f"测试目录不存在: {test_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    pred_mask_dir = out_dir / "image"
    pred_mask_dir.mkdir(parents=True, exist_ok=True)

    test_imgs = list_files_recursive(test_dir)
    if len(test_imgs) == 0:
        raise RuntimeError(f"未找到测试图像: {test_dir}")
    print(f"[Info] 测试图像数量: {len(test_imgs)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Info] device: {device}")
    if device.type == "cuda":
        print(f"[Info] GPU: {torch.cuda.get_device_name(0)}")

    # ---------- 加载模型 ----------
    print("\n" + "=" * 60)
    print("加载训练好的 ResNet34UNet 权重")
    print("=" * 60)

    models_list = []
    for name in cfg.MODEL_NAMES:
        path = model_dir / name
        if not path.exists():
            print(f"[Warn] 权重不存在，跳过: {path}")
            continue

        m = ResNet34UNet(pretrained=False).to(device)
        ckpt = torch.load(path, map_location=device)
        sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        m.load_state_dict(sd, strict=True)
        m.eval()
        models_list.append(m)
        print(f"[Info] loaded: {name}")

    if len(models_list) == 0:
        raise RuntimeError("没有加载到任何模型，请检查 MODEL_DIR 与 MODEL_NAMES。")

    # ---------- sample_submission 顺序 ----------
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
            print(f"[Warn] 读取 sample_submission.csv 失败: {e}")

    # 测试图像映射
    test_map: Dict[str, Path] = {}
    for p in test_imgs:
        test_map[p.name] = p
        test_map[p.stem] = p

    if ids_order is None:
        ids_order = [p.stem for p in test_imgs]

    test_items = []
    for _id in ids_order:
        if _id in test_map:
            test_items.append(test_map[_id])
        else:
            print(f"[Warn] Id 未匹配到 test 文件: {_id}")

    if len(test_items) != len(ids_order):
        print("[Warn] Id 与 test 文件不完全匹配，改用全部 test 图像")
        test_items = test_imgs
        ids_order = [p.stem for p in test_imgs]

    # DataLoader
    test_ds = TestDataset(test_items, img_size=cfg.IMG_SIZE)
    test_loader = DataLoader(test_ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=0)

    results_id, results_rle = [], []

    print("\n" + "=" * 60)
    print("开始预测")
    print("=" * 60)

    for i, batch in enumerate(test_loader):
        img = batch["image"]  # [1,1,S,S]
        img_path = Path(batch["img_path"][0])

        orig_h = int(batch["orig_h"][0]) if torch.is_tensor(batch["orig_h"]) else int(batch["orig_h"])
        orig_w = int(batch["orig_w"][0]) if torch.is_tensor(batch["orig_w"]) else int(batch["orig_w"])

        # ---------- Ensemble probability ----------
        probs = []
        for m in models_list:
            p = predict_one_model(m, img, device, cfg)
            probs.append(p)
        prob = torch.stack(probs, dim=0).mean(dim=0)  # [1,1,S,S]

        # resize 回原图尺寸
        prob_up = F.interpolate(prob, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
        prob_np = prob_up[0, 0].detach().cpu().numpy().astype(np.float32)

        # ---------- Binarize ----------
        if cfg.USE_HYSTERESIS:
            th_high = cfg.TH_HIGH
            th_low = cfg.TH_LOW
            if cfg.USE_ADAPTIVE_HIGH:
                th_high = float(np.percentile(prob_np, cfg.ADAPTIVE_HIGH_PERCENTILE))
                th_high = max(min(th_high, 0.85), 0.35)
                th_low = max(th_high - cfg.ADAPTIVE_LOW_GAP, 0.05)
            vessel01 = hysteresis_binarize(prob_np, th_low=th_low, th_high=th_high)
        else:
            vessel01 = (prob_np > 0.5).astype(np.uint8)

        # ---------- Postprocess (轻量) ----------
        if cfg.USE_POSTPROCESS:
            vessel01 = postprocess(vessel01, cfg)

        # ---------- 输出 PNG：血管=255，背景=0 ----------
        pred_img = (vessel01 * 255).astype(np.uint8)
        save_path = pred_mask_dir / (img_path.stem + ".png")
        Image.fromarray(pred_img).save(save_path)

        # ---------- RLE：编码白色血管 ----------
        vessel_mask01 = (pred_img == 255).astype(np.uint8)
        rle = rle_encode_fortran(vessel_mask01)

        cur_id = ids_order[i] if i < len(ids_order) else img_path.stem
        results_id.append(cur_id)
        results_rle.append(rle)

        if (i + 1) % 5 == 0 or (i + 1) == len(test_loader):
            print(f"[Predict] {i+1}/{len(test_loader)} saved={save_path.name}")

    # ---------- 写 submission.csv ----------
    print("\n" + "=" * 60)
    print("生成 submission.csv")
    print("=" * 60)
    try:
        import pandas as pd
        sub = pd.DataFrame({"Id": results_id, "Predicted": results_rle})
        sub_path = out_dir / "submission.csv"
        sub.to_csv(sub_path, index=False, encoding="utf-8")
        print(f"[Done] submission.csv: {sub_path}")
        print(f"[Done] PNG dir: {pred_mask_dir}")
    except Exception as e:
        print(f"[Error] 写CSV失败: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()