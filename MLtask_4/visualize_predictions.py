"""
可视化中央凹定位结果

使用方法：
1. 在训练集上可视化：查看预测点和GT点的偏差
2. 在测试集上可视化：查看预测点是否合理

运行后会在output_best_roi_two_stage/visualizations/目录生成标注图
"""

import os
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm
import xml.etree.ElementTree as ET

import torchvision.models as models


# =========================
# Config（和训练脚本保持一致）
# =========================
class Config:
    DATA_ROOT = r"e:\MLtask_4\detection"
    TRAIN_DIR = os.path.join(DATA_ROOT, "train")
    TEST_DIR = os.path.join(DATA_ROOT, "test")
    LOC_DIR = os.path.join(DATA_ROOT, "train_location")
    GT_CSV = os.path.join(DATA_ROOT, "fovea_localization_train_GT.csv")

    OUT_DIR = r"e:\MLtask_4\output_best_roi_two_stage"
    CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
    VIS_DIR = os.path.join(OUT_DIR, "visualizations")  # 可视化输出目录
    
    SUBMISSION_PATH = os.path.join(OUT_DIR, "submission_stageB_enhanced.csv")  # 或其他submission

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # StageA
    DET_IMG = 512

    # StageB（根据你实际使用的版本选择）
    ROI_IMG = 512    # 如果用v6-gpt-stageB-enhanced.py
    # ROI_IMG = 384  # 如果用v6-gpt.py或v6-gpt-infer-enhanced.py
    ROI_MARGIN = 0.25

    USE_TTA = True

    def __init__(self):
        os.makedirs(self.VIS_DIR, exist_ok=True)


# =========================
# 模型定义（和训练脚本一致）
# =========================
class ResNet18BBoxReg(nn.Module):
    def __init__(self, pretrained=False):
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
        out = torch.sigmoid(out)
        return out


class EfficientNetB0XYReg(nn.Module):
    def __init__(self, pretrained=False):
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
        out = torch.sigmoid(out)
        return out


class EfficientNetB2XYReg(nn.Module):
    """StageB-enhanced版本使用B2"""
    def __init__(self, pretrained=False):
        super().__init__()
        m = models.efficientnet_b2(pretrained=pretrained)
        in_f = m.classifier[1].in_features  # 1408
        m.classifier = nn.Identity()
        self.backbone = m
        self.head = nn.Sequential(
            nn.Linear(in_f, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 2)
        )

    def forward(self, x):
        feat = self.backbone(x)
        out = self.head(feat)
        out = torch.sigmoid(out)
        return out


# =========================
# Utils（复用训练脚本逻辑）
# =========================
def pad_to_square(image_rgb):
    h, w = image_rgb.shape[:2]
    s = max(h, w)
    top = (s - h) // 2
    bottom = s - h - top
    left = (s - w) // 2
    right = s - w - left
    sq = cv2.copyMakeBorder(image_rgb, top, bottom, left, right, borderType=cv2.BORDER_REFLECT_101)
    return sq, (left, top, s, w, h)


def normalize_rgb(img_rgb: np.ndarray):
    img = img_rgb.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    img = (img - mean) / std
    img = np.transpose(img, (2, 0, 1))
    return img


def parse_xml_bbox(xml_path):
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


def compute_bbox_prior(cfg, train_ids):
    """计算bbox先验（和训练脚本一致）"""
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
# 推理函数（复用训练脚本）
# =========================
@torch.no_grad()
def predict_bbox_one(cfg, models_list, rgb, prior):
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
        return (0.0, 0.0), None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    H, W = rgb.shape[:2]

    # StageA: bbox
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

    # StageB: fovea in ROI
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

    # 返回预测点和ROI信息（用于可视化）
    roi_info = {
        "bbox": bbox,
        "roi_expanded": [xmin2, ymin2, xmax2, ymax2]
    }
    return (x_orig, y_orig), roi_info


# =========================
# 可视化函数
# =========================
def draw_prediction(img_bgr, pred_xy, gt_xy=None, roi_info=None, img_id=""):
    """
    在图像上绘制预测结果
    
    Args:
        img_bgr: 原始BGR图像
        pred_xy: (x, y) 预测的fovea坐标
        gt_xy: (x, y) GT坐标（如果有）
        roi_info: dict, 包含bbox和roi信息
        img_id: 图像ID
    
    Returns:
        vis_img: 标注后的BGR图像
    """
    vis = img_bgr.copy()
    H, W = vis.shape[:2]
    
    # 绘制ROI区域（如果有）
    if roi_info is not None:
        # StageA预测的bbox（绿色）
        bbox = roi_info["bbox"]
        xmin, ymin, xmax, ymax = [int(v) for v in bbox]
        cv2.rectangle(vis, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
        cv2.putText(vis, "StageA bbox", (xmin, ymin - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # 扩展后的ROI（黄色虚线）
        roi_exp = roi_info["roi_expanded"]
        xmin2, ymin2, xmax2, ymax2 = [int(v) for v in roi_exp]
        # 绘制虚线效果（每10像素画一段）
        for i in range(xmin2, xmax2, 20):
            cv2.line(vis, (i, ymin2), (min(i+10, xmax2), ymin2), (0, 255, 255), 2)
            cv2.line(vis, (i, ymax2), (min(i+10, xmax2), ymax2), (0, 255, 255), 2)
        for i in range(ymin2, ymax2, 20):
            cv2.line(vis, (xmin2, i), (xmin2, min(i+10, ymax2)), (0, 255, 255), 2)
            cv2.line(vis, (xmax2, i), (xmax2, min(i+10, ymax2)), (0, 255, 255), 2)
        cv2.putText(vis, "ROI (expanded)", (xmin2, ymin2 - 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    
    # 绘制预测点（红色十字）
    px, py = int(pred_xy[0]), int(pred_xy[1])
    cross_size = 15
    cv2.line(vis, (px - cross_size, py), (px + cross_size, py), (0, 0, 255), 3)
    cv2.line(vis, (px, py - cross_size), (px, py + cross_size), (0, 0, 255), 3)
    cv2.circle(vis, (px, py), 5, (0, 0, 255), -1)
    cv2.putText(vis, f"Pred ({px},{py})", (px + 20, py - 20), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    
    # 绘制GT点（蓝色十字，如果有）
    if gt_xy is not None:
        gx, gy = int(gt_xy[0]), int(gt_xy[1])
        cv2.line(vis, (gx - cross_size, gy), (gx + cross_size, gy), (255, 0, 0), 3)
        cv2.line(vis, (gx, gy - cross_size), (gx, gy + cross_size), (255, 0, 0), 3)
        cv2.circle(vis, (gx, gy), 5, (255, 0, 0), -1)
        cv2.putText(vis, f"GT ({gx},{gy})", (gx + 20, gy + 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        
        # 计算并显示误差
        dist = np.sqrt((px - gx)**2 + (py - gy)**2)
        mse = ((px - gx)**2 + (py - gy)**2) / 2.0
        cv2.line(vis, (px, py), (gx, gy), (255, 255, 0), 2)
        mid_x, mid_y = (px + gx) // 2, (py + gy) // 2
        cv2.putText(vis, f"Dist: {dist:.1f}px", (mid_x, mid_y - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
        cv2.putText(vis, f"MSE: {mse:.1f}", (mid_x, mid_y + 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
    
    # 添加图像ID标题
    cv2.putText(vis, f"Image: {img_id}", (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    
    return vis


def visualize_train_set(cfg, bbox_models, loc_models, prior, gt_dict, max_samples=20):
    """可视化训练集预测结果"""
    print(f"\n可视化训练集（前{max_samples}张）...")
    
    train_ids = sorted([f.split('.')[0] for f in os.listdir(cfg.TRAIN_DIR) 
                       if f.lower().endswith(('.jpg', '.png'))])
    train_ids = train_ids[:max_samples]
    
    total_mse = 0.0
    
    for img_id in tqdm(train_ids, desc="Train"):
        img_path = find_image_path(cfg.TRAIN_DIR, img_id)
        if img_path is None:
            continue
        
        bgr = cv2.imread(img_path)
        if bgr is None:
            continue
        
        # 预测
        pred_xy, roi_info = predict_fovea_one(cfg, bbox_models, loc_models, img_path, prior)
        
        # GT
        gt_xy = gt_dict.get(img_id, None)
        
        # 可视化
        vis = draw_prediction(bgr, pred_xy, gt_xy, roi_info, img_id)
        
        # 保存
        out_path = os.path.join(cfg.VIS_DIR, f"train_{img_id}.jpg")
        cv2.imwrite(out_path, vis)
        
        # 统计
        if gt_xy is not None:
            mse = ((pred_xy[0] - gt_xy[0])**2 + (pred_xy[1] - gt_xy[1])**2) / 2.0
            total_mse += mse
    
    avg_mse = total_mse / len(train_ids)
    print(f"✓ 训练集平均MSE: {avg_mse:.2f}")
    print(f"✓ 可视化图保存在: {cfg.VIS_DIR}")


def visualize_test_set(cfg, bbox_models, loc_models, prior, max_samples=40):
    """可视化测试集预测结果"""
    print(f"\n可视化测试集（全部）...")
    
    test_ids = sorted([f.split('.')[0] for f in os.listdir(cfg.TEST_DIR) 
                      if f.lower().endswith(('.jpg', '.png'))])
    
    for img_id in tqdm(test_ids[:max_samples], desc="Test"):
        img_path = find_image_path(cfg.TEST_DIR, img_id)
        if img_path is None:
            continue
        
        bgr = cv2.imread(img_path)
        if bgr is None:
            continue
        
        # 预测
        pred_xy, roi_info = predict_fovea_one(cfg, bbox_models, loc_models, img_path, prior)
        
        # 可视化（测试集无GT）
        vis = draw_prediction(bgr, pred_xy, None, roi_info, img_id)
        
        # 保存
        out_path = os.path.join(cfg.VIS_DIR, f"test_{img_id}.jpg")
        cv2.imwrite(out_path, vis)
    
    print(f"✓ 测试集可视化完成")
    print(f"✓ 可视化图保存在: {cfg.VIS_DIR}")


# =========================
# 主函数
# =========================
def main():
    cfg = Config()
    print("=" * 72)
    print("可视化中央凹定位结果")
    print(f"ROI_IMG={cfg.ROI_IMG}, ROI_MARGIN={cfg.ROI_MARGIN}")
    print("=" * 72)
    
    # 1. 加载模型
    print("\n加载模型...")
    
    # StageA models
    bbox_models = []
    for fold in range(1, 6):
        ckpt_path = os.path.join(cfg.CKPT_DIR, f"stageA_best_fold{fold}.pth")
        if not os.path.exists(ckpt_path):
            print(f"⚠ 未找到: {ckpt_path}")
            continue
        ck = torch.load(ckpt_path, map_location=cfg.DEVICE)
        m = ResNet18BBoxReg(pretrained=False).to(cfg.DEVICE)
        m.load_state_dict(ck["model"])
        m.eval()
        bbox_models.append(m)
    print(f"✓ 加载了 {len(bbox_models)} 个StageA模型")
    
    # StageB models（优先尝试B2，如果没有则用B0）
    loc_models = []
    use_b2 = False
    for fold in range(1, 6):
        # 先尝试B2
        ckpt_path = os.path.join(cfg.CKPT_DIR, f"stageB_B2_best_fold{fold}.pth")
        if os.path.exists(ckpt_path):
            use_b2 = True
        else:
            # 降级到B0
            ckpt_path = os.path.join(cfg.CKPT_DIR, f"stageB_best_fold{fold}.pth")
        
        if not os.path.exists(ckpt_path):
            print(f"⚠ 未找到: {ckpt_path}")
            continue
        
        ck = torch.load(ckpt_path, map_location=cfg.DEVICE)
        if use_b2:
            m = EfficientNetB2XYReg(pretrained=False).to(cfg.DEVICE)
        else:
            m = EfficientNetB0XYReg(pretrained=False).to(cfg.DEVICE)
        m.load_state_dict(ck["model"])
        m.eval()
        loc_models.append(m)
    
    model_type = "EfficientNet-B2" if use_b2 else "EfficientNet-B0"
    print(f"✓ 加载了 {len(loc_models)} 个StageB模型 ({model_type})")
    
    if len(bbox_models) == 0 or len(loc_models) == 0:
        print("❌ 没有找到可用模型，请先训练模型")
        return
    
    # 2. 计算prior
    train_ids = sorted([f.split('.')[0] for f in os.listdir(cfg.TRAIN_DIR) 
                       if f.lower().endswith(('.jpg', '.png'))])
    prior = compute_bbox_prior(cfg, train_ids)
    print("Prior ROI:", prior)
    
    # 3. 加载GT
    gt_dict = load_gt_dict(cfg.GT_CSV)
    
    # 4. 可视化训练集（前20张）
    visualize_train_set(cfg, bbox_models, loc_models, prior, gt_dict, max_samples=20)
    
    # 5. 可视化测试集
    visualize_test_set(cfg, bbox_models, loc_models, prior, max_samples=40)
    
    print("\n" + "=" * 72)
    print("可视化完成！")
    print(f"查看结果: {cfg.VIS_DIR}")
    print("=" * 72)


if __name__ == "__main__":
    main()
