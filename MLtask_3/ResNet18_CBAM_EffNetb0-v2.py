# ================== OOF Stacking Ensemble (ResNet18+CBAM + EffNetB0) ==================
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.transforms import InterpolationMode
from PIL import Image
import pandas as pd
from tqdm import tqdm

from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ================== Seed / Speed ==================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = True

# ================== Devices (T4x2) ==================
n_gpu = torch.cuda.device_count()
DEVICE_RES = torch.device("cuda:0" if n_gpu >= 1 else "cpu")
DEVICE_EFF = torch.device("cuda:1" if n_gpu >= 2 else DEVICE_RES)
print("GPUs:", n_gpu, "DEVICE_RES:", DEVICE_RES, "DEVICE_EFF:", DEVICE_EFF)

# ================== Paths ==================
# 训练集目录结构：TRAIN_DIR/Angry/*.png ...
TRAIN_DIR  = "/kaggle/input/task-3/fer_data/fer_data/train"
TEST_DIR   = "/kaggle/input/task-3/fer_data/fer_data/test"
SAMPLE_CSV = "/kaggle/input/task3-models/models/submission.csv"   # 里面有 ID 顺序
OUT_DIR    = "/kaggle/working"
os.makedirs(OUT_DIR, exist_ok=True)

# 你的 ckpt（与你当前成功融合代码一致）
RESNET_CKPTS = [
    "/kaggle/input/task3-models/models/best_model_fold1_resnet18.pth",
    "/kaggle/input/task3-models/models/best_model_fold2_resnet18.pth",
    "/kaggle/input/task3-models/models/best_model_fold3_resnet18.pth",
]
EFFNET_CKPTS = [
    "/kaggle/input/task3-models/models/best_model_fold1_effnet_b0.pth",
    "/kaggle/input/task3-models/models/best_model_fold2_effnet_b0.pth",
    "/kaggle/input/task3-models/models/best_model_fold3_effnet_b0.pth",
]

CLASS_NAMES = ["Angry", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
NUM_CLASSES = len(CLASS_NAMES)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# 输入尺寸（与你训练对齐）
RESNET_IMG = 96
EFFNET_IMG = 112

BATCH_SIZE  = 128
NUM_WORKERS = 2

# TTA：OOF 建议用 2TTA（更稳，仍不太慢）；test 也保持一致（避免分布不一致）
USE_4TTA = False

# ================== Dataset / Transform ==================
def make_val_transform(img_size: int):
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

class ImgPathDataset(Dataset):
    def __init__(self, image_paths, transform):
        self.image_paths = image_paths
        self.transform = transform
    def __len__(self):
        return len(self.image_paths)
    def __getitem__(self, idx):
        p = self.image_paths[idx]
        img = Image.open(p).convert("RGB")
        x = self.transform(img)
        return x, os.path.basename(p)

# ================== ResNet18 + CBAM (命名对齐：channel_attention / spatial_attention) ==================
class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        return x * self.sigmoid(self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x)))

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        att = self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x * att

class CBAM(nn.Module):
    def __init__(self, in_channels, reduction=16, kernel_size=7):
        super().__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)
    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x

class ResNet18Emotion(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, dropout_rate=0.1):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.conv1 = backbone.conv1
        self.conv1.stride = (1, 1)
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = nn.Identity()

        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        self.cbam1 = CBAM(64)
        self.cbam2 = CBAM(128)
        self.cbam3 = CBAM(256)
        self.cbam4 = CBAM(512)

        self.avgpool = backbone.avgpool
        self.fc = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(512, 768),
            nn.BatchNorm1d(768),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(768, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(256, num_classes),
        )
    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x); x = self.cbam1(x)
        x = self.layer2(x); x = self.cbam2(x)
        x = self.layer3(x); x = self.cbam3(x)
        x = self.layer4(x); x = self.cbam4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

# ================== EfficientNet-B0 (结构对齐你的 ckpt：features/avgpool/dropout/classifier) ==================
class EffNetB0Emotion(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, dropout_rate=0.3):
        super().__init__()
        backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.dropout = nn.Dropout(dropout_rate)
        in_features = backbone.classifier[1].in_features
        self.classifier = nn.Linear(in_features, num_classes)
    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.classifier(x)
        return x

# ================== CKPT Loader (兼容 module. 前缀；并返回 best_acc) ==================
def _strip_module_prefix(sd: dict):
    if not any(k.startswith("module.") for k in sd.keys()):
        return sd
    return {k.replace("module.", "", 1): v for k, v in sd.items()}

def load_ckpt(model, ckpt_path, device):
    state = torch.load(ckpt_path, map_location="cpu")
    best_acc = None
    if isinstance(state, dict) and "model_state_dict" in state:
        sd = state["model_state_dict"]
        best_acc = state.get("best_acc", None)
    else:
        sd = state
    sd = _strip_module_prefix(sd)
    model.load_state_dict(sd, strict=True)
    model.to(device)
    model.eval()
    return model, best_acc

# ================== TTA ==================
def get_tta_fns(use_4tta: bool):
    def identity(x): return x
    def hflip(x): return torch.flip(x, dims=[3])
    if not use_4tta:
        return [identity, hflip]  # 快
    def rot_p5(x): return transforms.functional.rotate(x, 5, interpolation=InterpolationMode.BILINEAR, fill=0)
    def rot_m5(x): return transforms.functional.rotate(x, -5, interpolation=InterpolationMode.BILINEAR, fill=0)
    return [identity, hflip, rot_p5, rot_m5]

@torch.inference_mode()
def predict_probs_with_tta(model, loader, device, tta_fns, use_amp=True, desc="Infer"):
    all_probs = []
    for x, _names in tqdm(loader, desc=f"{desc}@{device}", ncols=90):
        x = x.to(device, non_blocking=True)
        probs_list = []
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(use_amp and device.type == "cuda")):
            for fn in tta_fns:
                logits = model(fn(x))
                probs_list.append(F.softmax(logits, dim=1))
        probs = torch.stack(probs_list).mean(dim=0)
        all_probs.append(probs.float().cpu())
    return torch.cat(all_probs, dim=0)

# ================== Utils: build train list ==================
def build_train_paths_and_labels(train_dir):
    image_paths, labels = [], []
    for idx, cname in enumerate(CLASS_NAMES):
        cdir = os.path.join(train_dir, cname)
        files = [f for f in os.listdir(cdir) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
        files = sorted(files)  # 关键：尽量复现稳定顺序
        for f in files:
            image_paths.append(os.path.join(cdir, f))
            labels.append(idx)
    return image_paths, np.array(labels, dtype=np.int64)

def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p)  # 用 log(p) 做特征更稳（也可用 log(p/(1-p))，这里多类用 log(p) 更简单）

# ================== Main ==================
if __name__ == "__main__":
    print("\n=== 1) Load models ===")
    tta_fns = get_tta_fns(USE_4TTA)

    resnet_models, res_accs = [], []
    for p in RESNET_CKPTS:
        m, acc = load_ckpt(ResNet18Emotion(), p, DEVICE_RES)
        resnet_models.append(m)
        if acc is not None: res_accs.append(float(acc))

    effnet_models, eff_accs = [], []
    for p in EFFNET_CKPTS:
        m, acc = load_ckpt(EffNetB0Emotion(), p, DEVICE_EFF)
        effnet_models.append(m)
        if acc is not None: eff_accs.append(float(acc))

    print("ResNet best_acc:", res_accs if len(res_accs) else "N/A")
    print("EffNet best_acc:", eff_accs if len(eff_accs) else "N/A")

    print("\n=== 2) Build TRAIN list + StratifiedKFold (OOF) ===")
    train_paths, y = build_train_paths_and_labels(TRAIN_DIR)
    print("Train size:", len(train_paths), "Label dist:", np.bincount(y, minlength=NUM_CLASSES).tolist())

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

    # OOF probs
    oof_res = np.zeros((len(train_paths), NUM_CLASSES), dtype=np.float32)
    oof_eff = np.zeros((len(train_paths), NUM_CLASSES), dtype=np.float32)

    # 用于 sanity check：看我们复现的 split 上，fold 模型 val acc 是否接近你训练日志 (~67.x)
    fold_acc_res, fold_acc_eff = [], []

    for fold, (_tr_idx, val_idx) in enumerate(skf.split(train_paths, y), start=1):
        print(f"\n--- Fold {fold}/3 OOF infer ---")
        val_paths = [train_paths[i] for i in val_idx]
        val_y = y[val_idx]

        dl_res = DataLoader(
            ImgPathDataset(val_paths, make_val_transform(RESNET_IMG)),
            batch_size=BATCH_SIZE, shuffle=False,
            num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True
        )
        dl_eff = DataLoader(
            ImgPathDataset(val_paths, make_val_transform(EFFNET_IMG)),
            batch_size=BATCH_SIZE, shuffle=False,
            num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True
        )

        # 第 fold 个 ckpt 对应第 fold 个模型（你训练就是 fold1/2/3 保存）
        res_probs = predict_probs_with_tta(resnet_models[fold-1], dl_res, DEVICE_RES, tta_fns, use_amp=True, desc=f"OOF-Res-F{fold}")
        eff_probs = predict_probs_with_tta(effnet_models[fold-1], dl_eff, DEVICE_EFF, tta_fns, use_amp=True, desc=f"OOF-Eff-F{fold}")

        res_probs_np = res_probs.numpy()
        eff_probs_np = eff_probs.numpy()

        oof_res[val_idx] = res_probs_np
        oof_eff[val_idx] = eff_probs_np

        pred_res = np.argmax(res_probs_np, axis=1)
        pred_eff = np.argmax(eff_probs_np, axis=1)
        acc_r = accuracy_score(val_y, pred_res)
        acc_e = accuracy_score(val_y, pred_eff)
        fold_acc_res.append(acc_r)
        fold_acc_eff.append(acc_e)
        print(f"Fold{fold} val acc (re-split check): Res={acc_r*100:.2f}% Eff={acc_e*100:.2f}%")

    print("\nOOF check: Res mean acc =", np.mean(fold_acc_res)*100, "Eff mean acc =", np.mean(fold_acc_eff)*100)
    print("（如果这两者接近你训练日志的 67.x，说明 split 复现没问题；否则 stacking 可能会打折）")

    print("\n=== 3) Train stacking meta-model on OOF ===")
    # baseline：平均融合（看 stacking 是否真的提升）
    oof_avg = 0.5 * oof_res + 0.5 * oof_eff
    base_acc = accuracy_score(y, np.argmax(oof_avg, axis=1))
    print(f"OOF baseline (avg) acc: {base_acc*100:.3f}%")

    # stacking 特征：拼接 log(prob)
    X = np.concatenate([logit(oof_res), logit(oof_eff)], axis=1)  # [N, 12]

    meta = LogisticRegression(
        max_iter=2000,
        multi_class="multinomial",
        solver="lbfgs",
        n_jobs=-1
    )
    meta.fit(X, y)
    meta_probs = meta.predict_proba(X)
    stack_acc = accuracy_score(y, np.argmax(meta_probs, axis=1))
    print(f"OOF stacking acc: {stack_acc*100:.3f}%")

    use_stacking = (stack_acc > base_acc + 0.001)  # 只要有提升就用
    print("Use stacking for TEST ?" , use_stacking)

    print("\n=== 4) TEST infer (fold内平均 -> 融合输出) ===")
    ordered_ids = pd.read_csv(SAMPLE_CSV)["ID"].tolist()
    test_paths = [os.path.join(TEST_DIR, f) for f in ordered_ids]

    dl_res_test = DataLoader(
        ImgPathDataset(test_paths, make_val_transform(RESNET_IMG)),
        batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True
    )
    dl_eff_test = DataLoader(
        ImgPathDataset(test_paths, make_val_transform(EFFNET_IMG)),
        batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True
    )

    # fold 内平均（更稳）
    res_test_folds = [predict_probs_with_tta(m, dl_res_test, DEVICE_RES, tta_fns, use_amp=True, desc=f"TEST-Res-F{i+1}") for i, m in enumerate(resnet_models)]
    eff_test_folds = [predict_probs_with_tta(m, dl_eff_test, DEVICE_EFF, tta_fns, use_amp=True, desc=f"TEST-Eff-F{i+1}") for i, m in enumerate(effnet_models)]

    res_test = torch.stack(res_test_folds).mean(dim=0).numpy()
    eff_test = torch.stack(eff_test_folds).mean(dim=0).numpy()

    if use_stacking:
        X_test = np.concatenate([logit(res_test), logit(eff_test)], axis=1)
        final_probs = meta.predict_proba(X_test)
    else:
        final_probs = 0.5 * res_test + 0.5 * eff_test

    preds = np.argmax(final_probs, axis=1).tolist()

    out_csv = os.path.join(OUT_DIR, "submission_oof_stacking_resnet18cbam_effnetb0.csv")
    pd.DataFrame({"ID": ordered_ids, "Emotion": preds}).to_csv(out_csv, index=False)

    # 分布
    dist = pd.Series(preds).value_counts().sort_index()
    print(f"\n✓ saved: {out_csv}")
    for i in range(NUM_CLASSES):
        print(f"{i} ({CLASS_NAMES[i]}): {int(dist.get(i, 0))}")