import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from torchvision.transforms import InterpolationMode
from PIL import Image
import pandas as pd

# 进度条
from tqdm import tqdm

# ================== Config ==================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TEST_DIR = r"E:\MLtask_3\neu-image-emotion-classification\fer_data\test"
OUT_DIR  = r"E:\MLtask_3\output_ensemble"
os.makedirs(OUT_DIR, exist_ok=True)

CLASS_NAMES = ["Angry", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
NUM_CLASSES = len(CLASS_NAMES)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# 你训练时用的输入尺寸：务必对齐！
RESNET_IMG = 96      # v4 通常是 96
EFFNET_IMG = 112     # 你 effnet 训练如果用 112 就填 112；如果用 224 就填 224

# ResNet 和 EffNet 融合权重（建议先 0.5/0.5，再试 0.4/0.6 或 0.6/0.4）
W_RESNET = 0.5
W_EFFNET = 0.5

# ================== Dataset ==================
def make_val_transform(img_size: int):
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

class TestDataset(Dataset):
    def __init__(self, image_paths, transform):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        p = self.image_paths[idx]
        img = Image.open(p).convert("RGB")
        return self.transform(img), os.path.basename(p)

# ================== Models ==================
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
        return self.spatial_attention(self.channel_attention(x))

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
        x = self.cbam1(self.layer1(x))
        x = self.cbam2(self.layer2(x))
        x = self.cbam3(self.layer3(x))
        x = self.cbam4(self.layer4(x))
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

class EffNetB0(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, dropout=0.3):
        super().__init__()
        backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(backbone.classifier[1].in_features, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.classifier(x)
        return x

def load_ckpt(model, ckpt_path):
    state = torch.load(ckpt_path, map_location=DEVICE)
    sd = state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model

# ================== TTA ==================
def get_tta_fns():
    def identity(x): return x
    def hflip(x): return torch.flip(x, dims=[3])
    def rot_p5(x): return transforms.functional.rotate(x, 5, interpolation=InterpolationMode.BILINEAR, fill=0)
    def rot_m5(x): return transforms.functional.rotate(x, -5, interpolation=InterpolationMode.BILINEAR, fill=0)
    return [identity, hflip, rot_p5, rot_m5]  # 保守 4 个就够稳

@torch.no_grad()
def predict_probs_with_tta(model, loader, tta_fns):
    all_probs = []
    for x, _names in tqdm(loader, desc="Infer", ncols=80):
        x = x.to(DEVICE, non_blocking=True)
        probs_list = []
        for fn in tta_fns:
            logits = model(fn(x))
            probs_list.append(F.softmax(logits, dim=1))
        probs = torch.stack(probs_list).mean(dim=0)
        all_probs.append(probs.cpu())
    return torch.cat(all_probs, dim=0)

# ================== Main ==================
if __name__ == "__main__":
    # 读取 submission.csv 的顺序
    sample_path = r"E:\MLtask_3\neu-image-emotion-classification\submission.csv"
    ordered_ids = pd.read_csv(sample_path)["ID"].tolist()
    test_paths = [os.path.join(TEST_DIR, f) for f in ordered_ids]

    # -------- ResNet fold models --------
    resnet_ckpts = [
        r"E:\MLtask_3\models\best_model_fold1_resnet18.pth",
        r"E:\MLtask_3\models\best_model_fold2_resnet18.pth",
        r"E:\MLtask_3\models\best_model_fold3_resnet18.pth",
    ]
    resnet_models = [load_ckpt(ResNet18Emotion().to(DEVICE), p) for p in resnet_ckpts]

    # -------- EffNet fold models --------
    effnet_ckpts = [
        r"E:\MLtask_3\models\best_model_fold1_effnet_b0.pth",
        r"E:\MLtask_3\models\best_model_fold2_effnet_b0.pth",
        r"E:\MLtask_3\models\best_model_fold3_effnet_b0.pth",
    ]
    effnet_models = [load_ckpt(EffNetB0().to(DEVICE), p) for p in effnet_ckpts]

    tta_fns = get_tta_fns()

    # 每个架构用自己的 DataLoader（关键！）
    dl_res = DataLoader(
        TestDataset(test_paths, make_val_transform(RESNET_IMG)),
        batch_size=64, shuffle=False, num_workers=2, pin_memory=True
    )
    dl_eff = DataLoader(
        TestDataset(test_paths, make_val_transform(EFFNET_IMG)),
        batch_size=64, shuffle=False, num_workers=2, pin_memory=True
    )

    # fold 平均（先在架构内部平均，再跨架构融合更合理）
    res_probs_folds = [predict_probs_with_tta(m, dl_res, tta_fns) for m in resnet_models]
    res_probs = torch.stack(res_probs_folds).mean(dim=0)

    eff_probs_folds = [predict_probs_with_tta(m, dl_eff, tta_fns) for m in effnet_models]
    eff_probs = torch.stack(eff_probs_folds).mean(dim=0)

    # 架构间加权融合
    wsum = W_RESNET + W_EFFNET
    final_probs = (W_RESNET / wsum) * res_probs + (W_EFFNET / wsum) * eff_probs
    preds = torch.argmax(final_probs, dim=1).numpy().tolist()

    sub = pd.DataFrame({"ID": ordered_ids, "Emotion": preds})
    out_csv = os.path.join(OUT_DIR, "submission_ensemble_resnet18cbam_effnetb0.csv")
    sub.to_csv(out_csv, index=False)

    # 打印分布（你想看的“最终submission分布”就是这里来的）
    dist = pd.Series(preds).value_counts().sort_index()
    print(f"✓ saved: {out_csv}")
    for i in range(NUM_CLASSES):
        print(f"{i} ({CLASS_NAMES[i]}): {int(dist.get(i, 0))}")