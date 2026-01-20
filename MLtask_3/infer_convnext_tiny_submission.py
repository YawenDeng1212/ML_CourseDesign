# ConvNeXt-Tiny 3-fold 推理生成 submission 脚本
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image
import pandas as pd
from tqdm import tqdm

# 路径配置
MODEL_DIR = r"E:/MLtask_3/models_1"
TEST_DIR = r"E:/MLtask_3/neu-image-emotion-classification/fer_data/test"
SAMPLE_CSV = r"E:/MLtask_3/neu-image-emotion-classification/submission.csv"  # 官方ID顺序
OUT_CSV = r"E:/MLtask_3/output_ensemble/submission_convnext_tiny.csv"

CLASS_NAMES = ["Angry", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
NUM_CLASSES = len(CLASS_NAMES)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = 192
BATCH_SIZE = 64
NUM_WORKERS = 2

# ====== Dataset ======
class TestDataset(Dataset):
    def __init__(self, image_paths, transform):
        self.image_paths = image_paths
        self.transform = transform
    def __len__(self):
        return len(self.image_paths)
    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')
        x = self.transform(img)
        return x

def get_test_transform():
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ])

# ====== Model ======
class ConvNeXtTinyEmotion(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, dropout=0.2):
        super().__init__()
        m = models.convnext_tiny(weights=None)
        in_features = m.classifier[2].in_features
        m.classifier[2] = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes)
        )
        self.model = m
    def forward(self, x):
        return self.model(x)

def load_ckpt(model, ckpt_path, device):
    state = torch.load(ckpt_path, map_location=device)
    sd = state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state
    model.load_state_dict(sd, strict=True)
    model.to(device)
    model.eval()
    return model

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 读取官方ID顺序
    ordered_ids = pd.read_csv(SAMPLE_CSV)["ID"].tolist()
    test_paths = [os.path.join(TEST_DIR, f) for f in ordered_ids]
    test_ds = TestDataset(test_paths, get_test_transform())
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    # 加载3折模型
    ckpt_paths = [
        os.path.join(MODEL_DIR, f"best_model_fold1_convnext_tiny.pth"),
        os.path.join(MODEL_DIR, f"best_model_fold2_convnext_tiny.pth"),
        os.path.join(MODEL_DIR, f"best_model_fold3_convnext_tiny.pth"),
    ]
    models_list = [load_ckpt(ConvNeXtTinyEmotion(), p, device) for p in ckpt_paths]

    # 推理并fold平均
    all_probs = []
    with torch.no_grad():
        for model in models_list:
            probs = []
            for x in tqdm(test_loader, desc="Infer", ncols=80):
                x = x.to(device)
                out = model(x)
                prob = F.softmax(out, dim=1)
                probs.append(prob.cpu())
            probs = torch.cat(probs, dim=0)
            all_probs.append(probs)
    mean_probs = torch.stack(all_probs).mean(dim=0)
    preds = mean_probs.argmax(dim=1).tolist()

    # 输出submission
    pd.DataFrame({"ID": ordered_ids, "Emotion": preds}).to_csv(OUT_CSV, index=False)
    print(f"✓ saved: {OUT_CSV}")
