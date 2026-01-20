"""
植物幼苗分类 - 完整版
包含数据分析、特征工程（SIFT、HOG、LBP、Haar-like）和多种预测模型
"""

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from skimage.feature import hog, local_binary_pattern
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
import xgboost as xgb
import warnings
warnings.filterwarnings("ignore")

# -------------------- 配置 --------------------
TRAIN_PATH = "neu-plant-seedling-classification-2025/dataset-for-task1/dataset-for-task1/train"
TEST_PATH = "neu-plant-seedling-classification-2025/dataset-for-task1/dataset-for-task1/test"

CATEGORIES = ['Black-grass', 'Common wheat', 'Loose Silky-bent', 'Scentless Mayweed', 'Sugar beet']
RANDOM_STATE = 42
IMG_SIZE = (128, 128)

# -------------------- 数据分析 --------------------
def analyze_dataset():
    """数据集分析"""
    print("="*60)
    print("数据集分析")
    print("="*60)
    
    # 统计每个类别的图片数量
    train_counts = {}
    total_train = 0
    
    for category in CATEGORIES:
        cat_path = os.path.join(TRAIN_PATH, category)
        if os.path.exists(cat_path):
            count = len([f for f in os.listdir(cat_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
            train_counts[category] = count
            total_train += count
            print(f"{category}: {count} 张图片")
    
    print(f"\n训练集总计: {total_train} 张图片")
    
    # 测试集统计
    test_count = len([f for f in os.listdir(TEST_PATH) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    print(f"测试集总计: {test_count} 张图片")
    
    # 数据平衡性分析
    print(f"\n数据平衡性分析:")
    print(f"每类图片数量: {list(train_counts.values())}")
    print(f"数据是否平衡: {'是' if len(set(train_counts.values())) == 1 else '否'}")
    
    # 数据增强建议
    print(f"\n数据增强建议:")
    if total_train < 1000:
        print("- 数据量较少，建议进行数据增强")
        print("- 可使用旋转、翻转、缩放、亮度调整等方法")
    else:
        print("- 数据量适中，可选择性进行数据增强")
    
    return train_counts, test_count

# -------------------- 特征工程 --------------------
def extract_sift_features(img, max_features=50):
    """SIFT特征提取"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, IMG_SIZE)
    
    # 创建SIFT检测器
    sift = cv2.SIFT_create(nfeatures=max_features)
    
    # 检测关键点和描述符
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    
    if descriptors is not None:
        # 如果特征点数量不足，用零填充
        if len(descriptors) < max_features:
            padding = np.zeros((max_features - len(descriptors), 128))
            descriptors = np.vstack([descriptors, padding])
        else:
            descriptors = descriptors[:max_features]
        
        # 展平为一维特征向量
        features = descriptors.flatten()
    else:
        # 如果没有检测到特征点，返回零向量
        features = np.zeros(max_features * 128)
    
    return features

def extract_hog_features(img):
    """HOG特征提取"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, IMG_SIZE)
    
    # HOG参数
    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        feature_vector=True,
        block_norm='L2-Hys'
    )
    
    return hog_features

def extract_lbp_features(img):
    """LBP特征提取"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, IMG_SIZE)
    
    # LBP参数
    radius = 3
    n_points = 8 * radius
    
    # 计算LBP
    lbp = local_binary_pattern(gray, n_points, radius, method='uniform')
    
    # 计算LBP直方图
    hist, _ = np.histogram(lbp.ravel(), bins=n_points + 2, range=(0, n_points + 2))
    
    # 归一化
    hist = hist.astype(float)
    hist /= (hist.sum() + 1e-7)
    
    return hist

def extract_haar_features(img):
    """Haar-like特征提取"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, IMG_SIZE)
    gray = gray.astype(np.float32)
    
    features = []
    h, w = gray.shape
    
    # 边缘特征 - 垂直边缘
    for i in range(0, h-10, 10):
        for j in range(0, w-20, 10):
            left = np.sum(gray[i:i+10, j:j+10])
            right = np.sum(gray[i:i+10, j+10:j+20])
            features.append(left - right)
    
    # 边缘特征 - 水平边缘
    for i in range(0, h-20, 10):
        for j in range(0, w-10, 10):
            top = np.sum(gray[i:i+10, j:j+10])
            bottom = np.sum(gray[i+10:i+20, j:j+10])
            features.append(top - bottom)
    
    # 线性特征 - 三矩形水平
    for i in range(0, h-10, 10):
        for j in range(0, w-30, 15):
            left = np.sum(gray[i:i+10, j:j+10])
            center = np.sum(gray[i:i+10, j+10:j+20])
            right = np.sum(gray[i:i+10, j+20:j+30])
            features.append(left + right - 2*center)
    
    # 中心特征 - 四矩形
    for i in range(0, h-20, 10):
        for j in range(0, w-20, 10):
            tl = np.sum(gray[i:i+10, j:j+10])
            tr = np.sum(gray[i:i+10, j+10:j+20])
            bl = np.sum(gray[i+10:i+20, j:j+10])
            br = np.sum(gray[i+10:i+20, j+10:j+20])
            features.append((tl + br) - (tr + bl))
    
    return np.array(features[:200])  # 限制特征数量

def extract_color_features(img):
    """颜色特征提取 - 增强版"""
    img_resized = cv2.resize(img, IMG_SIZE)
    features = []
    
    # HSV颜色空间
    hsv = cv2.cvtColor(img_resized, cv2.COLOR_BGR2HSV)
    bgr = img_resized
    lab = cv2.cvtColor(img_resized, cv2.COLOR_BGR2LAB)
    
    # 绿色植物特征 - 多个绿色范围
    green_mask1 = cv2.inRange(hsv, (35, 40, 40), (85, 255, 255))
    green_ratio1 = np.sum(green_mask1 > 0) / green_mask1.size
    features.append(green_ratio1)
    
    # 更宽的绿色范围
    green_mask2 = cv2.inRange(hsv, (25, 20, 20), (95, 255, 255))
    green_ratio2 = np.sum(green_mask2 > 0) / green_mask2.size
    features.append(green_ratio2)
    
    # HSV颜色统计特征
    for i in range(3):
        channel = hsv[:, :, i]
        features.extend([
            np.mean(channel),
            np.std(channel),
            np.median(channel),
            np.percentile(channel, 25),
            np.percentile(channel, 75)
        ])
    
    # LAB颜色空间特征
    for i in range(3):
        channel = lab[:, :, i]
        features.extend([
            np.mean(channel),
            np.std(channel),
            np.median(channel)
        ])
    
    # BGR颜色通道比例
    b, g, r = cv2.split(bgr)
    features.append(np.mean(g) / (np.mean(b) + np.mean(r) + 1e-7))  # 绿色占比
    features.append(np.mean(r) / np.mean(b))  # 红蓝比
    
    # HSV颜色直方图 - 更细致
    for i in range(3):
        hist = cv2.calcHist([hsv], [i], None, [16], [0, 256]).flatten()
        hist = hist / (hist.sum() + 1e-7)
        features.extend(hist)
    
    # 饱和度和明度的分布
    s_channel = hsv[:, :, 1]
    v_channel = hsv[:, :, 2]
    features.append(np.mean(s_channel))
    features.append(np.std(s_channel))
    features.append(np.mean(v_channel))
    features.append(np.std(v_channel))
    
    return np.array(features)

def extract_shape_features(img):
    """形状特征提取 - 增强版"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, IMG_SIZE)
    
    features = []
    
    # 边缘检测 - 多层次
    edges_canny = cv2.Canny(gray, 50, 150)
    edge_density_canny = np.sum(edges_canny > 0) / edges_canny.size
    features.append(edge_density_canny)
    
    # Sobel边缘
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = np.sqrt(sobelx**2 + sobely**2)
    features.append(np.mean(sobel_mag))
    features.append(np.std(sobel_mag))
    
    # Laplacian特征
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    features.append(np.mean(np.abs(laplacian)))
    features.append(np.std(np.abs(laplacian)))
    
    # 轮廓分析
    contours, _ = cv2.findContours(edges_canny, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # 最大轮廓
        contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        
        # 形状特征
        features.append(area)
        features.append(perimeter)
        
        if perimeter > 0:
            circularity = (4 * np.pi * area) / (perimeter ** 2)
            features.append(circularity)
        else:
            features.append(0)
        
        # 边界框特征
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = w / h if h > 0 else 0
        features.append(aspect_ratio)
        
        # 面积比
        img_area = gray.shape[0] * gray.shape[1]
        features.append(area / img_area if img_area > 0 else 0)
        
        # 凸包特征
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0
        features.append(solidity)
        
        # 多边形近似
        epsilon = 0.02 * perimeter
        approx = cv2.approxPolyDP(contour, epsilon, True)
        features.append(len(approx))  # 顶点数
        
    else:
        features.extend([0] * 8)
    
    # 纹理特征 - 灰度共生矩阵
    # 局部二值模式直方图
    lbp = local_binary_pattern(gray, 8, 1, method='uniform')
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10))
    lbp_hist = lbp_hist / (lbp_hist.sum() + 1e-7)
    features.extend(lbp_hist)
    
    return np.array(features)

def extract_texture_features(img):
    """纹理特征提取"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, IMG_SIZE)
    gray = gray.astype(np.float32)
    
    features = []
    
    # 高斯模糊金字塔
    for sigma in [1, 2, 3, 4]:
        blurred = cv2.GaussianBlur(gray, (5, 5), sigma)
        diff = gray - blurred
        features.append(np.mean(np.abs(diff)))
        features.append(np.std(diff))
    
    # 局部方差
    kernel_size = 5
    mean = cv2.blur(gray, (kernel_size, kernel_size))
    sqr = cv2.blur(gray**2, (kernel_size, kernel_size))
    variance = sqr - mean**2
    features.append(np.mean(variance))
    features.append(np.std(variance))
    
    # 数据分布特征
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    hist = hist.flatten() / (hist.sum() + 1e-7)
    features.append(np.sum(hist * np.arange(256)))  # 平均灰度
    features.append(np.sum(hist * (np.arange(256) - np.sum(hist * np.arange(256)))**2))  # 方差
    features.append(np.percentile(gray, 25))
    features.append(np.percentile(gray, 75))
    
    return np.array(features)

def extract_all_features(img):
    """提取所有特征 - 增强版"""
    features = []
    
    try:
        # SIFT特征 (固定长度)
        sift_feat = extract_sift_features(img, max_features=20)  # 20*128=2560维
        features.extend(sift_feat[:2560])  # 确保长度固定
        
        # HOG特征
        hog_feat = extract_hog_features(img)
        features.extend(hog_feat)
        
        # LBP特征
        lbp_feat = extract_lbp_features(img)
        features.extend(lbp_feat)
        
        # Haar-like特征
        haar_feat = extract_haar_features(img)
        features.extend(haar_feat)
        
        # 颜色特征（增强版）
        color_feat = extract_color_features(img)
        features.extend(color_feat)
        
        # 形状特征（增强版）
        shape_feat = extract_shape_features(img)
        features.extend(shape_feat)
        
        # 纹理特征（新增）
        texture_feat = extract_texture_features(img)
        features.extend(texture_feat)
        
    except Exception as e:
        print(f"特征提取错误: {e}")
        # 返回零特征向量
        return np.zeros(3500)  # 增加预估的特征维度
    
    return np.array(features)

# -------------------- 数据加载 --------------------
def load_images_and_labels():
    """加载图像和标签"""
    images = []
    labels = []
    filenames = []
    
    print("加载训练数据...")
    for category in CATEGORIES:
        cat_path = os.path.join(TRAIN_PATH, category)
        if not os.path.exists(cat_path):
            continue
            
        files = [f for f in os.listdir(cat_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        print(f"加载 {category}: {len(files)} 张图片")
        
        for filename in tqdm(files, desc=category):
            img_path = os.path.join(cat_path, filename)
            img = cv2.imread(img_path)
            
            if img is not None:
                images.append(img)
                labels.append(category)
                filenames.append(filename)
    
    return images, labels, filenames

def load_test_images():
    """加载测试图像"""
    images = []
    filenames = []
    
    print("加载测试数据...")
    files = [f for f in os.listdir(TEST_PATH) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    print(f"测试集: {len(files)} 张图片")
    
    for filename in tqdm(files, desc="测试图片"):
        img_path = os.path.join(TEST_PATH, filename)
        img = cv2.imread(img_path)
        
        if img is not None:
            images.append(img)
            filenames.append(filename)
    
    return images, filenames

def extract_features_batch(images, desc="提取特征"):
    """批量特征提取"""
    features_list = []
    
    for img in tqdm(images, desc=desc):
        features = extract_all_features(img)
        features_list.append(features)
    
    # 确保所有特征向量长度一致
    if features_list:
        max_len = max(len(f) for f in features_list)
        standardized_features = []
        
        for features in features_list:
            if len(features) < max_len:
                # 填充零
                padded = np.zeros(max_len)
                padded[:len(features)] = features
                standardized_features.append(padded)
            else:
                standardized_features.append(features[:max_len])
        
        return np.array(standardized_features)
    
    return np.array([])

# -------------------- 模型训练和评估 --------------------
def train_and_evaluate_models(X_train, y_train, cv_folds=5):
    """训练和评估多个模型"""
    print("\n模型训练和交叉验证...")
    
    # 标签编码
    le = LabelEncoder()
    y_encoded = le.fit_transform(y_train)
    
    # 特征标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    
    # 特征选择 - 调整为动态选择
    n_features_to_select = min(1200, int(X_scaled.shape[1] * 0.6))
    selector = SelectKBest(f_classif, k=n_features_to_select)
    X_selected = selector.fit_transform(X_scaled, y_encoded)
    
    print(f"特征维度: {X_train.shape[1]} -> {X_selected.shape[1]}")
    
    # 定义模型 - 优化参数
    models = {
        'SVM': SVC(kernel='rbf', C=2.0, gamma='scale', probability=True, random_state=RANDOM_STATE),
        'Random Forest': RandomForestClassifier(
            n_estimators=300, 
            max_depth=20, 
            min_samples_split=3,
            min_samples_leaf=1,
            random_state=RANDOM_STATE, 
            n_jobs=-1
        ),
        'XGBoost': xgb.XGBClassifier(
            n_estimators=400,
            max_depth=10,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            colsample_bylevel=0.85,
            reg_alpha=0.1,
            reg_lambda=0.5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            use_label_encoder=False,
            eval_metric='mlogloss'
        )
    }
    
    # 交叉验证
    cv_results = {}
    trained_models = {}
    
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    
    for name, model in models.items():
        print(f"\n训练 {name}...")
        
        # 交叉验证
        cv_scores = cross_val_score(model, X_selected, y_encoded, cv=skf, scoring='accuracy', n_jobs=-1)
        cv_results[name] = {
            'mean': cv_scores.mean(),
            'std': cv_scores.std(),
            'scores': cv_scores
        }
        
        print(f"{name} CV准确率: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # 训练完整模型
        model.fit(X_selected, y_encoded)
        trained_models[name] = model
    
    # 创建集成模型 - 优化权重
    print(f"\n创建集成模型...")
    ensemble = VotingClassifier(
        estimators=[
            ('svm', models['SVM']),
            ('rf', models['Random Forest']),
            ('xgb', models['XGBoost'])
        ],
        voting='soft',
        weights=[1.2, 2.0, 2.8]  # XGBoost权重最高
    )
    
    ensemble.fit(X_selected, y_encoded)
    
    # 集成模型交叉验证
    ensemble_scores = cross_val_score(ensemble, X_selected, y_encoded, cv=skf, scoring='accuracy', n_jobs=-1)
    cv_results['Ensemble'] = {
        'mean': ensemble_scores.mean(),
        'std': ensemble_scores.std(),
        'scores': ensemble_scores
    }
    
    print(f"Ensemble CV准确率: {ensemble_scores.mean():.4f} (+/- {ensemble_scores.std() * 2:.4f})")
    
    return trained_models, ensemble, le, scaler, selector, cv_results

# -------------------- 主程序 --------------------
def main():
    print("="*60)
    print("植物幼苗分类 - 完整版")
    print("特征工程: SIFT + HOG + LBP + Haar-like + 颜色 + 形状")
    print("="*60)
    
    # 1. 数据分析
    train_counts, test_count = analyze_dataset()
    
    # 2. 加载数据
    print(f"\n{'='*60}")
    print("数据加载")
    print("="*60)
    
    train_images, train_labels, train_filenames = load_images_and_labels()
    test_images, test_filenames = load_test_images()
    
    print(f"训练集: {len(train_images)} 张图片")
    print(f"测试集: {len(test_images)} 张图片")
    
    # 3. 特征提取
    print(f"\n{'='*60}")
    print("特征提取")
    print("="*60)
    
    X_train = extract_features_batch(train_images, "训练特征")
    X_test = extract_features_batch(test_images, "测试特征")
    
    print(f"训练特征维度: {X_train.shape}")
    print(f"测试特征维度: {X_test.shape}")
    
    # 4. 模型训练
    print(f"\n{'='*60}")
    print("模型训练")
    print("="*60)
    
    models, ensemble, le, scaler, selector, cv_results = train_and_evaluate_models(X_train, train_labels)
    
    # 5. 测试集预测
    print(f"\n{'='*60}")
    print("测试集预测")
    print("="*60)
    
    # 预处理测试特征
    X_test_scaled = scaler.transform(X_test)
    X_test_selected = selector.transform(X_test_scaled)
    
    # 找到表现最好的单个模型
    best_model_name = max(cv_results.items(), key=lambda x: x[1]['mean'] if x[0] != 'Ensemble' else (x[1]['mean'] - 0.01))[0]
    
    # 使用表现最好的模型预测（XGBoost 或 Ensemble）
    if best_model_name in models:
        best_model = models[best_model_name]
        print(f"使用最佳模型预测: {best_model_name}")
    else:
        best_model = ensemble
        print(f"使用集成模型预测")
    
    test_pred = best_model.predict(X_test_selected)
    test_pred_labels = le.inverse_transform(test_pred)
    
    # 6. 生成提交文件
    print(f"\n生成提交文件...")
    
    submission_df = pd.DataFrame({
        'ID': test_filenames,
        'Category': test_pred_labels
    })
    
    # 确保文件名格式正确
    submission_df['ID'] = submission_df['ID'].apply(lambda x: x if x.endswith('.png') else f"{x}.png")
    submission_df = submission_df.sort_values('ID')
    
    output_file = 'submission-for-task1.csv'
    submission_df.to_csv(output_file, index=False)
    
    print(f"提交文件已保存: {output_file}")
    print(f"预测样本数: {len(submission_df)}")
    
    # 7. 结果分析
    print(f"\n{'='*60}")
    print("结果分析")
    print("="*60)
    
    # 交叉验证结果
    print("交叉验证结果:")
    for model_name, results in cv_results.items():
        print(f"{model_name}: {results['mean']:.4f} (+/- {results['std']*2:.4f})")
    
    # 预测分布
    print(f"\n预测类别分布:")
    pred_dist = submission_df['Category'].value_counts()
    for cat in CATEGORIES:
        count = pred_dist.get(cat, 0)
        percentage = count / len(submission_df) * 100 if len(submission_df) > 0 else 0
        print(f"  {cat}: {count} ({percentage:.1f}%)")
    
    print(f"\n{'='*60}")
    print("任务完成!")
    print(f"输出文件: {output_file}")
    print("="*60)

if __name__ == '__main__':
    main()