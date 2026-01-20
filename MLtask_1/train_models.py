import os
import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import classification_report, confusion_matrix
import xgboost as xgb
import cv2
from feature_extractor import extract_all_features

TRAIN_PATH = r"E:\MLtask_1\neu-plant-seedling-classification-2025\dataset-for-task1\dataset-for-task1\train"
CATEGORIES = ['Black-grass', 'Common wheat', 'Loose Silky-bent', 'Scentless Mayweed', 'Sugar beet']
RANDOM_STATE = 42


def load_train_data():
    images = []
    labels = []
    for cat in CATEGORIES:
        folder = os.path.join(TRAIN_PATH, cat)
        files = [f for f in sorted(os.listdir(folder)) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        for f in files:
            img = cv2.imread(os.path.join(folder, f))
            if img is None:
                continue
            images.append(img)
            labels.append(cat)
    return images, labels


def extract_features(images):
    feats = []
    for img in tqdm(images, desc='提取特征'):
        feats.append(extract_all_features(img))
    return np.array(feats, dtype=np.float32)


def train_and_evaluate(save_model_path='best_model.pkl'):
    print('【数据加载】')
    images, labels = load_train_data()
    print(f'样本数: {len(images)}')

    print('\n【特征提取】')
    X = extract_features(images)
    le = LabelEncoder()
    y_enc = le.fit_transform(labels)

    print(f'原始特征维度: {X.shape}')

    print('\n【特征预处理】')
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    selector = SelectKBest(f_classif, k=min(400, Xs.shape[1]))
    Xs = selector.fit_transform(Xs, y_enc)
    print(f'特征选择后维度: {Xs.shape}')

    if Xs.shape[1] > 300:
        pca = PCA(n_components=300, random_state=RANDOM_STATE)
        Xs = pca.fit_transform(Xs)
        print(f'PCA 降维后维度: {Xs.shape[1]} (保留方差: {pca.explained_variance_ratio_.sum():.4f})')
    else:
        pca = None

    print('\n【模型定义与交叉验证】')
    xgb_model = xgb.XGBClassifier(
        n_estimators=300, max_depth=8, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9, random_state=RANDOM_STATE,
        n_jobs=-1, eval_metric='mlogloss', tree_method='hist'
    )
    rf_model = RandomForestClassifier(
        n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
    )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    print('XGBoost 交叉验证...')
    xgb_scores = cross_val_score(xgb_model, Xs, y_enc, cv=skf, scoring='f1_micro', n_jobs=1)
    print(f'  f1_micro: {xgb_scores.mean():.4f} ± {xgb_scores.std():.4f}')

    print('RandomForest 交叉验证...')
    rf_scores = cross_val_score(rf_model, Xs, y_enc, cv=skf, scoring='f1_micro', n_jobs=1)
    print(f'  f1_micro: {rf_scores.mean():.4f} ± {rf_scores.std():.4f}')

    print('\n【训练最终模型】')
    xgb_model.fit(Xs, y_enc)
    rf_model.fit(Xs, y_enc)

    ensemble = VotingClassifier(
        estimators=[('xgb', xgb_model), ('rf', rf_model)],
        voting='soft',
        weights=[1.0, 1.8]
    )
    ensemble.fit(Xs, y_enc)

    print('\n【交叉验证预测用于评估】')
    from sklearn.model_selection import cross_val_predict
    y_pred = cross_val_predict(ensemble, Xs, y_enc, cv=skf, n_jobs=1)

    print('\n【分类报告】')
    print(classification_report(y_enc, y_pred, target_names=le.classes_))

    print('\n【混淆矩阵】')
    cm = confusion_matrix(y_enc, y_pred)
    print(cm)

    print(f'\n【保存模型】')
    joblib.dump({
        'model': ensemble,
        'scaler': scaler,
        'selector': selector,
        'pca': pca,
        'label_encoder': le
    }, save_model_path)
    print(f'已保存: {save_model_path}')

    return ensemble, scaler, selector, pca, le


if __name__ == '__main__':
    train_and_evaluate(save_model_path='best_model.pkl')
