import os
import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm
import cv2
from feature_extractor import extract_all_features

TEST_PATH = r"E:\MLtask_1\neu-plant-seedling-classification-2025\dataset-for-task1\dataset-for-task1\test"


def predict_and_save(model_path='best_model.pkl', out_csv='submission-for-task1.csv'):
    print('【加载模型与预处理器】')
    data = joblib.load(model_path)
    model = data['model']
    scaler = data['scaler']
    selector = data['selector']
    pca = data.get('pca', None)
    le = data['label_encoder']
    print(f'已加载: {model_path}')

    print('\n【加载测试图像】')
    test_files = sorted([f for f in os.listdir(TEST_PATH) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    print(f'测试图像数: {len(test_files)}')

    print('\n【提取测试特征】')
    feats = []
    for f in tqdm(test_files, desc='提取特征'):
        img = cv2.imread(os.path.join(TEST_PATH, f))
        if img is not None:
            feats.append(extract_all_features(img))
        else:
            feats.append(np.zeros(1988, dtype=np.float32))

    X_test = np.array(feats, dtype=np.float32)

    print('\n【特征预处理】')
    X_test = scaler.transform(X_test)
    X_test = selector.transform(X_test)
    if pca is not None:
        X_test = pca.transform(X_test)
    print(f'处理后特征维度: {X_test.shape}')

    print('\n【进行预测】')
    preds = model.predict(X_test)
    labels_out = le.inverse_transform(preds)

    print('\n【生成提交文件】')
    df = pd.DataFrame({'ID': test_files, 'Category': labels_out}).sort_values('ID').reset_index(drop=True)
    df.to_csv(out_csv, index=False)
    print(f'已保存: {out_csv}')

    print('\n【预测分布统计】')
    dist = df['Category'].value_counts()
    for cat in sorted(dist.index):
        count = dist[cat]
        pct = count / len(df) * 100
        print(f'  {cat:25s}: {count:3d} ({pct:5.1f}%)')

    print('\n完成！')


if __name__ == '__main__':
    predict_and_save(model_path='best_model.pkl', out_csv='submission-for-task1.csv')
