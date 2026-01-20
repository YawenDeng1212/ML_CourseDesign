"""
按照 submission.csv 的 ID 顺序重新排列 submission_effnetb0_v1.csv
"""
import pandas as pd

# 读取两个文件
submission_ref = pd.read_csv(r'e:\MLtask_3\neu-image-emotion-classification\submission.csv')
submission_2 = pd.read_csv(r'e:\MLtask_3\submission_effnetb0_v1.csv')

print(f"Reference submission rows: {len(submission_ref)}")
print(f"submission_effnetb0_v1 rows: {len(submission_2)}")

# 创建 submission_effnetb0_v1 的字典映射 ID -> Emotion
id_to_emotion = dict(zip(submission_2['ID'], submission_2['Emotion']))

# 按照 submission.csv 的 ID 顺序重新排列
reordered_emotions = []
for img_id in submission_ref['ID']:
    if img_id in id_to_emotion:
        reordered_emotions.append(id_to_emotion[img_id])
    else:
        print(f"Warning: {img_id} not found in submission_effnetb0_v1.csv")
        reordered_emotions.append(0)  # 默认值

# 创建新的 DataFrame
result = pd.DataFrame({
    'ID': submission_ref['ID'],
    'Emotion': reordered_emotions
})

# 保存
output_path = r'e:\MLtask_3\submission_effnetb0_v1-reordered.csv'
result.to_csv(output_path, index=False)
print(f"\nReordered file saved to: {output_path}")
print(f"Total rows: {len(result)}")
