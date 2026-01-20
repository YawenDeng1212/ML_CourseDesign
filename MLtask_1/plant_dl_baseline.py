"""
深度学习植物幼苗分类（对比用）
- 使用 EfficientNetV2 或 ResNet50 作为主干
- 支持多类别分类
- 自动数据增强
- 输出 submission-for-task1.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetV2B0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.utils import to_categorical
import tensorflow as tf

# 路径配置
TRAIN_DIR = 'neu-plant-seedling-classification-2025/dataset-for-task1/dataset-for-task1/train'
TEST_DIR = 'neu-plant-seedling-classification-2025/dataset-for-task1/dataset-for-task1/test'
SUBMISSION_CSV = 'answer.csv'
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 40

# 类别
classes = sorted(os.listdir(TRAIN_DIR))
le = LabelEncoder()
le.fit(classes)

# 数据生成器
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True,
    vertical_flip=True,
    fill_mode='nearest',
    validation_split=0.15
)
train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True
)
val_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

# 构建模型
base_model = EfficientNetV2B0(weights='imagenet', include_top=False, input_shape=IMG_SIZE + (3,))
x = GlobalAveragePooling2D()(base_model.output)
x = Dropout(0.3)(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.2)(x)
out = Dense(len(classes), activation='softmax')(x)
model = Model(base_model.input, out)
model.compile(optimizer=Adam(1e-4), loss='categorical_crossentropy', metrics=['accuracy'])

# 训练
callbacks = [
    EarlyStopping(patience=6, restore_best_weights=True),
    ModelCheckpoint('best_dl_model.h5', save_best_only=True)
]
history = model.fit(
    train_gen,
    epochs=EPOCHS,
    validation_data=val_gen,
    callbacks=callbacks,
    verbose=2
)

# 测试集推理
test_files = sorted(os.listdir(TEST_DIR))
test_imgs = np.zeros((len(test_files),) + IMG_SIZE + (3,), dtype=np.float32)
for i, fname in enumerate(test_files):
    img = tf.keras.utils.load_img(os.path.join(TEST_DIR, fname), target_size=IMG_SIZE)
    arr = tf.keras.utils.img_to_array(img) / 255.0
    test_imgs[i] = arr
preds = model.predict(test_imgs, batch_size=8)
pred_labels = le.inverse_transform(np.argmax(preds, axis=1))

# 生成提交文件
sub_df = pd.DataFrame({'ID': test_files, 'Category': pred_labels})
sub_df.to_csv(SUBMISSION_CSV, index=False)
print('提交文件已生成:', SUBMISSION_CSV)
