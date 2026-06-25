"""
口罩佩戴检测模型训练 - 使用 sklearn
"""
import os
import sys

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import numpy as np
import cv2
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import glob

from utils.config import Config
from utils.features import extract_features


def load_sample(img_path, label_path):
    img = cv2.imread(img_path)
    if img is None:
        return None, None
    
    features = extract_features(img)
    
    label = 0
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            line = f.readline().strip()
            if line:
                parts = line.split()
                if len(parts) >= 1:
                    label = int(parts[0])
    
    return features, label


def load_dataset(data_dir, max_samples=2000):
    X, y = [], []
    image_files = glob.glob(os.path.join(data_dir, '*.jpg'))
    
    np.random.seed(42)
    if len(image_files) > max_samples:
        image_files = np.random.choice(image_files, max_samples, replace=False)
    
    print(f"加载 {len(image_files)} 张图片...")
    for i, img_path in enumerate(image_files):
        if i % 500 == 0:
            print(f"  进度: {i}/{len(image_files)}")
        
        label_path = img_path.replace('.jpg', '.txt')
        features, label = load_sample(img_path, label_path)
        
        if features is not None:
            X.append(features)
            y.append(label)
    
    return np.array(X), np.array(y)


if __name__ == '__main__':
    print("=" * 60)
    print("口罩佩戴检测模型训练 (sklearn)")
    print("=" * 60)
    
    print("\n1. 加载训练数据...")
    X_train, y_train = load_dataset(os.path.join(project_root, Config.TRAIN_DIR), max_samples=2000)
    print(f"   训练集: {len(X_train)} 样本")
    print(f"   类别分布: no_mask={np.sum(y_train==0)}, mask={np.sum(y_train==1)}")

    print("\n2. 加载验证数据...")
    X_val, y_val = load_dataset(os.path.join(project_root, Config.VAL_DIR), max_samples=500)
    print(f"   验证集: {len(X_val)} 样本")
    print(f"   类别分布: no_mask={np.sum(y_val==0)}, mask={np.sum(y_val==1)}")
    
    print("\n3. 训练模型...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    print("   训练完成!")
    
    print("\n4. 评估模型...")
    train_pred = model.predict(X_train)
    train_acc = accuracy_score(y_train, train_pred)
    print(f"   训练准确率: {train_acc:.4f}")
    
    val_pred = model.predict(X_val)
    val_acc = accuracy_score(y_val, val_pred)
    print(f"   验证准确率: {val_acc:.4f}")
    
    print("\n   混淆矩阵:")
    print(confusion_matrix(y_val, val_pred))
    
    print("\n   分类报告:")
    print(classification_report(y_val, val_pred, target_names=['no_mask', 'mask']))
    
    weights_dir = os.path.join(project_root, Config.WEIGHTS_DIR)
    os.makedirs(weights_dir, exist_ok=True)
    model_path = os.path.join(weights_dir, 'mask_detector.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    print(f"\n5. 模型已保存到: {model_path}")
    print("=" * 60)
    print("训练完成!")
    print("=" * 60)
