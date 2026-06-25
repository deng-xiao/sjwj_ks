"""
YOLO模型训练脚本 - 使用Ultralytics YOLOv8
"""
import sys
import os
from pathlib import Path

# 获取项目根目录（从src目录向上一级）
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from ultralytics import YOLO
import torch

def main():
    print("=" * 50)
    print("YOLO口罩检测模型训练")
    print("=" * 50)
    
    # 检查设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")
    
    # 加载预训练模型 (YOLOv8n - 最小版本，训练速度快)
    print("加载YOLOv8n预训练模型...")
    model = YOLO(str(project_root / 'yolov8n.pt'))
    
    # 数据集配置
    data_yaml = project_root / 'data' / 'yolo_dataset.yaml'
    
    # 检查数据集是否存在
    if not data_yaml.exists():
        print(f"创建数据集配置文件: {data_yaml}")
        create_dataset_yaml(data_yaml)
    
    # 检查是否存在之前的训练权重
    last_pt = project_root / 'models' / 'yolo' / 'mask_detect' / 'weights' / 'last.pt'
    resume_path = str(last_pt) if last_pt.exists() else False
    
    # 开始训练
    print("开始训练...")
    print(f"参数: epochs=50, batch=16, imgsz=640")
    print(f"恢复训练: {resume_path}")
    
    results = model.train(
        data=str(data_yaml),
        epochs=50,
        batch=16,
        imgsz=640,
        device=device,
        project=str(project_root / 'models' / 'yolo'),
        name='mask_detect',
        exist_ok=True,
        verbose=True,
        patience=10,  # 早停
        save=True,
        save_period=10,
        resume=resume_path,  # 继续上次训练
    )
    
    print("=" * 50)
    print("训练完成！")
    print(f"模型保存位置: {project_root / 'models' / 'yolo' / 'mask_detect' / 'weights'}")
    print("=" * 50)
    
    return results

def create_dataset_yaml(data_yaml):
    """创建YOLO数据集配置文件"""
    train_dir = project_root / 'data' / 'processed' / 'train'
    val_dir = project_root / 'data' / 'processed' / 'val'
    test_dir = project_root / 'data' / 'processed' / 'test'
    
    # 检查目录是否存在
    if not train_dir.exists():
        print(f"警告: 训练目录不存在: {train_dir}")
        print("请先运行数据预处理脚本")
        return
    
    content = f"""
# 口罩检测数据集配置
path: {project_root / 'data' / 'processed'}
train: train
val: val
test: test

# 类别
names:
  0: no_mask
  1: mask

# 数据集信息
nc: 2
"""
    
    with open(data_yaml, 'w', encoding='utf-8') as f:
        f.write(content.strip())
    
    print(f"数据集配置已创建: {data_yaml}")

if __name__ == '__main__':
    main()
