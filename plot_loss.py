# -*- coding: utf-8 -*-
"""绘制训练损失曲线"""
import pandas as pd
import matplotlib.pyplot as plt
import os

def plot_loss_curves():
    # 读取训练结果
    csv_path = 'models/yolo/mask_detect/results.csv'
    if not os.path.exists(csv_path):
        print(f"文件不存在: {csv_path}")
        return
    
    df = pd.read_csv(csv_path)
    
    # 创建输出目录
    output_dir = 'models/yolo/mask_detect/plots'
    os.makedirs(output_dir, exist_ok=True)
    
    # 绘制训练损失曲线
    plt.figure(figsize=(12, 6))
    plt.plot(df['epoch'], df['train/box_loss'], label='训练 Box Loss', color='blue')
    plt.plot(df['epoch'], df['val/box_loss'], label='验证 Box Loss', color='orange')
    plt.plot(df['epoch'], df['train/cls_loss'], label='训练 Class Loss', color='green')
    plt.plot(df['epoch'], df['val/cls_loss'], label='验证 Class Loss', color='red')
    plt.plot(df['epoch'], df['train/dfl_loss'], label='训练 DFL Loss', color='purple')
    plt.plot(df['epoch'], df['val/dfl_loss'], label='验证 DFL Loss', color='brown')
    
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('训练/验证损失曲线')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, 'loss_curves.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("已生成: loss_curves.png")
    
    # 绘制指标曲线
    plt.figure(figsize=(12, 6))
    plt.plot(df['epoch'], df['metrics/precision(B)'], label='Precision', color='blue')
    plt.plot(df['epoch'], df['metrics/recall(B)'], label='Recall', color='orange')
    plt.plot(df['epoch'], df['metrics/mAP50(B)'], label='mAP50', color='green')
    plt.plot(df['epoch'], df['metrics/mAP50-95(B)'], label='mAP50-95', color='red')
    
    plt.xlabel('Epoch')
    plt.ylabel('Metric')
    plt.title('评估指标曲线')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, 'metric_curves.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("已生成: metric_curves.png")
    
    # 打印最终指标
    final_epoch = df.iloc[-1]
    print("\n最终训练指标:")
    print(f"mAP50: {final_epoch['metrics/mAP50(B)']:.4f}")
    print(f"mAP50-95: {final_epoch['metrics/mAP50-95(B)']:.4f}")
    print(f"Precision: {final_epoch['metrics/precision(B)']:.4f}")
    print(f"Recall: {final_epoch['metrics/recall(B)']:.4f}")
    print(f"训练Box Loss: {final_epoch['train/box_loss']:.4f}")
    print(f"验证Box Loss: {final_epoch['val/box_loss']:.4f}")

if __name__ == '__main__':
    plot_loss_curves()