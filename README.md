# 口罩佩戴检测系统

基于 YOLOv8 的口罩佩戴检测系统，支持单张图片检测和批量检测，提供 GUI 界面展示检测结果，以及独立的评估与结果查看工具。

## 📋 项目概述

本项目实现了一个口罩佩戴检测系统，主要功能包括：
- YOLOv8 目标检测：检测图片中所有人脸位置，分类是否佩戴口罩
- Sklearn 辅助分类：对整张图进行口罩佩戴二分类（非目标检测）
- 单张图片检测 + 批量文件夹检测
- 完整的 GUI 检测界面（模型切换、阈值调节、进度展示、结果保存）
- 独立的评估/结果查看 GUI（训练评估指标 + 检测结果浏览）

## 🛠️ 技术栈

| 项目 | 技术选型 |
|------|---------|
| 编程语言 | Python 3.13 |
| 目标检测模型 | Ultralytics YOLOv8 |
| 分类模型 | scikit-learn RandomForest |
| 图像处理 | OpenCV 4.13.0 |
| 数值计算 | NumPy |
| GUI 框架 | PySide6 6.11.1 |
| 深度学习框架 | PyTorch 2.12.1, TensorFlow 2.21.0 |

## 📁 项目结构

```
├── src/                        # 源代码目录
│   ├── gui.py                  # 主 GUI 界面（口罩佩戴检测系统）
│   ├── inference.py            # 模型推理（支持 YOLO / Sklearn）
│   ├── data_preprocessing.py   # 数据预处理（合并、验证、划分、TFRecord）
│   ├── train_yolo.py           # YOLOv8 训练脚本
│   └── train_sklearn.py        # RandomForest 训练脚本
├── utils/                      # 工具函数
│   ├── config.py               # 配置管理（所有路径基于文件位置自动计算）
│   ├── features.py             # 手工特征提取（Sklearn 模型用）
│   ├── image_utils.py          # 图片读取工具（safe_imread 等）
│   ├── metrics.py              # 评估指标（IoU、mAP、混淆矩阵、PR曲线）
│   └── visualization.py        # 可视化 + HTML 评估报告
├── models/                     # 模型目录
│   ├── weights/                # 预训练权重和训练后的权重
│   └── yolo/                   # YOLO 训练结果
│       └── mask_detect/        # 口罩检测模型
│           ├── weights/        # 模型权重（best.pt / last.pt）
│           ├── plots/          # 训练曲线（loss + metrics）
│           └── evaluation/     # 评估结果（指标 JSON + 误检样本）
├── data/                       # 数据集（.gitignore 忽略）
│   ├── raw/                    # 原始数据
│   └── processed/              # 处理后数据
│       ├── train/              # 训练集
│       ├── val/                # 验证集
│       └── test/               # 测试集
├── docs/                       # 文档目录
│   ├── 需求文档.md               # 需求文档
│   ├── 初步开发文档.md           # 开发文档
│   ├── 测试计划.md               # 测试计划
│   └── 项目修改汇总.md           # 项目迁移与修复记录
├── eval_gui.py                 # 评估与结果展示 GUI（支持训练评估 + 检测结果双数据源）
├── analyze_errors.py           # 误检/漏检分析，生成 markdown 报告
├── plot_loss.py                # 训练曲线绘制脚本
├── main.py                     # 主程序入口
├── prepare_data.py             # 数据准备脚本（简易版）
├── requirements.txt            # 依赖列表
├── yolov8n.pt                  # YOLOv8n 预训练权重
└── README.md                   # 项目说明
```

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行主程序（检测 GUI）

```bash
python main.py
# 或者直接
python src/gui.py
```

### 3. 运行评估与结果展示

```bash
python eval_gui.py
```

该工具支持两种数据源切换：
- **训练评估结果**：查看 YOLO 训练的准确率/召回率/F1/混淆矩阵/训练曲线/误检分析
- **检测结果**：加载主 GUI 批量检测输出的目录，浏览检测统计、分页缩略图、明细表格

### 4. 训练模型

```bash
# YOLOv8 训练
python src/train_yolo.py

# sklearn 训练
python src/train_sklearn.py
```

## 📊 评估指标

### YOLOv8 测试集评估结果

| 指标 | 值 |
|------|-----|
| 准确率 (Accuracy) | 96.0% |
| 精确率 (Precision) | 96.8% |
| 召回率 (Recall) | 93.5% |
| F1-Score | 95.1% |
| mAP@0.5 | 78.5% |
| mAP@0.5:0.95 | 51.2% |

### 混淆矩阵

| | 预测: mask | 预测: no_mask |
|---|-----------|--------------|
| **真实: mask** | TP = 577 | FN = 40 |
| **真实: no_mask** | FP = 19 | TN = 838 |

### 训练指标

| 指标 | 值 |
|------|-----|
| 训练轮数 | 50 epochs |
| 训练 Box Loss | 1.08 |
| 验证 Box Loss | 1.16 |

## 📈 训练曲线

训练和验证损失曲线已保存到 `models/yolo/mask_detect/plots/` 目录：
- `loss_curves.png` — 训练/验证损失曲线
- `metric_curves.png` — 评估指标曲线

## ❌ 误检/漏检分析

### 统计概览
- 误检数 (False Positive): 19
- 漏检数 (False Negative): 40

### 误检原因分析
1. **口罩样式相似**: 围巾、衣领、衣物等与口罩外形相似
2. **遮挡物干扰**: 头发、眼镜等遮挡物造成误判
3. **光照变化**: 强光或阴影导致特征提取错误
4. **姿态角度**: 侧脸或低头导致检测框不准确

### 漏检原因分析
1. **口罩遮挡严重**: 口罩被头发、手或其他物体遮挡
2. **口罩颜色与背景相近**: 浅色口罩在浅色背景下难以识别
3. **检测框未覆盖**: 人脸检测框未完全包含口罩区域
4. **置信度阈值过滤**: 置信度低于阈值被过滤

## 🎯 功能说明

### 主 GUI 功能（src/gui.py）
1. **模型切换**: YOLO 检测（推荐）/ Sklearn 分类（仅判断整图）— 后者画虚线框以区分
2. **单张图片检测**: 选择单张图片，实时显示检测结果和统计
3. **批量图片检测**: 选择文件夹，多线程批量检测所有图片，带进度条
4. **结果展示**: 检测框（实线=YOLO，虚线=Sklearn）、类别标签、置信度
5. **阈值设置**: 可调整置信度阈值和 IOU 阈值
6. **结果保存**: 保存标注图片 + JSON 结果

### 评估 GUI 功能（eval_gui.py）
1. **训练评估模式**: 查看 YOLO 模型评估指标、混淆矩阵、训练曲线、误检样本
2. **检测结果模式**: 加载批量检测输出目录，展示统计、分页浏览标注图片、明细表格
3. **数据源切换**: 下拉框切换两种模式，支持随时更换检测结果目录

### 推理功能
- 支持 `.jpg`, `.png`, `.bmp`, `.jpeg` 等格式
- 自动跳过损坏或空文件
- 批量处理时自动生成 `statistics.json` + `detection_results.json`

## 📝 数据集说明

### 数据集来源
- **all_mask**: 主要数据集（9240 张）
- **new_mask_data**: 补充数据集（577 张）
- **合计**: 9817 张图片

### 数据集划分
| 集合 | 比例 | 数量 |
|------|------|------|
| 训练集 | 70% | 6871 |
| 验证集 | 15% | 1472 |
| 测试集 | 15% | 1474 |

### 类别分布
- class 0（未佩戴口罩）: ~67.3%
- class 1（佩戴口罩）: ~32.7%

## 🔧 配置参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| INPUT_SIZE | 640 | 模型输入图像尺寸 |
| BATCH_SIZE | 16 | 批量大小 |
| EPOCHS | 50 | 训练轮数 |
| CONF_THRESHOLD | 0.25 | 置信度阈值 |
| IOU_THRESHOLD | 0.45 | IOU 阈值（NMS） |

## 📁 模型文件

| 模型类型 | 文件路径 | 说明 |
|---------|---------|------|
| YOLOv8 最佳模型 | `models/yolo/mask_detect/weights/best.pt` | 目标检测（推荐） |
| YOLOv8 最新模型 | `models/yolo/mask_detect/weights/last.pt` | 最后一轮训练 |
| Sklearn 模型 | `models/weights/mask_detector.pkl` | 全图分类（非检测） |

## 📄 文档

- [需求文档](docs/需求文档.md)
- [初步开发文档](docs/初步开发文档.md)
- [测试计划](docs/测试计划.md)
- [项目修改汇总](docs/项目修改汇总.md)（含遗留缺陷清单）
- [设计问题修改汇总](docs/设计问题修改汇总.md)

---

**项目版本**: v1.0
**创建日期**: 2026-06-23
**更新日期**: 2026-06-25
