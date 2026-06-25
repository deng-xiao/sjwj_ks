import os

# 项目根目录 — 基于本文件位置计算，不依赖 cwd
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Config:
    # 数据目录
    DATA_DIR = os.path.join(_ROOT, 'data', 'raw')
    PROCESSED_DIR = os.path.join(_ROOT, 'data', 'processed')
    TRAIN_DIR = os.path.join(_ROOT, 'data', 'processed', 'train')
    VAL_DIR = os.path.join(_ROOT, 'data', 'processed', 'val')
    TEST_DIR = os.path.join(_ROOT, 'data', 'processed', 'test')

    # 模型目录
    MODEL_DIR = os.path.join(_ROOT, 'models')
    WEIGHTS_DIR = os.path.join(_ROOT, 'models', 'weights')
    CHECKPOINTS_DIR = os.path.join(_ROOT, 'models', 'checkpoints')

    # 结果目录
    RESULTS_DIR = os.path.join(_ROOT, 'results')
    PREDICTIONS_DIR = os.path.join(_ROOT, 'results', 'predictions')
    VISUALIZATIONS_DIR = os.path.join(_ROOT, 'results', 'visualizations')
    REPORTS_DIR = os.path.join(_ROOT, 'results', 'reports')

    # 模型参数
    INPUT_SIZE = 640
    NUM_CLASSES = 2
    CLASS_NAMES = ['no_mask', 'mask']

    # 训练超参
    LEARNING_RATE = 0.001
    BATCH_SIZE = 16
    EPOCHS = 80
    WEIGHT_DECAY = 0.0005

    # 检测阈值
    CONF_THRESHOLD = 0.25
    IOU_THRESHOLD = 0.45

    # 数据划分比例
    TRAIN_RATIO = 0.7
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15
