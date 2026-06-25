import os
import sys
import shutil
import glob
import logging
from typing import Generator, Tuple, List, Optional

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import Config
from utils.image_utils import safe_imread

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def merge_datasets(src_dirs, dest_dir):
    """合并多个数据源到目标目录"""
    os.makedirs(dest_dir, exist_ok=True)
    total_copied = 0
    skipped = 0

    for src_dir in src_dirs:
        if not os.path.exists(src_dir):
            logger.warning(f"源目录不存在 {src_dir}")
            continue

        # 支持多种图片格式
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
            image_files.extend(glob.glob(os.path.join(src_dir, ext)))

        logger.info(f"正在处理 {src_dir}: {len(image_files)} 张图片")

        for image_file in image_files:
            # 验证图片有效性
            img, _ = safe_imread(image_file)
            if img is None:
                skipped += 1
                continue

            filename = os.path.basename(image_file)
            dest_path = os.path.join(dest_dir, filename)
            if not os.path.exists(dest_path):
                shutil.copy(image_file, dest_path)
                total_copied += 1

        # 复制标注文件
        for txt_file in glob.glob(os.path.join(src_dir, '*.txt')):
            filename = os.path.basename(txt_file)
            dest_path = os.path.join(dest_dir, filename)
            if not os.path.exists(dest_path):
                shutil.copy(txt_file, dest_path)

    logger.info(f"\n合并完成! 共复制 {total_copied} 张图片到 {dest_dir}")
    if skipped > 0:
        logger.info(f"跳过 {skipped} 张损坏图片")


def check_annotations(images_dir, annotations_dir):
    """验证标注文件的有效性"""
    errors = []

    image_files = set([os.path.splitext(f)[0]
                       for f in os.listdir(images_dir)
                       if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
    annotation_files = set([os.path.splitext(f)[0]
                            for f in os.listdir(annotations_dir)
                            if f.endswith('.txt')])

    missing_annotations = image_files - annotation_files
    if missing_annotations:
        errors.append(f"缺少标注文件: {len(missing_annotations)} 个")
        for f in list(missing_annotations)[:5]:
            errors.append(f"  - {f}.jpg")

    missing_images = annotation_files - image_files
    if missing_images:
        errors.append(f"缺少图片文件: {len(missing_images)} 个")
        for f in list(missing_images)[:5]:
            errors.append(f"  - {f}.txt")

    for txt_file in glob.glob(os.path.join(annotations_dir, '*.txt')):
        try:
            with open(txt_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
        except Exception as e:
            errors.append(f"{os.path.basename(txt_file)}: 读取失败 - {e}")
            continue

        for idx, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) != 5:
                errors.append(f"{os.path.basename(txt_file)} 第{idx+1}行: 格式错误，应为5列")
                continue

            try:
                class_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])

                if class_id not in [0, 1]:
                    errors.append(f"{os.path.basename(txt_file)} 第{idx+1}行: 类别ID {class_id} 无效")

                if not (0 <= x_center <= 1 and 0 <= y_center <= 1):
                    errors.append(f"{os.path.basename(txt_file)} 第{idx+1}行: 中心坐标越界")

                if not (0 <= width <= 1 and 0 <= height <= 1):
                    errors.append(f"{os.path.basename(txt_file)} 第{idx+1}行: 宽高越界")

                if width <= 0 or height <= 0:
                    errors.append(f"{os.path.basename(txt_file)} 第{idx+1}行: 宽高不能为0或负数")

            except ValueError:
                errors.append(f"{os.path.basename(txt_file)} 第{idx+1}行: 数值解析错误")

    if errors:
        logger.warning("发现标注错误:")
        for error in errors[:20]:
            logger.warning(f"  - {error}")
        if len(errors) > 20:
            logger.warning(f"  ... 还有 {len(errors) - 20} 个错误")
        return False

    logger.info("标注验证通过!")
    return True


def split_dataset(raw_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """按比例划分数据集为训练/验证/测试集"""
    # 支持多种图片格式
    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
        image_files.extend(glob.glob(os.path.join(raw_dir, ext)))
    image_files = list(set(image_files))

    np.random.seed(42)
    np.random.shuffle(image_files)

    total = len(image_files)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    train_files = image_files[:train_end]
    val_files = image_files[train_end:val_end]
    test_files = image_files[val_end:]

    dirs = {
        'train': train_files,
        'val': val_files,
        'test': test_files
    }

    for name, files in dirs.items():
        dest_dir = os.path.join(Config.PROCESSED_DIR, name)
        os.makedirs(dest_dir, exist_ok=True)
        copied = 0
        for img_path in files:
            # 验证图片有效性
            img, _ = safe_imread(img_path)
            if img is None:
                continue

            filename = os.path.basename(img_path)
            shutil.copy(img_path, os.path.join(dest_dir, filename))

            txt_name = os.path.splitext(filename)[0] + '.txt'
            txt_path = os.path.join(raw_dir, txt_name)
            if os.path.exists(txt_path):
                shutil.copy(txt_path, os.path.join(dest_dir, txt_name))
            copied += 1

        logger.info(f"  {name}: {copied} 张 ({(copied/total):.2%})")


def convert_image_format(input_dir, output_dir, target_format='.jpg'):
    """统一图片格式为jpg"""
    os.makedirs(output_dir, exist_ok=True)

    image_files = glob.glob(os.path.join(input_dir, '*.png')) + \
                  glob.glob(os.path.join(input_dir, '*.bmp')) + \
                  glob.glob(os.path.join(input_dir, '*.jpeg'))

    converted = 0
    for img_path in image_files:
        filename = os.path.basename(img_path)
        base_name = os.path.splitext(filename)[0]
        output_path = os.path.join(output_dir, base_name + target_format)

        if os.path.exists(output_path):
            continue

        img, _ = safe_imread(img_path)
        if img is None:
            continue

        cv2.imwrite(output_path, img)
        converted += 1

    logger.info(f"格式转换完成，共转换 {converted} 张图片")


def create_tfrecord_generator(images_dir: str, annotations_dir: str,
                               output_path: str, batch_size: int = 100):
    """
    使用生成器方式创建TFRecord，避免内存溢出
    边读取边写入，每次只处理batch_size张图片
    """
    try:
        import tensorflow as tf
    except ImportError:
        logger.error("需要安装 TensorFlow 来创建 TFRecord")
        return

    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
        image_files.extend(glob.glob(os.path.join(images_dir, ext)))
    image_files = sorted(list(set(image_files)))

    if not image_files:
        logger.warning("未找到图片文件")
        return

    logger.info(f"开始创建TFRecord: {len(image_files)} 张图片")

    with tf.io.TFRecordWriter(output_path) as writer:
        total_processed = 0
        for img_path in image_files:
            filename = os.path.basename(img_path)
            txt_name = os.path.splitext(filename)[0] + '.txt'
            txt_path = os.path.join(annotations_dir, txt_name)

            if not os.path.exists(txt_path):
                continue

            try:
                with open(img_path, 'rb') as f:
                    img_bytes = f.read()

                boxes = []
                labels = []

                with open(txt_path, 'r', encoding='utf-8') as f:
                    lines = f.readlines()

                for line in lines:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])

                        x_min = x_center - width / 2
                        y_min = y_center - height / 2
                        x_max = x_center + width / 2
                        y_max = y_center + height / 2

                        boxes.append([x_min, y_min, x_max, y_max])
                        labels.append(class_id)

                feature = {
                    'image/filename': tf.train.Feature(bytes_list=tf.train.BytesList(value=[filename.encode()])),
                    'image/encoded': tf.train.Feature(bytes_list=tf.train.BytesList(value=[img_bytes])),
                    'image/object/bbox/xmin': tf.train.Feature(float_list=tf.train.FloatList(value=[b[0] for b in boxes])),
                    'image/object/bbox/ymin': tf.train.Feature(float_list=tf.train.FloatList(value=[b[1] for b in boxes])),
                    'image/object/bbox/xmax': tf.train.Feature(float_list=tf.train.FloatList(value=[b[2] for b in boxes])),
                    'image/object/bbox/ymax': tf.train.Feature(float_list=tf.train.FloatList(value=[b[3] for b in boxes])),
                    'image/object/class/label': tf.train.Feature(int64_list=tf.train.Int64List(value=labels))
                }

                example = tf.train.Example(features=tf.train.Features(feature=feature))
                writer.write(example.SerializeToString())

                total_processed += 1
                if total_processed % batch_size == 0:
                    logger.info(f"已处理: {total_processed}/{len(image_files)}")

            except Exception as e:
                logger.warning(f"处理文件失败 {img_path}: {e}")
                continue

    logger.info(f"TFRecord 创建完成: {output_path}, 共处理 {total_processed} 张图片")


def create_tfrecord(images_dir, annotations_dir, output_path):
    """兼容性接口：调用生成器版本"""
    create_tfrecord_generator(images_dir, annotations_dir, output_path)


# 保留旧的create_tfrecord函数以兼容旧代码
if __name__ == '__main__':
    print("=" * 60)
    print("数据预处理脚本 (内存优化版)")
    print("=" * 60)

    print("\n1. 合并数据集...")
    src_dirs = ['all_mask/all_mask', 'new_mask_data']
    merge_datasets(src_dirs, Config.DATA_DIR)

    print("\n2. 验证标注...")
    check_annotations(Config.DATA_DIR, Config.DATA_DIR)

    print("\n3. 划分数据集...")
    split_dataset(Config.DATA_DIR,
                  train_ratio=Config.TRAIN_RATIO,
                  val_ratio=Config.VAL_RATIO,
                  test_ratio=Config.TEST_RATIO)

    print("\n" + "=" * 60)
    print("数据预处理完成!")
    print("=" * 60)
