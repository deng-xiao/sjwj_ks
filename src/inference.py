import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import glob
import pickle
import logging
from typing import Any, Optional, Tuple, List, Dict, Callable

import cv2
import numpy as np
from utils.config import Config
from utils.visualization import draw_bbox
from utils.image_utils import safe_imread

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_model(model_path: str) -> Tuple[Optional[Any], Optional[str]]:
    """
    加载模型，自动检测模型类型
    支持格式：.pt (YOLOv8), .pkl (Sklearn), .h5/.keras (Keras)
    """
    try:
        model_path = str(model_path)
        if not os.path.exists(model_path):
            logger.error(f"模型文件不存在: {model_path}")
            return None, None

        if model_path.endswith('.pkl'):
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            # 禁用 joblib 并行，避免在 QThread 中触发死锁
            if hasattr(model, 'n_jobs'):
                model.n_jobs = 1
            logger.info(f"Sklearn模型加载成功: {model_path}")
            return model, 'sklearn'

        if model_path.endswith('.pt'):
            from ultralytics import YOLO
            model = YOLO(model_path)
            logger.info(f"YOLOv8模型加载成功: {model_path}")
            return model, 'yolo'

        if model_path.endswith(('.h5', '.keras')):
            os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
            try:
                from tensorflow.keras.models import load_model as keras_load
            except ImportError:
                from keras.models import load_model as keras_load
            model = keras_load(model_path, compile=False)
            logger.info(f"Keras模型加载成功: {model_path}")
            return model, 'keras'

        logger.error(f"不支持的模型格式: {model_path}")
        return None, None
    except Exception as e:
        logger.error(f"模型加载失败: {e}")
        return None, None


def safe_imwrite(image_path, image):
    """安全写入图片"""
    try:
        if image is None or image.size == 0:
            return False
        return cv2.imwrite(image_path, image)
    except Exception as e:
        logger.warning(f"写入图片失败: {image_path}, 错误: {e}")
        return False


def detect_image_yolo(model, image_path, conf_threshold=0.25, iou_threshold=0.45):
    """
    使用YOLOv8检测单张图片
    """
    img, status = safe_imread(image_path)
    if img is None:
        return None

    try:
        # YOLOv8 API自动处理resize、归一化等
        results = model(
            img,
            conf=conf_threshold,
            iou=iou_threshold,
            verbose=False
        )

        result = results[0]
        boxes_list = []
        scores_list = []
        classes_list = []

        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes
            for i in range(len(boxes)):
                # xyxy格式: [x1, y1, x2, y2] — .item() 转为原生 Python int
                coords = boxes.xyxy[i].cpu().numpy().astype(int)
                x1, y1, x2, y2 = int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3])
                cls = int(boxes.cls[i].cpu().numpy())
                conf = float(boxes.conf[i].cpu().numpy())

                boxes_list.append([x1, y1, x2, y2])
                scores_list.append(conf)
                classes_list.append(cls)

        return {
            'boxes': boxes_list,
            'scores': scores_list,
            'classes': classes_list,
            'class_names': Config.CLASS_NAMES
        }
    except Exception as e:
        logger.error(f"YOLO检测失败 {image_path}: {e}")
        return None


def detect_image_sklearn(model, image_path, conf_threshold=0.25, iou_threshold=0.45):
    """
    使用Sklearn模型进行全图分类（非目标检测）
    返回一个覆盖整图的虚线框，标注"全图分类"以区别于 YOLO 的精确检测框
    """
    from utils.features import extract_features

    img, status = safe_imread(image_path)
    if img is None:
        return None

    # sklearn 专用的类别名，前缀 "全图分类:" 供 draw_bbox 识别并画虚线框
    SKLEARN_CLASS_NAMES = ['全图分类: 未戴口罩', '全图分类: 戴口罩']

    try:
        original_height, original_width = img.shape[:2]

        features = extract_features(img)

        pred = int(model.predict([features])[0])
        prob = float(model.predict_proba([features])[0].max())

        if prob < conf_threshold:
            return {
                'boxes': [],
                'scores': [],
                'classes': [],
                'class_names': SKLEARN_CLASS_NAMES
            }

        padding = 20
        x_min = max(0, padding)
        y_min = max(0, padding)
        x_max = min(original_width, original_width - padding)
        y_max = min(original_height, original_height - padding)

        return {
            'boxes': [[x_min, y_min, x_max, y_max]],
            'scores': [float(prob)],
            'classes': [pred],
            'class_names': SKLEARN_CLASS_NAMES
        }
    except Exception as e:
        logger.error(f"Sklearn分类失败 {image_path}: {e}")
        return None


def detect_image(model, image_path, conf_threshold=0.25, iou_threshold=0.45, model_type='yolo'):
    """
    检测单张图片，根据模型类型自动选择推理方法
    """
    if model_type == 'yolo':
        return detect_image_yolo(model, image_path, conf_threshold, iou_threshold)
    elif model_type == 'sklearn':
        return detect_image_sklearn(model, image_path, conf_threshold, iou_threshold)
    else:
        logger.error(f"未知模型类型: {model_type}")
        return None


def batch_detect(model, images_dir, output_dir, conf_threshold=0.25, iou_threshold=0.45,
                 model_type='yolo', progress_callback=None):
    """
    批量检测图片（健壮版本，跳过损坏文件）
    """
    os.makedirs(output_dir, exist_ok=True)

    # 查找所有支持的图片格式
    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.webp', '*.gif']:
        image_files.extend(glob.glob(os.path.join(images_dir, '**', ext), recursive=True))

    image_files = list(set(image_files))
    image_files.sort()

    if not image_files:
        logger.warning("未找到图片文件")
        return [], {'total': 0, 'mask': 0, 'no_mask': 0, 'skipped': 0}

    results = []
    stats = {'total': 0, 'mask': 0, 'no_mask': 0, 'skipped': 0}
    total_files = len(image_files)
    skipped_count = 0

    logger.info(f"开始批量检测: {total_files} 张图片")

    for idx, img_path in enumerate(image_files, 1):
        filename = os.path.basename(img_path)

        # 安全读取图片
        img, status = safe_imread(img_path)
        if img is None:
            skipped_count += 1
            stats['skipped'] = skipped_count
            if progress_callback:
                try:
                    progress_callback(idx, total_files, stats, img_path, None, None)
                except Exception as e:
                    logger.warning(f"进度回调失败: {e}")
            continue

        # 检测
        detections = None
        if model_type == 'yolo':
            detections = detect_image_yolo(model, img_path, conf_threshold, iou_threshold)
        elif model_type == 'sklearn':
            detections = detect_image_sklearn(model, img_path, conf_threshold, iou_threshold)

        if detections is None:
            skipped_count += 1
            stats['skipped'] = skipped_count
            continue

        # 统计
        result = {
            'filename': filename,
            'detections': detections
        }
        results.append(result)

        stats['total'] += len(detections['classes'])
        for cls in detections['classes']:
            if cls == 1:
                stats['mask'] += 1
            else:
                stats['no_mask'] += 1

        # 绘制并保存结果图
        try:
            class_names = detections.get('class_names', Config.CLASS_NAMES)
            labels = [class_names[c] for c in detections['classes']]
            img_with_boxes = draw_bbox(img, detections['boxes'], labels, detections['scores'])

            output_path = os.path.join(output_dir, filename)
            safe_imwrite(output_path, img_with_boxes)
        except Exception as e:
            logger.warning(f"保存结果图失败: {filename}, 错误: {e}")
            img_with_boxes = img

        # 进度回调
        if progress_callback:
            try:
                progress_callback(idx, total_files, stats, img_path, img_with_boxes, detections)
            except Exception as e:
                logger.warning(f"进度回调失败: {e}")

        # 打印进度
        if idx % 10 == 0 or idx == total_files:
            print(f"\r处理进度: {idx}/{total_files} (跳过: {skipped_count})", end='', flush=True)

    print()

    # 保存结果JSON
    def convert_to_json_serializable(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_to_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_json_serializable(item) for item in obj]
        return obj

    results_serializable = convert_to_json_serializable(results)
    stats_serializable = convert_to_json_serializable(stats)

    with open(os.path.join(output_dir, 'detection_results.json'), 'w', encoding='utf-8') as f:
        json.dump(results_serializable, f, indent=4, ensure_ascii=False)

    with open(os.path.join(output_dir, 'statistics.json'), 'w', encoding='utf-8') as f:
        json.dump(stats_serializable, f, indent=4, ensure_ascii=False)

    logger.info(f"\n批量检测完成!")
    logger.info(f"处理图片: {total_files} 张")
    logger.info(f"成功检测: {len(results)} 张")
    logger.info(f"跳过损坏: {skipped_count} 张")
    logger.info(f"检测目标: {stats['total']} 个")
    logger.info(f"佩戴口罩: {stats['mask']} 个")
    logger.info(f"未佩戴口罩: {stats['no_mask']} 个")

    return results, stats


def draw_detections(image: np.ndarray, detections: dict) -> np.ndarray:
    """在图片上绘制检测结果"""
    boxes = detections.get('boxes', [])
    classes = detections.get('classes', [])
    scores = detections.get('scores', [])
    class_names = detections.get('class_names', Config.CLASS_NAMES)

    labels = [class_names[c] for c in classes]

    return draw_bbox(image, boxes, labels, scores)


if __name__ == '__main__':
    print("=" * 60)
    print("模型推理脚本 (YOLOv8 Ultralytics API)")
    print("=" * 60)

    # 优先加载YOLO模型
    yolo_path = 'models/yolo/mask_detect/weights/best.pt'
    sklearn_path = 'models/weights/mask_detector.pkl'

    if os.path.exists(yolo_path):
        model, model_type = load_model(yolo_path)
    elif os.path.exists(sklearn_path):
        model, model_type = load_model(sklearn_path)
    else:
        print("未找到模型文件!")
        exit()

    if model is None:
        print("模型加载失败!")
        exit()

    print(f"\n模型类型: {model_type}")

    print("\n1. 单张图片检测...")
    test_img = None
    if os.path.exists(Config.TEST_DIR):
        files = glob.glob(os.path.join(Config.TEST_DIR, '*.jpg'))
        if files:
            test_img = files[0]
    if test_img and os.path.exists(test_img):
        result = detect_image(model, test_img, model_type=model_type)
        print(f"检测结果: {result}")
    else:
        print("未找到测试图片")

    print("\n2. 批量检测...")
    if os.path.exists(Config.TEST_DIR):
        batch_detect(model, Config.TEST_DIR, 'results/predictions/', model_type=model_type)

    print("\n" + "=" * 60)
    print("推理完成!")
    print("=" * 60)
