"""图片读取工具 — 项目内唯一的 safe_imread 定义"""
import os
import logging
from typing import Optional, Tuple, cast

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def safe_imread(image_path: str) -> Tuple[Optional[np.ndarray], str]:
    """
    安全读取图片，自动跳过损坏文件。

    返回 (image, status)，status 取值：
        'ok'           — 成功
        'file_not_found' — 文件不存在
        'empty_file'   — 文件大小为 0
        'decode_failed' — 无法解码（损坏或格式不支持）
        'empty_image'  — 图像数据为空
        'exception'    — 其他异常
    """
    try:
        if not os.path.exists(image_path):
            logger.warning(f"文件不存在: {image_path}")
            return None, 'file_not_found'

        file_size = os.path.getsize(image_path)
        if file_size == 0:
            logger.warning(f"文件为空: {image_path}")
            return None, 'empty_file'

        img = cast(np.ndarray, cv2.imread(image_path))
        if img is None:
            logger.warning(f"无法解码图片(可能损坏或格式不支持): {image_path}")
            return None, 'decode_failed'

        if img.size == 0:
            logger.warning(f"图片数据为空: {image_path}")
            return None, 'empty_image'

        return img, 'ok'
    except Exception as e:
        logger.warning(f"读取图片异常 {image_path}: {e}")
        return None, 'exception'
