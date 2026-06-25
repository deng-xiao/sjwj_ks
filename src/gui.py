import os
import sys
import json
import glob
from typing import Any, cast

import cv2
import numpy as np
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                               QHBoxLayout, QPushButton, QLabel, QLineEdit,
                               QFileDialog, QMessageBox, QScrollArea, QProgressBar,
                               QTextEdit, QGroupBox, QRadioButton, QCheckBox)
from PySide6.QtGui import QPixmap, QImage, QIcon
from PySide6.QtCore import Qt, QSize, QThread, Signal, QMutex, QWaitCondition

# Ensure cwd is project root, so relative paths (models/ etc.) resolve correctly
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _project_root)
os.chdir(_project_root)

try:
    from src.inference import load_model, detect_image, batch_detect, draw_detections
    from utils.config import Config
except ImportError:
    from src.inference import load_model, detect_image, batch_detect, draw_detections
    from utils.config import Config


class DetectionThread(QThread):
    progress_signal = Signal(int, int, object, str, object, object)
    finished_signal = Signal(object, object)
    error_signal = Signal(str)
    paused_signal = Signal(bool)  # True=已暂停, False=已恢复

    def __init__(self, model, model_type, images_dir, conf_threshold, iou_threshold,
                 output_dir, split_errors: bool = False):
        super().__init__()
        self.model = model
        self.model_type = model_type
        self.images_dir = images_dir
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.output_dir = output_dir
        self.split_errors = split_errors
        # 暂停控制
        self._paused = False
        self._pause_mutex = QMutex()
        self._pause_condition = QWaitCondition()

    def pause(self) -> None:
        """请求暂停"""
        self._paused = True

    def resume(self) -> None:
        """恢复运行"""
        self._paused = False
        self._pause_condition.wakeAll()

    def progress_callback(self, current, total, stats, img_path, img_with_boxes, detections):
        # 误判分离（在进度更新之前，不额外影响 UI）
        if self.split_errors and img_with_boxes is not None:
            self._check_and_save_error(img_path, detections, img_with_boxes)
        # 先发信号更新 UI（让主线程看到最新进度）
        self.progress_signal.emit(current, total, stats, img_path, img_with_boxes, detections)
        # 检查是否需要暂停
        self._pause_mutex.lock()
        if self._paused:
            self.paused_signal.emit(True)
            self._pause_condition.wait(self._pause_mutex)  # 阻塞直到 resume() 被调用
            self.paused_signal.emit(False)
        self._pause_mutex.unlock()

    @staticmethod
    def _parse_label(txt_path: str) -> bool:
        """解析 YOLO 标注文件，返回 True 表示至少有一个 mask(class_id=1)"""
        try:
            with open(txt_path, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split()
                    if parts and int(parts[0]) == 1:
                        return True
        except (OSError, ValueError):
            pass
        return False

    def _check_and_save_error(self, img_path: str, detections: dict, img_with_boxes) -> None:
        """与真实标注对比，误判则复制标注图到 errors/ 子目录"""
        txt_path = os.path.splitext(img_path)[0] + '.txt'
        if not os.path.exists(txt_path):
            return  # 无标注文件，跳过

        gt_has_mask = self._parse_label(txt_path)
        classes = detections.get('classes', [])
        pred_has_mask = any(c == 1 for c in classes)

        if gt_has_mask == pred_has_mask:
            return  # 判断正确

        # 判断错误 → 保存误判样本
        prefix = 'fp' if pred_has_mask else 'fn'
        error_dir = os.path.join(self.output_dir, 'errors')
        os.makedirs(error_dir, exist_ok=True)
        filename = f"{prefix}_{os.path.basename(img_path)}"
        try:
            cv2.imwrite(os.path.join(error_dir, filename), img_with_boxes)
        except Exception:
            pass

    def run(self):
        try:
            results, stats = batch_detect(
                self.model,
                self.images_dir,
                self.output_dir,
                self.conf_threshold,
                self.iou_threshold,
                self.model_type,
                progress_callback=self.progress_callback
            )
            self.finished_signal.emit(results, stats)
        except Exception as e:
            self.error_signal.emit(str(e))


class MaskDetectionGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.model: Any = None
        self.model_type: Any = None
        self.current_image: Any = None
        self.detection_result: Any = None
        self.folder_path: Any = None
        self.detection_thread: Any = None
        self.batch_results: Any = None
        self.batch_stats: Any = None
        self.batch_output_dir: Any = None
        # UI attributes — initialized in init_ui()
        self.radio_sklearn: Any = None
        self.radio_yolo: Any = None
        self.btn_reload_model: Any = None
        self.btn_open_image: Any = None
        self.btn_select_folder: Any = None
        self.btn_detect: Any = None
        self.btn_batch_detect: Any = None
        self.btn_pause: Any = None
        self.btn_save: Any = None
        self.conf_input: Any = None
        self.iou_input: Any = None
        self.chk_split_errors: Any = None
        self.total_label: Any = None
        self.mask_label: Any = None
        self.no_mask_label: Any = None
        self.progress_bar: Any = None
        self.image_label: Any = None
        self.log_text: Any = None
        self.status_bar: Any = None

        self.init_ui()
        self.load_model()
    
    def init_ui(self):
        self.setWindowTitle("口罩佩戴检测系统")
        self.setGeometry(100, 100, 1100, 750)
        
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)
        
        control_panel = QWidget()
        control_panel.setFixedWidth(220)
        control_layout = QVBoxLayout(control_panel)
        
        model_group = QGroupBox("模型选择")
        model_layout = QVBoxLayout(model_group)
        
        self.radio_yolo = QRadioButton("YOLO 检测（推荐）")
        self.radio_yolo.setChecked(True)
        self.radio_yolo.clicked.connect(self.switch_model)
        model_layout.addWidget(self.radio_yolo)

        self.radio_sklearn = QRadioButton("Sklearn 分类（仅判断整图）")
        self.radio_sklearn.clicked.connect(self.switch_model)
        model_layout.addWidget(self.radio_sklearn)
        
        self.btn_reload_model = QPushButton("重新加载模型")
        self.btn_reload_model.clicked.connect(self.load_model)
        model_layout.addWidget(self.btn_reload_model)
        
        control_layout.addWidget(model_group)
        
        control_layout.addSpacing(10)
        
        self.btn_open_image = QPushButton("打开图片")
        self.btn_open_image.clicked.connect(self.open_image)
        control_layout.addWidget(self.btn_open_image)
        
        self.btn_select_folder = QPushButton("选择文件夹")
        self.btn_select_folder.clicked.connect(self.select_folder)
        control_layout.addWidget(self.btn_select_folder)
        
        self.btn_detect = QPushButton("开始检测")
        self.btn_detect.clicked.connect(self.start_detection)
        control_layout.addWidget(self.btn_detect)
        
        self.btn_batch_detect = QPushButton("批量检测")
        self.btn_batch_detect.clicked.connect(self.start_batch_detection)
        control_layout.addWidget(self.btn_batch_detect)

        self.btn_pause = QPushButton("⏸ 暂停")
        self.btn_pause.clicked.connect(self.toggle_pause)
        self.btn_pause.setVisible(False)
        control_layout.addWidget(self.btn_pause)

        self.btn_save = QPushButton("保存结果")
        self.btn_save.clicked.connect(self.save_results)
        control_layout.addWidget(self.btn_save)
        
        control_layout.addSpacing(15)
        
        conf_label = QLabel("置信度阈值:")
        control_layout.addWidget(conf_label)
        self.conf_input = QLineEdit(str(Config.CONF_THRESHOLD))
        control_layout.addWidget(self.conf_input)
        
        iou_label = QLabel("IOU阈值:")
        control_layout.addWidget(iou_label)
        self.iou_input = QLineEdit(str(Config.IOU_THRESHOLD))
        control_layout.addWidget(self.iou_input)

        control_layout.addSpacing(8)

        self.chk_split_errors = QCheckBox("分离误判图片")
        self.chk_split_errors.setToolTip(
            "勾选后，将模型判断错误的图片（假阳性/假阴性）\n"
            "单独保存到结果目录的 errors/ 子文件夹中\n"
            "需要图片所在目录存在同名 .txt 标注文件"
        )
        control_layout.addWidget(self.chk_split_errors)

        control_layout.addSpacing(15)
        
        stats_label = QLabel("检测统计:")
        control_layout.addWidget(stats_label)
        
        self.total_label = QLabel("总数: 0")
        control_layout.addWidget(self.total_label)
        
        self.mask_label = QLabel("佩戴: 0")
        control_layout.addWidget(self.mask_label)
        
        self.no_mask_label = QLabel("未佩戴: 0")
        control_layout.addWidget(self.no_mask_label)
        
        control_layout.addSpacing(15)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        control_layout.addWidget(self.progress_bar)
        
        control_layout.addStretch()
        
        main_layout.addWidget(control_panel)
        
        content_layout = QVBoxLayout()
        
        scroll_area = QScrollArea()
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("border: 1px solid #ccc;")
        scroll_area.setWidget(self.image_label)
        scroll_area.setWidgetResizable(True)
        
        content_layout.addWidget(scroll_area)
        
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(100)
        content_layout.addWidget(self.log_text)
        
        main_layout.addLayout(content_layout)
        
        self.status_bar = self.statusBar()
        self.status_bar.showMessage("就绪")
    
    def log(self, message):
        self.log_text.append(message)
        self.log_text.verticalScrollBar().setValue(self.log_text.verticalScrollBar().maximum())
    
    def load_model(self):
        """加载模型 - 优先使用YOLOv8"""
        if self.radio_sklearn.isChecked():
            model_path = 'models/weights/mask_detector.pkl'
        else:
            # 优先使用YOLOv8模型
            yolo_path = 'models/yolo/mask_detect/weights/best.pt'
            keras_path = 'models/weights/best.h5'
            if os.path.exists(yolo_path):
                model_path = yolo_path
            else:
                model_path = keras_path

        if os.path.exists(model_path):
            self.model, self.model_type = load_model(model_path)
            if self.model is not None:
                self.status_bar.showMessage(f"模型加载成功 ({model_path})")
                self.log(f"模型加载成功: {model_path} (类型: {self.model_type})")
            else:
                self.status_bar.showMessage("模型加载失败")
                self.log("模型加载失败")
        else:
            self.status_bar.showMessage(f"模型文件不存在: {model_path}")
            self.log(f"模型文件不存在: {model_path}")
    
    def switch_model(self):
        self.model = None
        self.model_type = None
        self.load_model()
    
    def open_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "", "图片文件 (*.jpg *.png *.bmp *.jpeg)"
        )
        
        if file_path:
            self.current_image = file_path
            self.folder_path = None
            self.display_image(file_path)
            self.status_bar.showMessage(f"已加载: {os.path.basename(file_path)}")
            self.log(f"已加载图片: {os.path.basename(file_path)}")
    
    def select_folder(self):
        folder_path = QFileDialog.getExistingDirectory(self, "选择文件夹")
        
        if folder_path:
            self.folder_path = folder_path
            self.current_image = None
            image_files = glob.glob(os.path.join(folder_path, '*.jpg')) + \
                          glob.glob(os.path.join(folder_path, '*.png')) + \
                          glob.glob(os.path.join(folder_path, '*.jpeg'))
            if image_files:
                self.display_image(image_files[0])
            self.status_bar.showMessage(f"已选择文件夹: {folder_path} ({len(image_files)} 张图片)")
            self.log(f"已选择文件夹: {folder_path} ({len(image_files)} 张图片)")
    
    def display_image(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            QMessageBox.warning(self, "警告", "无法读取图片")
            return

        img_rgb = cast(np.ndarray, cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        h, w, ch = img_rgb.shape
        bytes_per_line = ch * w
        q_image = QImage(img_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)

        pixmap = QPixmap.fromImage(q_image)
        self.image_label.setPixmap(pixmap.scaled(
            self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        ))
    
    def display_detection_result(self, image_path, detections):
        img = cv2.imread(image_path)
        if img is None:
            return

        img_with_boxes = draw_detections(img, detections)
        img_rgb = cast(np.ndarray, cv2.cvtColor(img_with_boxes, cv2.COLOR_BGR2RGB))

        h, w, ch = img_rgb.shape
        bytes_per_line = ch * w
        q_image = QImage(img_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)

        pixmap = QPixmap.fromImage(q_image)
        self.image_label.setPixmap(pixmap.scaled(
            self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        ))
    
    def start_detection(self):
        if self.model is None:
            QMessageBox.warning(self, "警告", "请先加载模型")
            return
        
        if self.current_image is None and self.folder_path is None:
            QMessageBox.warning(self, "警告", "请先选择图片或文件夹")
            return
        
        try:
            conf_threshold = float(self.conf_input.text())
            iou_threshold = float(self.iou_input.text())
        except ValueError:
            QMessageBox.warning(self, "警告", "阈值必须是数字")
            return
        
        if self.current_image is None and self.folder_path is not None:
            # 已选文件夹 → 直接批量检测，不再弹对话框
            self._run_batch_detection(self.folder_path)
            return

        if self.current_image:
            self.status_bar.showMessage("正在检测...")
            QApplication.processEvents()

            self.detection_result = detect_image(
                self.model, self.current_image, conf_threshold, iou_threshold, self.model_type
            )

            if self.detection_result:
                self.display_detection_result(self.current_image, self.detection_result)

                total = len(self.detection_result['classes'])
                mask = sum(1 for c in self.detection_result['classes'] if c == 1)
                no_mask = total - mask

                self.total_label.setText(f"总数: {total}")
                self.mask_label.setText(f"佩戴: {mask}")
                self.no_mask_label.setText(f"未佩戴: {no_mask}")

                self.status_bar.showMessage("检测完成")
                self.log(f"检测完成: 总数={total}, 佩戴={mask}, 未佩戴={no_mask}")
            else:
                self.status_bar.showMessage("检测失败")
                self.log("检测失败")
    
    def toggle_pause(self) -> None:
        """暂停/继续按钮回调"""
        if self.detection_thread is None:
            return
        if self.btn_pause.text() == "⏸ 暂停":
            self.detection_thread.pause()
            self.btn_pause.setText("▶ 继续")
            self.status_bar.showMessage("已暂停 — 点击「继续」恢复")
        else:
            self.detection_thread.resume()
            self.btn_pause.setText("⏸ 暂停")
            self.status_bar.showMessage("批量检测中...")

    def start_batch_detection(self):
        """批量检测按钮：弹出目录选择框，再开始检测"""
        if self.model is None:
            QMessageBox.warning(self, "警告", "请先加载模型")
            return

        folder_path = QFileDialog.getExistingDirectory(self, "选择图片文件夹")
        if not folder_path:
            return

        self.folder_path = folder_path
        self._run_batch_detection(folder_path)

    def _run_batch_detection(self, folder_path: str) -> None:
        """执行批量检测的核心逻辑（不弹对话框）"""
        image_files = glob.glob(os.path.join(folder_path, '**/*.jpg'), recursive=True) + \
                      glob.glob(os.path.join(folder_path, '**/*.png'), recursive=True) + \
                      glob.glob(os.path.join(folder_path, '**/*.jpeg'), recursive=True)
        image_files = list(set(image_files))
        image_files.sort()
        self.log(f"已选择文件夹: {folder_path} ({len(image_files)} 张图片)")

        if not image_files:
            QMessageBox.warning(self, "警告", "文件夹中没有图片文件")
            return

        try:
            conf_threshold = float(self.conf_input.text())
            iou_threshold = float(self.iou_input.text())
        except ValueError:
            QMessageBox.warning(self, "警告", "阈值必须是数字")
            return

        output_dir = os.path.join(str(os.path.dirname(folder_path)), 'detection_results')
        os.makedirs(output_dir, exist_ok=True)
        self.batch_output_dir = output_dir
        self.log(f"结果将保存到: {output_dir}")

        self.progress_bar.setVisible(True)
        self.progress_bar.setMaximum(len(image_files))
        self.btn_batch_detect.setEnabled(False)
        self.btn_detect.setEnabled(False)
        self.btn_pause.setText("⏸ 暂停")
        self.btn_pause.setVisible(True)
        self.status_bar.showMessage("批量检测中...")
        self.log(f"开始批量检测: {len(image_files)} 张图片")

        self.detection_thread = DetectionThread(
            self.model, self.model_type, folder_path,
            conf_threshold, iou_threshold, output_dir,
            split_errors=self.chk_split_errors.isChecked()
        )
        self.detection_thread.progress_signal.connect(self.on_batch_detection_progress)
        self.detection_thread.finished_signal.connect(self.on_batch_detection_finished)
        self.detection_thread.error_signal.connect(self.on_batch_detection_error)
        self.detection_thread.paused_signal.connect(self._on_paused_changed)
        self.detection_thread.start()
    
    def on_batch_detection_progress(self, current, total, stats, img_path, img_with_boxes, _detections):
        self.progress_bar.setValue(current)
        
        self.total_label.setText(f"目标: {stats['total']}")
        self.mask_label.setText(f"佩戴: {stats['mask']}")
        self.no_mask_label.setText(f"未佩戴: {stats['no_mask']}")
        
        percentage = (current / total) * 100
        self.status_bar.showMessage(f"批量检测中... {percentage:.1f}% ({current}/{total} 张) - {os.path.basename(img_path)}")
        
        if img_with_boxes is not None:
            img_rgb = cast(np.ndarray, cv2.cvtColor(img_with_boxes, cv2.COLOR_BGR2RGB))
            h, w, ch = img_rgb.shape
            bytes_per_line = ch * w
            q_image = QImage(img_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(q_image)
            self.image_label.setPixmap(pixmap.scaled(
                self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
            ))
            QApplication.processEvents()
    
    def _on_paused_changed(self, paused: bool) -> None:
        """工作线程暂停/恢复时更新状态栏"""
        if paused:
            self.status_bar.showMessage("已暂停 — 点击「继续」恢复检测")
        else:
            self.status_bar.showMessage("批量检测中...")

    def on_batch_detection_finished(self, results, stats):
        self.progress_bar.setVisible(False)
        self.btn_batch_detect.setEnabled(True)
        self.btn_detect.setEnabled(True)
        self.btn_pause.setVisible(False)
        self.btn_pause.setText("⏸ 暂停")
        
        self.total_label.setText(f"总数: {stats['total']}")
        self.mask_label.setText(f"佩戴: {stats['mask']}")
        self.no_mask_label.setText(f"未佩戴: {stats['no_mask']}")
        
        self.status_bar.showMessage("批量检测完成")
        self.log(f"批量检测完成: 总数={stats['total']}, 佩戴={stats['mask']}, 未佩戴={stats['no_mask']}")
        
        self.batch_results = results
        self.batch_stats = stats
        
        if results:
            first_img = os.path.join(self.folder_path, results[0]['filename'])
            if os.path.exists(first_img):
                self.display_detection_result(first_img, results[0]['detections'])
        
        QMessageBox.information(self, "成功", 
            f"批量检测完成!\n"
            f"处理图片: {len(results)} 张\n"
            f"检测目标: {stats['total']} 个\n"
            f"佩戴口罩: {stats['mask']} 个\n"
            f"未佩戴口罩: {stats['no_mask']} 个\n\n"
            f"结果已自动保存到:\n{self.batch_output_dir}"
        )
    
    def on_batch_detection_error(self, error):
        self.progress_bar.setVisible(False)
        self.btn_batch_detect.setEnabled(True)
        self.btn_detect.setEnabled(True)
        self.btn_pause.setVisible(False)
        self.btn_pause.setText("⏸ 暂停")
        self.status_bar.showMessage("批量检测失败")
        self.log(f"批量检测失败: {error}")
        QMessageBox.critical(self, "错误", f"批量检测失败:\n{error}")
    
    def save_results(self):
        if self.detection_result is None and self.current_image is None and self.batch_results is None:
            QMessageBox.warning(self, "警告", "没有检测结果可保存")
            return
        
        output_dir = QFileDialog.getExistingDirectory(self, "选择保存目录")
        if not output_dir:
            return
        
        if self.current_image and self.detection_result:
            img = cv2.imread(self.current_image)
            img_with_boxes = draw_detections(img, self.detection_result)
            
            filename = os.path.basename(self.current_image)
            save_path = os.path.join(output_dir, filename)
            cv2.imwrite(save_path, img_with_boxes)
            
            result_path = os.path.join(output_dir, f"{os.path.splitext(filename)[0]}_result.json")
            with open(result_path, 'w', encoding='utf-8') as f:
                json.dump(self.detection_result, f, indent=4, ensure_ascii=False)
            
            QMessageBox.information(self, "成功", f"结果已保存到\n{output_dir}")
            self.status_bar.showMessage("结果已保存")
            self.log(f"结果已保存到: {output_dir}")
        
        elif self.batch_results and self.folder_path:
            saved_count = 0
            for result in self.batch_results:
                img_path = os.path.join(self.folder_path, result['filename'])
                img = cv2.imread(img_path)
                if img is not None:
                    img_with_boxes = draw_detections(img, result['detections'])
                    save_path = os.path.join(output_dir, result['filename'])
                    cv2.imwrite(save_path, img_with_boxes)
                    saved_count += 1
            
            result_path = os.path.join(output_dir, 'batch_results.json')
            with open(result_path, 'w', encoding='utf-8') as f:
                json.dump(self.batch_results, f, indent=4, ensure_ascii=False)
            
            stats_path = os.path.join(output_dir, 'statistics.json')
            with open(stats_path, 'w', encoding='utf-8') as f:
                json.dump(self.batch_stats, f, indent=4, ensure_ascii=False)
            
            QMessageBox.information(self, "成功", 
                f"批量检测结果已保存到\n{output_dir}\n"
                f"保存图片: {saved_count} 张\n"
                f"总数: {self.batch_stats['total']} | "
                f"佩戴: {self.batch_stats['mask']} | "
                f"未佩戴: {self.batch_stats['no_mask']}"
            )
            self.status_bar.showMessage("批量结果已保存")
            self.log(f"批量结果已保存到: {output_dir}")


def main():
    app = QApplication(sys.argv)
    window = MaskDetectionGUI()
    window.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()