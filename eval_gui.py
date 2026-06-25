# -*- coding: utf-8 -*-
"""评估结果展示GUI - 支持训练评估结果与检测结果双数据源"""
import sys
import os
import json
from typing import Any, cast

import cv2
import numpy as np
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                               QLabel, QPushButton, QTabWidget, QScrollArea, QGridLayout,
                               QGroupBox, QTextEdit, QComboBox, QFileDialog, QTableWidget,
                               QTableWidgetItem, QHeaderView, QAbstractItemView, QSpinBox,
                               QMessageBox)
from PySide6.QtGui import QPixmap, QImage, QFont
from PySide6.QtCore import Qt

project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)
os.chdir(project_root)


class EvaluationGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("口罩检测模型 - 评估与检测结果展示")
        self.setGeometry(100, 100, 1100, 750)

        # 训练评估数据路径
        self.eval_dir = 'models/yolo/mask_detect/evaluation'
        self.results_dir = 'models/yolo/mask_detect'
        self.plots_dir = os.path.join(self.results_dir, 'plots')
        self.errors_dir = os.path.join(self.eval_dir, 'errors')

        # 训练评估 tab 控件 — 在 init_ui() 中创建
        self.tabs: Any = None
        self.tab_overview: Any = None
        self.tab_curves: Any = None
        self.tab_charts: Any = None
        self.tab_errors: Any = None

        # 检测结果数据
        self.current_mode = 'train'
        self.detect_dir: Any = None
        self.detection_data: list = []
        self.detection_stats: dict = {}

        # 检测结果 tab 控件 — 懒加载，首次切换到检测模式时构建
        self.tab_stats: Any = None
        self.tab_gallery: Any = None
        self.tab_details: Any = None

        # 画廊分页状态
        self.gallery_page = 0
        self.gallery_page_size = 20
        self.gallery_images_per_row = 4

        # 检测模式 UI 控件 — 在 init_ui() 中创建
        self.combo_source: Any = None
        self.btn_select_dir: Any = None
        self.label_dir_path: Any = None
        self.gallery_grid_layout: Any = None
        self.gallery_scroll: Any = None
        self.label_page_info: Any = None
        self.spin_page_size: Any = None
        self.btn_prev_page: Any = None
        self.btn_next_page: Any = None

        self.init_ui()

    # ============================================================
    #  UI 初始化
    # ============================================================

    def init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QVBoxLayout(main_widget)

        # 标题
        title_label = QLabel("口罩检测模型评估报告")
        title_label.setFont(QFont("Arial", 18, QFont.Bold))
        title_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(title_label)

        # ── 数据源切换栏 ──
        header_bar = QHBoxLayout()

        header_bar.addWidget(QLabel("数据来源:"))

        self.combo_source = QComboBox()
        self.combo_source.addItems(["训练评估结果", "检测结果"])
        self.combo_source.currentIndexChanged.connect(self._on_source_changed)
        header_bar.addWidget(self.combo_source)

        self.btn_select_dir = QPushButton("选择结果目录")
        self.btn_select_dir.setFixedWidth(120)
        self.btn_select_dir.clicked.connect(self.select_detection_dir)
        self.btn_select_dir.setVisible(False)
        header_bar.addWidget(self.btn_select_dir)

        self.label_dir_path = QLabel()
        self.label_dir_path.setStyleSheet("color: #666;")
        self.label_dir_path.setVisible(False)
        header_bar.addWidget(self.label_dir_path)

        header_bar.addStretch()
        layout.addLayout(header_bar)

        # 标签页
        self.tabs = QTabWidget()

        # 构建训练评估 4 个 tab
        self.tab_overview = QWidget()
        self.tabs.addTab(self.tab_overview, "整体指标")
        self.setup_overview_tab()

        self.tab_curves = QWidget()
        self.tabs.addTab(self.tab_curves, "训练曲线")
        self.setup_curves_tab()

        self.tab_charts = QWidget()
        self.tabs.addTab(self.tab_charts, "评估图表")
        self.setup_charts_tab()

        self.tab_errors = QWidget()
        self.tabs.addTab(self.tab_errors, "误检分析")
        self.setup_errors_tab()

        layout.addWidget(self.tabs)

    # ============================================================
    #  数据源切换
    # ============================================================

    def _on_source_changed(self, index: int) -> None:
        """切换训练评估 / 检测结果"""
        self.tabs.clear()
        if index == 0:
            self._show_train_tabs()
        else:
            self._show_detect_tabs()

    def _show_train_tabs(self) -> None:
        self.current_mode = 'train'
        self.btn_select_dir.setVisible(False)
        self.label_dir_path.setVisible(False)
        self.tabs.addTab(self.tab_overview, "整体指标")
        self.tabs.addTab(self.tab_curves, "训练曲线")
        self.tabs.addTab(self.tab_charts, "评估图表")
        self.tabs.addTab(self.tab_errors, "误检分析")

    def _show_detect_tabs(self) -> None:
        if self.detect_dir is None:
            if not self._prompt_detection_dir():
                # 用户取消 — 回退
                self.combo_source.blockSignals(True)
                self.combo_source.setCurrentIndex(0)
                self.combo_source.blockSignals(False)
                self._show_train_tabs()
                return

        self.current_mode = 'detect'
        self.btn_select_dir.setVisible(True)
        self.label_dir_path.setVisible(True)

        if self.tab_stats is None:
            self._build_detection_tabs()

        self.tabs.addTab(self.tab_stats, "检测统计")
        self.tabs.addTab(self.tab_gallery, "结果浏览")
        self.tabs.addTab(self.tab_details, "检测详情")

    # ============================================================
    #  目录选择与数据加载
    # ============================================================

    def _prompt_detection_dir(self) -> bool:
        """弹出目录选择对话框，验证并加载数据。成功返回 True，取消/失败返回 False。"""
        dir_path = QFileDialog.getExistingDirectory(self, "选择检测结果目录")
        if not dir_path:
            return False

        stats_path = os.path.join(dir_path, 'statistics.json')
        results_path = os.path.join(dir_path, 'detection_results.json')
        if not os.path.exists(results_path):
            results_path = os.path.join(dir_path, 'batch_results.json')

        if not os.path.exists(stats_path) and not os.path.exists(results_path):
            QMessageBox.warning(self, "无效目录",
                                "所选目录中未找到 statistics.json 或 detection_results.json\n请选择主 GUI 批量检测输出的目录。")
            return False

        self.detect_dir = str(dir_path)
        self._load_detection_data(self.detect_dir)
        self.label_dir_path.setText(os.path.basename(self.detect_dir))
        self.label_dir_path.setToolTip(self.detect_dir)
        return True

    def _load_detection_data(self, dir_path: str) -> None:
        """从目录加载 statistics.json 和 detection_results.json"""
        results_path = os.path.join(dir_path, 'detection_results.json')
        if not os.path.exists(results_path):
            results_path = os.path.join(dir_path, 'batch_results.json')
        stats_path = os.path.join(dir_path, 'statistics.json')

        if os.path.exists(stats_path):
            with open(stats_path, 'r', encoding='utf-8') as f:
                self.detection_stats = json.load(f)
        else:
            self.detection_stats = {}

        if os.path.exists(results_path):
            with open(results_path, 'r', encoding='utf-8') as f:
                raw = json.load(f)
            # 为每项预计算统计
            for item in raw:
                dets = item.get('detections', {})
                classes = dets.get('classes', [])
                # 基于索引统计（0=no_mask/unmasked, 1=mask/masked），与类名无关
                item['_mask_count'] = sum(1 for c in classes if c == 1)
                item['_no_mask_count'] = sum(1 for c in classes if c == 0)
                item['_total_count'] = len(classes)
            self.detection_data = raw
        else:
            self.detection_data = []

    def select_detection_dir(self) -> None:
        """'选择结果目录' 按钮回调"""
        if self._prompt_detection_dir():
            # 重建检测 tab
            self.tab_stats = None
            self.tab_gallery = None
            self.tab_details = None
            self.gallery_page = 0
            self._build_detection_tabs()
            # 刷新当前 tabs
            self.tabs.clear()
            self.tabs.addTab(self.tab_stats, "检测统计")
            self.tabs.addTab(self.tab_gallery, "结果浏览")
            self.tabs.addTab(self.tab_details, "检测详情")

    # ============================================================
    #  检测结果 Tab 构建
    # ============================================================

    def _build_detection_tabs(self) -> None:
        self.tab_stats = QWidget()
        self._setup_stats_tab()

        self.tab_gallery = QWidget()
        self._setup_gallery_tab()

        self.tab_details = QWidget()
        self._setup_details_tab()

    # ── Tab: 检测统计 ──

    def _setup_stats_tab(self) -> None:
        layout = QVBoxLayout(self.tab_stats)

        group = QGroupBox("检测统计概览")
        group_layout = QGridLayout(group)

        stats = self.detection_stats
        image_count = len(self.detection_data)

        items = [
            ("处理图片总数:", str(image_count)),
            ("检测目标总数:", str(stats.get('total', 0))),
            ("佩戴口罩:", f"{stats.get('mask', 0)}  ({stats.get('mask', 0) / max(stats.get('total', 1), 1) * 100:.1f}%)"),
            ("未佩戴口罩:", f"{stats.get('no_mask', 0)}  ({stats.get('no_mask', 0) / max(stats.get('total', 1), 1) * 100:.1f}%)"),
            ("跳过图片:", str(stats.get('skipped', 0))),
        ]

        for i, (label, value) in enumerate(items):
            lbl = QLabel(f"{label}")
            lbl.setFont(QFont("Arial", 12))
            val = QLabel(value)
            val.setFont(QFont("Arial", 14, QFont.Bold))
            if "佩戴" in label and "未" not in label:
                val.setStyleSheet("color: #2E7D32;")
            elif "未佩戴" in label:
                val.setStyleSheet("color: #C62828;")
            group_layout.addWidget(lbl, i, 0)
            group_layout.addWidget(val, i, 1)

        layout.addWidget(group)

        # 目录信息
        info_group = QGroupBox("数据来源")
        info_layout = QVBoxLayout(info_group)
        info_layout.addWidget(QLabel(f"目录: {self.detect_dir}"))
        layout.addWidget(info_group)

        layout.addStretch()

    # ── Tab: 结果浏览（分页画廊）──

    def _setup_gallery_tab(self) -> None:
        layout = QVBoxLayout(self.tab_gallery)

        # 分页控制栏
        page_bar = QHBoxLayout()

        self.btn_prev_page = QPushButton("上一页")
        self.btn_prev_page.clicked.connect(lambda: self._on_page_changed(-1))
        page_bar.addWidget(self.btn_prev_page)

        self.label_page_info = QLabel()
        page_bar.addWidget(self.label_page_info)

        self.btn_next_page = QPushButton("下一页")
        self.btn_next_page.clicked.connect(lambda: self._on_page_changed(1))
        page_bar.addWidget(self.btn_next_page)

        page_bar.addStretch()

        page_bar.addWidget(QLabel("每页显示:"))
        self.spin_page_size = QSpinBox()
        self.spin_page_size.setRange(10, 100)
        self.spin_page_size.setSingleStep(10)
        self.spin_page_size.setValue(self.gallery_page_size)
        self.spin_page_size.valueChanged.connect(self._on_page_size_changed)
        page_bar.addWidget(self.spin_page_size)

        layout.addLayout(page_bar)

        # 滚动画廊
        self.gallery_scroll = QScrollArea()
        self.gallery_scroll.setWidgetResizable(True)
        gallery_content = QWidget()
        self.gallery_grid_layout = QGridLayout(gallery_content)
        self.gallery_scroll.setWidget(gallery_content)

        layout.addWidget(self.gallery_scroll)

        self._refresh_gallery()

    def _on_page_changed(self, delta: int) -> None:
        total_pages = max(1, (len(self.detection_data) + self.gallery_page_size - 1) // self.gallery_page_size)
        new_page = self.gallery_page + delta
        if 0 <= new_page < total_pages:
            self.gallery_page = new_page
            self._refresh_gallery()

    def _on_page_size_changed(self, new_size: int) -> None:
        self.gallery_page_size = new_size
        self.gallery_page = 0
        self._refresh_gallery()

    def _clear_gallery_grid(self) -> None:
        layout = self.gallery_grid_layout
        if layout is None:
            return
        while layout.count():
            child = layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

    def _refresh_gallery(self) -> None:
        self._clear_gallery_grid()
        data = self.detection_data
        if not data:
            no_data_label = QLabel("暂无检测结果")
            no_data_label.setAlignment(Qt.AlignCenter)
            no_data_label.setFont(QFont("Arial", 14))
            self.gallery_grid_layout.addWidget(no_data_label, 0, 0)
            self._update_page_info()
            return

        total_pages = max(1, (len(data) + self.gallery_page_size - 1) // self.gallery_page_size)
        if self.gallery_page >= total_pages:
            self.gallery_page = total_pages - 1

        start = self.gallery_page * self.gallery_page_size
        end = min(start + self.gallery_page_size, len(data))

        for idx in range(start, end):
            item = data[idx]
            filename = item.get('filename', f'unknown_{idx}')
            img_path = os.path.join(self.detect_dir, filename)

            group = QGroupBox()
            group_layout = QVBoxLayout(group)

            # 加载图片缩略图
            if os.path.exists(img_path):
                pixmap = self.load_image(img_path)
                img_label = QLabel()
                if pixmap.isNull():
                    img_label.setText("(无法加载)")
                    img_label.setAlignment(Qt.AlignCenter)
                    img_label.setFixedSize(200, 150)
                else:
                    img_label.setPixmap(pixmap.scaled(200, 150, Qt.KeepAspectRatio, Qt.SmoothTransformation))
                    img_label.setAlignment(Qt.AlignCenter)
            else:
                img_label = QLabel("图片未找到")
                img_label.setAlignment(Qt.AlignCenter)
                img_label.setFixedSize(200, 150)
                img_label.setStyleSheet("border: 1px dashed #ccc; color: #999;")
            group_layout.addWidget(img_label)

            # 文件名
            name_label = QLabel(filename)
            name_label.setFont(QFont("Arial", 8))
            name_label.setToolTip(filename)
            name_label.setAlignment(Qt.AlignCenter)
            # 过长文件名截断
            if len(filename) > 30:
                name_label.setText(filename[:28] + "...")
            group_layout.addWidget(name_label)

            # 检测统计
            mask_c = item.get('_mask_count', 0)
            no_mask_c = item.get('_no_mask_count', 0)
            total_c = item.get('_total_count', 0)
            stats_label = QLabel(f"检测: {total_c} (口罩: {mask_c}, 未戴: {no_mask_c})")
            stats_label.setFont(QFont("Arial", 8))
            stats_label.setAlignment(Qt.AlignCenter)
            stats_label.setStyleSheet(f"color: {'#2E7D32' if mask_c > 0 else '#C62828'};")
            group_layout.addWidget(stats_label)

            rel_idx = idx - start
            row = rel_idx // self.gallery_images_per_row
            col = rel_idx % self.gallery_images_per_row
            self.gallery_grid_layout.addWidget(group, row, col)

        self._update_page_info()

    def _update_page_info(self) -> None:
        total = len(self.detection_data)
        total_pages = max(1, (total + self.gallery_page_size - 1) // self.gallery_page_size)
        self.label_page_info.setText(f"第 {self.gallery_page + 1} 页 / 共 {total_pages} 页  ({total} 张)")
        self.btn_prev_page.setEnabled(self.gallery_page > 0)
        self.btn_next_page.setEnabled(self.gallery_page < total_pages - 1)

    # ── Tab: 检测详情表格 ──

    def _setup_details_tab(self) -> None:
        layout = QVBoxLayout(self.tab_details)

        title = QLabel("检测结果明细")
        title.setFont(QFont("Arial", 14, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        table = QTableWidget()
        table.setColumnCount(4)
        table.setHorizontalHeaderLabels(["文件名", "检测数", "佩戴口罩", "未佩戴口罩"])
        table.horizontalHeader().setStretchLastSection(True)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.setSortingEnabled(True)
        table.setRowCount(len(self.detection_data))

        for i, item in enumerate(self.detection_data):
            filename = item.get('filename', f'unknown_{i}')
            mask_c = item.get('_mask_count', 0)
            no_mask_c = item.get('_no_mask_count', 0)
            total_c = item.get('_total_count', 0)

            fn_item = QTableWidgetItem(filename)
            fn_item.setToolTip(filename)
            table.setItem(i, 0, fn_item)

            total_item = QTableWidgetItem()
            total_item.setData(Qt.DisplayRole, total_c)
            table.setItem(i, 1, total_item)

            mask_item = QTableWidgetItem()
            mask_item.setData(Qt.DisplayRole, mask_c)
            mask_item.setForeground(Qt.darkGreen)
            table.setItem(i, 2, mask_item)

            no_mask_item = QTableWidgetItem()
            no_mask_item.setData(Qt.DisplayRole, no_mask_c)
            no_mask_item.setForeground(Qt.red)
            table.setItem(i, 3, no_mask_item)

        layout.addWidget(table)

    # ============================================================
    #  训练评估 Tab（不变）
    # ============================================================

    def setup_overview_tab(self):
        layout = QVBoxLayout(self.tab_overview)

        metrics = {}
        metrics_path = os.path.join(self.eval_dir, 'evaluation_metrics.json')
        if os.path.exists(metrics_path):
            with open(metrics_path, 'r', encoding='utf-8') as f:
                metrics = json.load(f)

        group = QGroupBox("整体评估指标")
        group_layout = QGridLayout(group)

        labels = [
            ("准确率 (Accuracy)", metrics.get('accuracy', 0)),
            ("精确率 (Precision)", metrics.get('precision', 0)),
            ("召回率 (Recall)", metrics.get('recall', 0)),
            ("F1-Score", metrics.get('f1', 0))
        ]

        for i, (label, value) in enumerate(labels):
            lbl = QLabel(f"{label}:")
            lbl.setFont(QFont("Arial", 12))
            val = QLabel(f"{value:.2%}")
            val.setFont(QFont("Arial", 14, QFont.Bold))
            val.setStyleSheet("color: #2E7D32;")
            group_layout.addWidget(lbl, i, 0)
            group_layout.addWidget(val, i, 1)

        layout.addWidget(group)

        cm_group = QGroupBox("混淆矩阵")
        cm_layout = QGridLayout(cm_group)

        cm = metrics.get('confusion_matrix', {})
        tp, tn, fp, fn = cm.get('tp', 0), cm.get('tn', 0), cm.get('fp', 0), cm.get('fn', 0)

        headers = ['', '预测: mask', '预测: no_mask']
        rows = [
            ('真实: mask', f"TP={tp}", f"FN={fn}"),
            ('真实: no_mask', f"FP={fp}", f"TN={tn}")
        ]

        for i, header in enumerate(headers):
            lbl = QLabel(header)
            lbl.setFont(QFont("Arial", 10, QFont.Bold))
            cm_layout.addWidget(lbl, 0, i)

        for i, (row_label, col1, col2) in enumerate(rows, 1):
            lbl = QLabel(row_label)
            lbl.setFont(QFont("Arial", 10, QFont.Bold))
            cm_layout.addWidget(lbl, i, 0)
            cm_layout.addWidget(QLabel(col1), i, 1)
            cm_layout.addWidget(QLabel(col2), i, 2)

        layout.addWidget(cm_group)

        stats_group = QGroupBox("统计信息")
        stats_layout = QVBoxLayout(stats_group)

        total = tp + tn + fp + fn
        stats_layout.addWidget(QLabel(f"测试样本数: {total}"))
        stats_layout.addWidget(QLabel(f"误检数 (False Positive): {fp}"))
        stats_layout.addWidget(QLabel(f"漏检数 (False Negative): {fn}"))

        layout.addWidget(stats_group)

    def setup_curves_tab(self):
        layout = QVBoxLayout(self.tab_curves)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll_content = QWidget()
        scroll_layout = QGridLayout(scroll_content)

        curves = [
            ("损失曲线", "loss_curves.png"),
            ("指标曲线", "metric_curves.png")
        ]

        row = 0
        col = 0
        for name, filename in curves:
            curve_path = os.path.join(self.plots_dir, filename)
            if os.path.exists(curve_path):
                group = QGroupBox(name)
                group_layout = QVBoxLayout(group)

                pixmap = self.load_image(curve_path)
                label = QLabel()
                label.setPixmap(pixmap.scaled(500, 350, Qt.KeepAspectRatio))
                label.setAlignment(Qt.AlignCenter)
                group_layout.addWidget(label)

                scroll_layout.addWidget(group, row, col)
                col += 1
                if col >= 2:
                    col = 0
                    row += 1
            else:
                group = QGroupBox(name)
                group_layout = QVBoxLayout(group)
                group_layout.addWidget(QLabel("文件未生成"))
                scroll_layout.addWidget(group, row, col)
                col += 1

        scroll.setWidget(scroll_content)
        layout.addWidget(scroll)

    def setup_charts_tab(self):
        layout = QVBoxLayout(self.tab_charts)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll_content = QWidget()
        scroll_layout = QGridLayout(scroll_content)

        charts = [
            ("混淆矩阵", "confusion_matrix.png"),
            ("归一化混淆矩阵", "confusion_matrix_normalized.png"),
            ("PR曲线", "BoxPR_curve.png"),
            ("F1曲线", "BoxF1_curve.png"),
            ("Precision曲线", "BoxP_curve.png"),
            ("Recall曲线", "BoxR_curve.png"),
            ("训练结果", "results.png")
        ]

        row = 0
        col = 0
        for name, filename in charts:
            chart_path = os.path.join(self.results_dir, filename)
            if os.path.exists(chart_path):
                group = QGroupBox(name)
                group_layout = QVBoxLayout(group)

                pixmap = self.load_image(chart_path)
                label = QLabel()
                label.setPixmap(pixmap.scaled(900, 650, Qt.KeepAspectRatio))
                label.setAlignment(Qt.AlignCenter)
                group_layout.addWidget(label)

                scroll_layout.addWidget(group, row, col)
                col += 1
                if col >= 1:
                    col = 0
                    row += 1

        scroll.setWidget(scroll_content)
        layout.addWidget(scroll)

    def setup_errors_tab(self):
        layout = QVBoxLayout(self.tab_errors)

        report_path = os.path.join(self.errors_dir, 'error_analysis.md')
        if os.path.exists(report_path):
            with open(report_path, 'r', encoding='utf-8') as f:
                report_text = f.read()

            text_edit = QTextEdit()
            text_edit.setReadOnly(True)
            text_edit.setText(report_text)
            layout.addWidget(text_edit)
        else:
            layout.addWidget(QLabel("误检分析报告未生成"))

        if os.path.exists(self.errors_dir):
            fp_files = [f for f in os.listdir(self.errors_dir) if f.startswith('fp_') and f.endswith('.jpg')]
            fn_files = [f for f in os.listdir(self.errors_dir) if f.startswith('fn_') and f.endswith('.jpg')]

            if fp_files:
                fp_group = QGroupBox("误检样本 (False Positive)")
                fp_layout = QHBoxLayout(fp_group)
                for filename in fp_files[:5]:
                    img_path = os.path.join(self.errors_dir, filename)
                    pixmap = self.load_image(img_path)
                    label = QLabel()
                    label.setPixmap(pixmap.scaled(150, 100, Qt.KeepAspectRatio))
                    label.setToolTip(filename)
                    fp_layout.addWidget(label)
                layout.addWidget(fp_group)

            if fn_files:
                fn_group = QGroupBox("漏检样本 (False Negative)")
                fn_layout = QHBoxLayout(fn_group)
                for filename in fn_files[:5]:
                    img_path = os.path.join(self.errors_dir, filename)
                    pixmap = self.load_image(img_path)
                    label = QLabel()
                    label.setPixmap(pixmap.scaled(150, 100, Qt.KeepAspectRatio))
                    label.setToolTip(filename)
                    fn_layout.addWidget(label)
                layout.addWidget(fn_group)

    # ============================================================
    #  工具方法
    # ============================================================

    def load_image(self, path):
        img = cv2.imread(path)
        if img is None:
            return QPixmap()
        img_rgb = cast(np.ndarray, cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        h, w, ch = img_rgb.shape
        bytes_per_line = ch * w
        q_img = QImage(img_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        return QPixmap.fromImage(q_img)


if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = EvaluationGUI()
    window.show()
    sys.exit(app.exec())
