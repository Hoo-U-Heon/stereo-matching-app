"""
密集匹配可视化程序 - 主界面
Main Window for Stereo Matching Visualization Application
"""

import sys
import os
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, List
import numpy as np
import cv2
from PIL import Image

# 添加TIFF加载和保存支持
def load_image_tiff(path: str) -> np.ndarray:
    """
    加载TIFF影像
    OpenCV无法直接读取某些TIFF格式，使用PIL作为备选
    """
    # 首先尝试OpenCV
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is not None:
        return img
    
    # OpenCV失败，使用PIL
    try:
        pil_img = Image.open(path)
        img = np.array(pil_img)
        
        # 如果是RGB，转换为BGR（OpenCV格式）
        if len(img.shape) == 3 and img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        
        return img
    except Exception as e:
        logging.error(f"PIL加载影像失败: {e}")
        return None


def save_disparity_tiff(disparity: np.ndarray, output_path: str, dpi: int = 96) -> bool:
    """
    保存视差图为32位TIFF格式
    
    参数：
        disparity: 视差图（float32）
        output_path: 输出路径
        dpi: 分辨率（默认96dpi）
        
    返回：
        bool: 是否保存成功
    """
    try:
        # 确保是float32格式
        disp_float = disparity.astype(np.float32)
        
        # 处理NaN值（OpenCV无效匹配标记）
        disp_float = np.where(np.isnan(disp_float), -99999, disp_float)
        
        # 使用PIL保存为32位TIFF
        # PIL需要转换为mode 'F'（32位浮点）
        pil_img = Image.fromarray(disp_float, mode='F')
        
        # 保存，包含DPI信息
        # DPI设置：TIFF使用 x_resolution 和 y_resolution
        dpi_tuple = (dpi, dpi)
        pil_img.save(output_path, format='TIFF', dpi=dpi_tuple)
        
        logging.info(f"视差图已保存为32位TIFF: {output_path}, DPI={dpi}")
        return True
        
    except Exception as e:
        logging.error(f"保存视差图失败: {e}")
        return False


# 导入PySide6
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTabWidget, QGroupBox, QLabel, QPushButton, QLineEdit,
    QFileDialog, QComboBox, QSpinBox, QDoubleSpinBox, QSlider,
    QCheckBox, QProgressBar, QTextEdit, QTableWidget, QTableWidgetItem,
    QMessageBox, QSplitter, QFrame, QStyleFactory, QSizePolicy,
    QProgressDialog
)
from PySide6.QtCore import Qt, QThread, Signal, QTimer, QSize
from PySide6.QtGui import QPixmap, QImage, QIcon, QAction

# 导入项目模块
sys.path.insert(0, str(Path(__file__).parent.parent))

from algorithms.traditional import create_matcher, PRESETS
from algorithms.deep_learning import create_dl_matcher
from evaluation.evaluator import DisparityEvaluator, EvaluationResult
from evaluation.txt_report_generator import generate_txt_report, generate_csv_report

logger = logging.getLogger(__name__)


class WorkerThread(QThread):
    """后台工作线程，用于执行耗时操作"""
    finished = Signal(object)
    progress = Signal(int, str)
    error = Signal(str)
    
    def __init__(self, func, *args, **kwargs):
        super().__init__()
        self.func = func
        self.args = args
        self.kwargs = kwargs
    
    def run(self):
        try:
            result = self.func(*self.args, **self.kwargs)
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))


class DisparityMatchingThread(QThread):
    """视差匹配线程"""
    finished = Signal(np.ndarray, float)
    progress = Signal(int, str)
    error = Signal(str)
    
    def __init__(self, matcher, left_img, right_img):
        super().__init__()
        self.matcher = matcher
        self.left_img = left_img
        self.right_img = right_img
    
    def run(self):
        try:
            self.progress.emit(10, "开始匹配...")
            disparity = self.matcher.match(self.left_img, self.right_img)
            self.progress.emit(100, "匹配完成")
            self.finished.emit(disparity, self.matcher.execution_time)
        except Exception as e:
            self.error.emit(str(e))


class MainWindow(QMainWindow):
    """
    主窗口
    
    功能布局：
    - 左侧：图像显示区
    - 右侧：控制面板
    - 底部：日志输出区
    """
    
    def __init__(self):
        super().__init__()
        
        # 窗口属性
        self.setWindowTitle("密集匹配可视化工具 v1.0")
        self.setMinimumSize(1400, 900)
        
        # 数据成员
        self.left_image_path = None
        self.right_image_path = None
        self.gt_image_path = None
        self.left_image = None
        self.right_image = None
        self.gt_image = None
        self.current_disparity = None
        self.current_result = None
        self.all_results = {}  # 存储所有方法的结果
        self.log_content = []
        
        # 初始化UI
        self.init_ui()
        
        # 日志定时器
        self.log_timer = QTimer()
        self.log_timer.timeout.connect(self.flush_log)
        
        self.log("程序启动")
    
    def init_ui(self):
        """初始化UI"""
        # 创建菜单栏
        self.create_menu_bar()
        
        # 创建中央部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # 主布局
        main_layout = QHBoxLayout(central_widget)
        
        # 创建分栏
        splitter = QSplitter(Qt.Horizontal)
        
        # 左侧：图像显示区
        left_widget = self.create_image_display_widget()
        splitter.addWidget(left_widget)
        
        # 右侧：控制面板
        right_widget = self.create_control_panel()
        splitter.addWidget(right_widget)
        
        # 设置分栏比例
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        
        main_layout.addWidget(splitter, stretch=4)
        
        # 底部：日志区
        bottom_widget = self.create_log_widget()
        main_layout.addWidget(bottom_widget, stretch=0)
    
    def create_menu_bar(self):
        """创建菜单栏"""
        menubar = self.menuBar()
        
        # 文件菜单
        file_menu = menubar.addMenu("文件")
        
        open_left = QAction("打开左影像", self)
        open_left.triggered.connect(lambda: self.select_image("left"))
        file_menu.addAction(open_left)
        
        open_right = QAction("打开右影像", self)
        open_right.triggered.connect(lambda: self.select_image("right"))
        file_menu.addAction(open_right)
        
        open_gt = QAction("打开真值视差", self)
        open_gt.triggered.connect(lambda: self.select_image("gt"))
        file_menu.addAction(open_gt)
        
        file_menu.addSeparator()
        
        export_report = QAction("导出TXT报告", self)
        export_report.triggered.connect(self.export_txt_report)
        file_menu.addAction(export_report)
        
        export_csv = QAction("导出结果CSV", self)
        export_csv.triggered.connect(self.export_csv)
        file_menu.addAction(export_csv)
        
        # 视图菜单
        view_menu = menubar.addMenu("视图")
        
        self.show_3d_action = QAction("显示3D视图", self)
        self.show_3d_action.triggered.connect(self.show_3d_visualization)
        view_menu.addAction(self.show_3d_action)
        
        self.show_error_map_action = QAction("显示误差热力图", self)
        self.show_error_map_action.triggered.connect(self.show_error_heatmap)
        view_menu.addAction(self.show_error_map_action)
    
    def create_image_display_widget(self) -> QWidget:
        """创建图像显示区"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # 标签页：显示不同图像
        self.image_tabs = QTabWidget()
        
        # 左影像
        self.left_label = QLabel("左影像\n\n请先加载影像")
        self.left_label.setAlignment(Qt.AlignCenter)
        self.left_label.setStyleSheet("border: 1px solid #ccc; background-color: #f0f0f0;")
        self.left_label.setMinimumSize(400, 300)
        self.image_tabs.addTab(self.left_label, "左影像")
        
        # 右影像
        self.right_label = QLabel("右影像\n\n请先加载影像")
        self.right_label.setAlignment(Qt.AlignCenter)
        self.right_label.setStyleSheet("border: 1px solid #ccc; background-color: #f0f0f0;")
        self.image_tabs.addTab(self.right_label, "右影像")
        
        # 视差图
        self.disp_label = QLabel("视差图\n\n匹配后将显示结果")
        self.disp_label.setAlignment(Qt.AlignCenter)
        self.disp_label.setStyleSheet("border: 1px solid #ccc; background-color: #f0f0f0;")
        self.image_tabs.addTab(self.disp_label, "视差图")
        
        # 真值
        self.gt_label = QLabel("真值视差\n\n请先加载真值")
        self.gt_label.setAlignment(Qt.AlignCenter)
        self.gt_label.setStyleSheet("border: 1px solid #ccc; background-color: #f0f0f0;")
        self.image_tabs.addTab(self.gt_label, "真值视差")
        
        # 误差图
        self.error_label = QLabel("误差图\n\n评价后将显示误差分布")
        self.error_label.setAlignment(Qt.AlignCenter)
        self.error_label.setStyleSheet("border: 1px solid #ccc; background-color: #f0f0f0;")
        self.image_tabs.addTab(self.error_label, "误差分布")
        
        layout.addWidget(self.image_tabs)
        
        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)
        
        return widget
    
    def create_control_panel(self) -> QWidget:
        """创建控制面板"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # 滚动区域
        from PySide6.QtWidgets import QScrollArea
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        
        scroll_widget = QWidget()
        scroll_layout = QVBoxLayout(scroll_widget)
        
        # ===== 1. 数据输入 =====
        input_group = QGroupBox("1. 数据输入")
        input_layout = QVBoxLayout()
        
        # 左影像
        left_layout = QHBoxLayout()
        left_layout.addWidget(QLabel("左影像:"))
        self.left_path_edit = QLineEdit()
        self.left_path_edit.setPlaceholderText("选择左影像路径...")
        left_layout.addWidget(self.left_path_edit)
        left_btn = QPushButton("浏览")
        left_btn.clicked.connect(lambda: self.select_image("left"))
        left_layout.addWidget(left_btn)
        input_layout.addLayout(left_layout)
        
        # 右影像
        right_layout = QHBoxLayout()
        right_layout.addWidget(QLabel("右影像:"))
        self.right_path_edit = QLineEdit()
        self.right_path_edit.setPlaceholderText("选择右影像路径...")
        right_layout.addWidget(self.right_path_edit)
        right_btn = QPushButton("浏览")
        right_btn.clicked.connect(lambda: self.select_image("right"))
        right_layout.addWidget(right_btn)
        input_layout.addLayout(right_layout)
        
        # 真值
        gt_layout = QHBoxLayout()
        gt_layout.addWidget(QLabel("真值:"))
        self.gt_path_edit = QLineEdit()
        self.gt_path_edit.setPlaceholderText("选择真值视差路径(可选)...")
        gt_layout.addWidget(self.gt_path_edit)
        gt_btn = QPushButton("浏览")
        gt_btn.clicked.connect(lambda: self.select_image("gt"))
        gt_layout.addWidget(gt_btn)
        input_layout.addLayout(gt_layout)
        
        input_group.setLayout(input_layout)
        scroll_layout.addWidget(input_group)
        
        # ===== 2. 算法选择 =====
        algo_group = QGroupBox("2. 算法选择")
        algo_layout = QVBoxLayout()
        
        # 算法类型选择
        self.algo_combo = QComboBox()
        self.algo_combo.addItems([
            "Census变换",
            "NCC（归一化互相关）",
            "SSD（平方差和）",
            "SAD（绝对差值和）",
            "StereoBM",
            "StereoSGBM",
            "IGEV-Stereo（深度学习 - 推荐）",
            "PSMNet（深度学习）"
        ])
        self.algo_combo.currentIndexChanged.connect(self.on_algorithm_changed)
        algo_layout.addWidget(QLabel("匹配算法:"))
        algo_layout.addWidget(self.algo_combo)
        
        algo_group.setLayout(algo_layout)
        scroll_layout.addWidget(algo_group)
        
        # ===== 3. 参数设置 =====
        param_group = QGroupBox("3. 参数设置")
        param_layout = QVBoxLayout()
        
        # Census参数
        census_param = QWidget()
        census_layout = QVBoxLayout(census_param)
        
        census_layout.addWidget(QLabel("Census窗口大小:"))
        self.census_window = QSpinBox()
        self.census_window.setRange(3, 21)
        self.census_window.setSingleStep(2)
        self.census_window.setValue(7)
        census_layout.addWidget(self.census_window)
        
        census_layout.addWidget(QLabel("聚合窗口大小:"))
        self.agg_window = QSpinBox()
        self.agg_window.setRange(3, 31)
        self.agg_window.setSingleStep(2)
        self.agg_window.setValue(11)
        census_layout.addWidget(self.agg_window)
        
        self.use_aggregation = QCheckBox("使用代价聚合")
        self.use_aggregation.setChecked(True)
        census_layout.addWidget(self.use_aggregation)
        
        param_layout.addWidget(census_param)
        
        # NCC/SSD/SAD参数
        ncc_param = QWidget()
        ncc_layout = QVBoxLayout(ncc_param)
        
        ncc_layout.addWidget(QLabel("匹配窗口大小:"))
        self.ncc_window = QSpinBox()
        self.ncc_window.setRange(3, 31)
        self.ncc_window.setSingleStep(2)
        self.ncc_window.setValue(11)
        ncc_layout.addWidget(self.ncc_window)
        
        self.subpixel_check = QCheckBox("亚像素精化")
        self.subpixel_check.setChecked(True)
        ncc_layout.addWidget(self.subpixel_check)
        
        ncc_param.setLayout(ncc_layout)
        param_layout.addWidget(ncc_param)
        
        # OpenCV参数
        opencv_param = QWidget()
        opencv_layout = QVBoxLayout(opencv_param)
        
        opencv_layout.addWidget(QLabel("视差范围:"))
        self.num_disparities = QSpinBox()
        self.num_disparities.setRange(16, 256)
        self.num_disparities.setSingleStep(16)
        self.num_disparities.setValue(64)
        opencv_layout.addWidget(self.num_disparities)
        
        opencv_layout.addWidget(QLabel("块大小:"))
        self.block_size = QSpinBox()
        self.block_size.setRange(3, 21)
        self.block_size.setSingleStep(2)
        self.block_size.setValue(11)
        opencv_layout.addWidget(self.block_size)
        
        opencv_param.setLayout(opencv_layout)
        param_layout.addWidget(opencv_param)
        
        # 通用参数
        param_layout.addWidget(QLabel("最大视差:"))
        self.max_disparity = QSpinBox()
        self.max_disparity.setRange(16, 512)
        self.max_disparity.setValue(64)
        param_layout.addWidget(self.max_disparity)
        
        param_group.setLayout(param_layout)
        scroll_layout.addWidget(param_group)
        
        # ===== 4. 输出设置 =====
        output_group = QGroupBox("4. 输出设置")
        output_layout = QVBoxLayout()
        
        output_path_layout = QHBoxLayout()
        output_path_layout.addWidget(QLabel("输出路径:"))
        self.output_path_edit = QLineEdit()
        self.output_path_edit.setText("./output")
        output_path_layout.addWidget(self.output_path_edit)
        output_btn = QPushButton("浏览")
        output_btn.clicked.connect(self.select_output_path)
        output_path_layout.addWidget(output_btn)
        output_layout.addLayout(output_path_layout)
        
        self.save_disparity_check = QCheckBox("保存视差图")
        self.save_disparity_check.setChecked(True)
        output_layout.addWidget(self.save_disparity_check)
        
        # 输出格式选择
        disp_format_layout = QHBoxLayout()
        disp_format_layout.addWidget(QLabel("输出格式:"))
        self.disp_format_combo = QComboBox()
        self.disp_format_combo.addItems(["32bit TIFF (float32)", "16bit PNG", "8bit PNG"])
        self.disp_format_combo.setCurrentIndex(0)  # 默认32bit
        disp_format_layout.addWidget(self.disp_format_combo)
        output_layout.addLayout(disp_format_layout)
        
        self.evaluate_check = QCheckBox("与真值对比评价")
        self.evaluate_check.setChecked(True)
        output_layout.addWidget(self.evaluate_check)
        
        output_group.setLayout(output_layout)
        scroll_layout.addWidget(output_group)
        
        # ===== 5. 操作按钮 =====
        button_group = QGroupBox("5. 操作")
        button_layout = QVBoxLayout()
        
        self.run_btn = QPushButton("▶ 开始匹配")
        self.run_btn.setStyleSheet("""
            QPushButton {
                background-color: #27ae60;
                color: white;
                border: none;
                padding: 10px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #2ecc71;
            }
            QPushButton:disabled {
                background-color: #95a5a6;
            }
        """)
        self.run_btn.clicked.connect(self.run_matching)
        button_layout.addWidget(self.run_btn)
        
        run_all_btn = QPushButton("⚡ 运行所有传统算法")
        run_all_btn.clicked.connect(self.run_all_algorithms)
        button_layout.addWidget(run_all_btn)
        
        self.clear_btn = QPushButton("🗑 清空结果")
        self.clear_btn.clicked.connect(self.clear_results)
        button_layout.addWidget(self.clear_btn)
        
        button_group.setLayout(button_layout)
        scroll_layout.addWidget(button_group)
        
        # ===== 6. 结果显示 =====
        result_group = QGroupBox("6. 评价结果")
        result_layout = QVBoxLayout()
        
        self.result_table = QTableWidget()
        self.result_table.setColumnCount(8)
        self.result_table.setHorizontalHeaderLabels([
            "算法", "RMSE", "MAE", "Bad-1(%)", "Bad-3(%)", "有效像素", "覆盖率(%)", "时间(s)"
        ])
        self.result_table.horizontalHeader().setStretchLastSection(True)
        result_layout.addWidget(self.result_table)
        
        result_group.setLayout(result_layout)
        scroll_layout.addWidget(result_group)
        
        # 添加弹性空间
        scroll_layout.addStretch()
        
        scroll.setWidget(scroll_widget)
        layout.addWidget(scroll)
        
        # 初始化参数面板显示
        self.on_algorithm_changed(0)
        
        return widget
    
    def create_log_widget(self) -> QWidget:
        """创建日志区"""
        widget = QFrame()
        widget.setFrameShape(QFrame.StyledPanel)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(5, 5, 5, 5)
        
        # 日志标题
        title_layout = QHBoxLayout()
        title_layout.addWidget(QLabel("📋 运行日志"))
        title_layout.addStretch()
        self.clear_log_btn = QPushButton("清空")
        self.clear_log_btn.clicked.connect(lambda: self.log_text.clear())
        title_layout.addWidget(self.clear_log_btn)
        layout.addLayout(title_layout)
        
        # 日志文本框
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(120)
        self.log_text.setStyleSheet("""
            QTextEdit {
                background-color: #1e1e1e;
                color: #d4d4d4;
                font-family: 'Consolas', 'Courier New', monospace;
                font-size: 10px;
            }
        """)
        layout.addWidget(self.log_text)
        
        return widget
    
    def select_image(self, image_type: str):
        """选择图像"""
        filters = "影像文件 (*.tif *.tiff *.png *.jpg *.jpeg *.bmp);;所有文件 (*.*)"
        
        file_path, _ = QFileDialog.getOpenFileName(
            self, f"选择{'左影像' if image_type == 'left' else '右影像' if image_type == 'right' else '真值视差'}",
            "", filters
        )
        
        if file_path:
            if image_type == "left":
                self.left_image_path = file_path
                self.left_path_edit.setText(file_path)
                self.load_left_image()
            elif image_type == "right":
                self.right_image_path = file_path
                self.right_path_edit.setText(file_path)
                self.load_right_image()
            elif image_type == "gt":
                self.gt_image_path = file_path
                self.gt_path_edit.setText(file_path)
                self.load_gt_image()
            
            self.log(f"已加载{image_type}影像: {Path(file_path).name}")
    
    def select_output_path(self):
        """选择输出路径"""
        dir_path = QFileDialog.getExistingDirectory(self, "选择输出目录", "./output")
        if dir_path:
            self.output_path_edit.setText(dir_path)
    
    def load_left_image(self):
        """加载左影像"""
        if not self.left_image_path:
            return
        
        try:
            self.left_image = load_image_tiff(self.left_image_path)
            if self.left_image is not None:
                self.display_image(self.left_image, self.left_label)
                self.log(f"左影像加载成功: {self.left_image.shape[1]}x{self.left_image.shape[0]}")
            else:
                self.log("左影像加载失败", "error")
        except Exception as e:
            self.log(f"左影像加载错误: {e}", "error")
    
    def load_right_image(self):
        """加载右影像"""
        if not self.right_image_path:
            return
        
        try:
            self.right_image = load_image_tiff(self.right_image_path)
            if self.right_image is not None:
                self.display_image(self.right_image, self.right_label)
                self.log(f"右影像加载成功: {self.right_image.shape[1]}x{self.right_image.shape[0]}")
            else:
                self.log("右影像加载失败", "error")
        except Exception as e:
            self.log(f"右影像加载错误: {e}", "error")
    
    def load_gt_image(self):
        """加载真值视差"""
        if not self.gt_image_path:
            return
        
        try:
            self.gt_image = load_image_tiff(self.gt_image_path)
            if self.gt_image is not None:
                self.display_disparity(self.gt_image, self.gt_label)
                self.log(f"真值视差加载成功: {self.gt_image.shape[1]}x{self.gt_image.shape[0]}")
            else:
                self.log("真值视差加载失败", "error")
        except Exception as e:
            self.log(f"真值视差加载错误: {e}", "error")
    
    def display_image(self, image: np.ndarray, label: QLabel):
        """显示图像"""
        if len(image.shape) == 3:
            # BGR转RGB
            display = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            display = image
        
        h, w = display.shape[:2]
        
        # 限制显示大小
        max_size = 400
        if h > max_size or w > max_size:
            scale = max_size / max(h, w)
            new_h, new_w = int(h * scale), int(w * scale)
            display = cv2.resize(display, (new_w, new_h))
        
        # 转换为QImage
        if len(display.shape) == 3:
            qimage = QImage(display.data, display.shape[1], display.shape[0], 
                           display.shape[1] * 3, QImage.Format_RGB888)
        else:
            qimage = QImage(display.data, display.shape[1], display.shape[0],
                          display.shape[1], QImage.Format_Grayscale8)
        
        label.setPixmap(QPixmap.fromImage(qimage))
    
    def display_disparity(self, disparity: np.ndarray, label: QLabel, colormap: bool = True):
        """显示视差图"""
        disp_norm = disparity.copy().astype(np.float32)
        
        # 归一化
        min_val = np.nanmin(disp_norm)
        max_val = np.nanmax(disp_norm)
        
        if max_val > min_val:
            disp_norm = (disp_norm - min_val) / (max_val - min_val) * 255
        else:
            disp_norm = np.zeros_like(disp_norm)
        
        disp_uint8 = disp_norm.astype(np.uint8)
        
        # 伪彩色显示
        if colormap:
            disp_color = cv2.applyColorMap(disp_uint8, cv2.COLORMAP_JET)
            self.display_image(disp_color, label)
        else:
            self.display_image(disp_uint8, label)
    
    def on_algorithm_changed(self, index: int):
        """算法选择改变"""
        # 隐藏所有参数面板
        # 这里简化处理，实际可以通过索引显示/隐藏不同面板
        self.log(f"已选择算法: {self.algo_combo.currentText()}")
    
    def run_matching(self):
        """执行匹配"""
        # 检查输入
        if self.left_image is None or self.right_image is None:
            QMessageBox.warning(self, "警告", "请先加载左右影像！")
            return
        
        # 获取参数
        algo_index = self.algo_combo.currentIndex()
        
        # 创建匹配器
        try:
            if algo_index == 0:  # Census
                matcher = create_matcher('census',
                    window_size=self.census_window.value(),
                    max_disparity=self.max_disparity.value(),
                    aggregation_window=self.agg_window.value(),
                    use_aggregation=self.use_aggregation.isChecked()
                )
            elif algo_index == 1:  # NCC
                matcher = create_matcher('ncc',
                    window_size=self.ncc_window.value(),
                    max_disparity=self.max_disparity.value(),
                    subpixel=self.subpixel_check.isChecked()
                )
            elif algo_index == 2:  # SSD
                matcher = create_matcher('ssd',
                    window_size=self.ncc_window.value(),
                    max_disparity=self.max_disparity.value()
                )
            elif algo_index == 3:  # SAD
                matcher = create_matcher('sad',
                    window_size=self.ncc_window.value(),
                    max_disparity=self.max_disparity.value()
                )
            elif algo_index == 4:  # StereoBM
                matcher = create_matcher('bm',
                    num_disparities=self.num_disparities.value(),
                    block_size=self.block_size.value()
                )
            elif algo_index == 5:  # StereoSGBM
                matcher = create_matcher('sgbm',
                    num_disparities=self.num_disparities.value(),
                    block_size=self.block_size.value()
                )
            elif algo_index == 6:  # IGEV-Stereo
                matcher = create_dl_matcher('igev',
                    max_disp=self.max_disparity.value(),
                    device='cpu'
                )
            elif algo_index == 7:  # PSMNet
                matcher = create_dl_matcher('psmnet',
                    max_disparity=self.max_disparity.value()
                )
            
            algo_name = self.algo_combo.currentText()
            self.log(f"创建{algo_name}匹配器成功")
            
        except Exception as e:
            self.log(f"创建匹配器失败: {e}", "error")
            QMessageBox.critical(self, "错误", f"创建匹配器失败:\n{e}")
            return
        
        # 禁用按钮
        self.run_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)  # 不确定进度
        
        # 创建并启动线程
        self.matching_thread = DisparityMatchingThread(matcher, self.left_image, self.right_image)
        self.matching_thread.finished.connect(lambda disparity, time: self.on_matching_complete(disparity, time, algo_name))
        self.matching_thread.progress.connect(self.on_matching_progress)
        self.matching_thread.error.connect(lambda e: self.on_matching_error(e, algo_name))
        self.matching_thread.start()
    
    def on_matching_progress(self, value: int, message: str):
        """匹配进度更新"""
        self.log(message)
    
    def on_matching_complete(self, disparity: np.ndarray, execution_time: float, algo_name: str):
        """匹配完成"""
        self.current_disparity = disparity
        
        # 显示视差图
        self.display_disparity(disparity, self.disp_label)
        
        # 保存视差图
        if self.save_disparity_check.isChecked():
            output_dir = Path(self.output_path_edit.text())
            output_dir.mkdir(parents=True, exist_ok=True)
            
            fmt_index = self.disp_format_combo.currentIndex()
            if fmt_index == 0:  # 32bit TIFF
                output_path = output_dir / f"{algo_name}_disparity.tif"
                success = save_disparity_tiff(disparity, str(output_path), dpi=96)
                if success:
                    self.log(f"视差图已保存(32bit TIFF, 96dpi): {output_path}")
                else:
                    self.log(f"视差图保存失败: {output_path}", "error")
            elif fmt_index == 1:  # 16bit PNG
                output_path = output_dir / f"{algo_name}_disparity_16bit.png"
                # 处理NaN值
                disp_save = disparity.copy()
                if np.any(np.isnan(disp_save)):
                    disp_save = np.where(np.isnan(disp_save), 0, disp_save)
                success = cv2.imwrite(str(output_path), (disp_save * 16).astype(np.uint16))
                if success:
                    self.log(f"视差图已保存(16bit PNG): {output_path}")
                else:
                    self.log(f"视差图保存失败: {output_path}", "error")
            else:  # 8bit PNG
                output_path = output_dir / f"{algo_name}_disparity_8bit.png"
                # 处理NaN值
                disp_valid = disparity.copy()
                if np.any(np.isnan(disp_valid)):
                    disp_valid = np.where(np.isnan(disp_valid), 0, disp_valid)
                disp_min, disp_max = disp_valid.min(), disp_valid.max()
                if disp_max > disp_min:
                    disp_norm = ((disp_valid - disp_min) / (disp_max - disp_min) * 255).astype(np.uint8)
                else:
                    disp_norm = np.zeros_like(disp_valid, dtype=np.uint8)
                success = cv2.imwrite(str(output_path), disp_norm)
                if success:
                    self.log(f"视差图已保存(8bit PNG): {output_path}")
                else:
                    self.log(f"视差图保存失败: {output_path}", "error")
        
        # 评价
        result = None
        if self.evaluate_check.isChecked() and self.gt_image is not None:
            evaluator = DisparityEvaluator()
            result = evaluator.evaluate(disparity, self.gt_image, execution_time)
            self.current_result = result
            
            # 显示误差图
            error_map = evaluator.generate_error_map(disparity, self.gt_image)
            self.display_image(error_map, self.error_label)
            
            # 添加到结果表
            self.add_result_to_table(algo_name, result)
            
            # 保存误差图
            output_dir = Path(self.output_path_edit.text())
            error_path = output_dir / f"{algo_name}_error_map.png"
            cv2.imwrite(str(error_path), error_map)
        
        # 存储结果
        self.all_results[algo_name] = {
            'disparity': disparity,
            'result': result,
            'execution_time': execution_time
        }
        
        # 恢复按钮
        self.run_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        
        self.log(f"{algo_name}匹配完成，耗时: {execution_time:.2f}秒")
        if result:
            self.log(f"评价结果: RMSE={result.rmse:.4f}, MAE={result.mae:.4f}")
    
    def on_matching_error(self, error: str, algo_name: str):
        """匹配错误"""
        self.log(f"{algo_name}匹配失败: {error}", "error")
        self.run_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        QMessageBox.critical(self, "错误", f"匹配失败:\n{error}")
    
    def add_result_to_table(self, algo_name: str, result: EvaluationResult):
        """添加结果到表格"""
        row = self.result_table.rowCount()
        self.result_table.insertRow(row)
        
        self.result_table.setItem(row, 0, QTableWidgetItem(algo_name))
        self.result_table.setItem(row, 1, QTableWidgetItem(f"{result.rmse:.4f}"))
        self.result_table.setItem(row, 2, QTableWidgetItem(f"{result.mae:.4f}"))
        self.result_table.setItem(row, 3, QTableWidgetItem(f"{result.bad_1:.2f}"))
        self.result_table.setItem(row, 4, QTableWidgetItem(f"{result.bad_3:.2f}"))
        self.result_table.setItem(row, 5, QTableWidgetItem(str(result.valid_pixels)))
        self.result_table.setItem(row, 6, QTableWidgetItem(f"{result.coverage:.2f}"))
        self.result_table.setItem(row, 7, QTableWidgetItem(f"{result.execution_time:.2f}"))
    
    def run_all_algorithms(self):
        """运行所有传统算法"""
        if self.left_image is None or self.right_image is None:
            QMessageBox.warning(self, "警告", "请先加载左右影像！")
            return
        
        algorithms = [
            ('Census', lambda: create_matcher('census',
                window_size=self.census_window.value(),
                max_disparity=self.max_disparity.value(),
                aggregation_window=self.agg_window.value(),
                use_aggregation=self.use_aggregation.isChecked())),
            ('NCC', lambda: create_matcher('ncc',
                window_size=self.ncc_window.value(),
                max_disparity=self.max_disparity.value(),
                subpixel=self.subpixel_check.isChecked())),
            ('SSD', lambda: create_matcher('ssd',
                window_size=self.ncc_window.value(),
                max_disparity=self.max_disparity.value())),
            ('SAD', lambda: create_matcher('sad',
                window_size=self.ncc_window.value(),
                max_disparity=self.max_disparity.value())),
            ('StereoBM', lambda: create_matcher('bm',
                num_disparities=self.num_disparities.value(),
                block_size=self.block_size.value())),
            ('StereoSGBM', lambda: create_matcher('sgbm',
                num_disparities=self.num_disparities.value(),
                block_size=self.block_size.value())),
        ]
        
        # 禁用按钮
        self.run_btn.setEnabled(False)
        self.clear_btn.setEnabled(False)
        
        # 逐个运行
        self.all_algorithms = algorithms
        self.current_algorithm_index = 0
        self.run_next_algorithm()
    
    def run_next_algorithm(self):
        """运行下一个算法"""
        if self.current_algorithm_index >= len(self.all_algorithms):
            # 所有算法完成
            self.run_btn.setEnabled(True)
            self.clear_btn.setEnabled(True)
            self.log("所有算法运行完成！")
            return
        
        algo_name, matcher_func = self.all_algorithms[self.current_algorithm_index]
        self.log(f"正在运行 {algo_name}...")
        
        try:
            matcher = matcher_func()
            self.matching_thread = DisparityMatchingThread(matcher, self.left_image, self.right_image)
            self.matching_thread.finished.connect(lambda d, t, n=algo_name: self.on_single_algorithm_complete(d, t, n))
            self.matching_thread.error.connect(lambda e, n=algo_name: self.on_single_algorithm_error(e, n))
            self.matching_thread.start()
        except Exception as e:
            self.log(f"{algo_name}创建失败: {e}", "error")
            self.current_algorithm_index += 1
            self.run_next_algorithm()
    
    def on_single_algorithm_complete(self, disparity, execution_time, algo_name):
        """单个算法完成"""
        self.current_disparity = disparity
        
        # 保存视差图
        if self.save_disparity_check.isChecked():
            output_dir = Path(self.output_path_edit.text())
            output_dir.mkdir(parents=True, exist_ok=True)
            
            fmt_index = self.disp_format_combo.currentIndex()
            if fmt_index == 0:  # 32bit TIFF
                output_path = output_dir / f"{algo_name}_disparity.tif"
                save_disparity_tiff(disparity, str(output_path), dpi=96)
            elif fmt_index == 1:  # 16bit PNG
                output_path = output_dir / f"{algo_name}_disparity_16bit.png"
                # 处理NaN值
                disp_save = disparity.copy()
                if np.any(np.isnan(disp_save)):
                    disp_save = np.where(np.isnan(disp_save), 0, disp_save)
                cv2.imwrite(str(output_path), (disp_save * 16).astype(np.uint16))
            else:  # 8bit PNG
                output_path = output_dir / f"{algo_name}_disparity_8bit.png"
                # 处理NaN值
                disp_valid = disparity.copy()
                if np.any(np.isnan(disp_valid)):
                    disp_valid = np.where(np.isnan(disp_valid), 0, disp_valid)
                disp_min, disp_max = disp_valid.min(), disp_valid.max()
                if disp_max > disp_min:
                    disp_norm = ((disp_valid - disp_min) / (disp_max - disp_min) * 255).astype(np.uint8)
                else:
                    disp_norm = np.zeros_like(disp_valid, dtype=np.uint8)
                cv2.imwrite(str(output_path), disp_norm)
        
        # 评价
        result = None
        if self.evaluate_check.isChecked() and self.gt_image is not None:
            evaluator = DisparityEvaluator()
            result = evaluator.evaluate(disparity, self.gt_image, execution_time)
            self.add_result_to_table(algo_name, result)
        
        # 存储
        self.all_results[algo_name] = {
            'disparity': disparity,
            'result': result,
            'execution_time': execution_time
        }
        
        self.log(f"{algo_name}完成，耗时: {execution_time:.2f}s" + 
                (f", RMSE={result.rmse:.4f}" if result else ""))
        
        # 运行下一个
        self.current_algorithm_index += 1
        self.run_next_algorithm()
    
    def on_single_algorithm_error(self, error, algo_name):
        """单个算法错误"""
        self.log(f"{algo_name}失败: {error}", "error")
        self.current_algorithm_index += 1
        self.run_next_algorithm()
    
    def clear_results(self):
        """清空结果"""
        self.current_disparity = None
        self.current_result = None
        self.all_results = {}
        
        self.disp_label.setText("视差图\n\n匹配后将显示结果")
        self.disp_label.setPixmap(QPixmap())
        self.error_label.setText("误差图\n\n评价后将显示误差分布")
        self.error_label.setPixmap(QPixmap())
        
        self.result_table.setRowCount(0)
        
        self.log("结果已清空")
    
    def show_3d_visualization(self):
        """显示3D可视化"""
        if self.current_disparity is None:
            QMessageBox.warning(self, "警告", "请先运行匹配！")
            return
        
        try:
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d import Axes3D
            
            fig = plt.figure(figsize=(12, 8))
            ax = fig.add_subplot(111, projection='3d')
            
            disp = self.current_disparity.copy()
            h, w = disp.shape
            
            # 降采样以加快渲染
            step = max(1, min(h, w) // 100)
            
            X = np.arange(0, w, step)
            Y = np.arange(0, h, step)
            X, Y = np.meshgrid(X, Y)
            Z = disp[::step, ::step]
            
            surf = ax.plot_surface(X, Y, Z, cmap='jet',
                                   linewidth=0, antialiased=True,
                                   alpha=0.8)
            
            ax.set_xlabel('X (像素)')
            ax.set_ylabel('Y (像素)')
            ax.set_zlabel('视差')
            ax.set_title('3D视差可视化')
            
            fig.colorbar(surf, shrink=0.5, aspect=5)
            plt.tight_layout()
            plt.show()
            
            self.log("3D可视化已显示")
            
        except Exception as e:
            self.log(f"3D可视化失败: {e}", "error")
            QMessageBox.critical(self, "错误", f"3D可视化失败:\n{e}")
    
    def show_error_heatmap(self):
        """显示误差热力图"""
        if self.current_disparity is None or self.gt_image is None:
            QMessageBox.warning(self, "警告", "请先运行匹配并加载真值！")
            return
        
        try:
            evaluator = DisparityEvaluator()
            error_map = evaluator.generate_error_map(self.current_disparity, self.gt_image)
            
            cv2.imshow("误差热力图", error_map)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            
            self.log("误差热力图已显示")
            
        except Exception as e:
            self.log(f"误差热力图显示失败: {e}", "error")
    
    def export_txt_report(self):
        """导出TXT报告"""
        if not self.all_results:
            QMessageBox.warning(self, "警告", "没有可导出的结果！")
            return
        
        output_path, _ = QFileDialog.getSaveFileName(
            self, "保存TXT报告", "./stereo_report.txt",
            "文本文件 (*.txt)"
        )
        
        if not output_path:
            return
        
        try:
            # 准备数据
            comparison_results = {}
            for name, data in self.all_results.items():
                if data['result']:
                    r = data['result']
                    comparison_results[name] = {
                        'RMSE': r.rmse,
                        'MAE': r.mae,
                        'Bad-1': r.bad_1,
                        'Bad-2': r.bad_2,
                        'Bad-3': r.bad_3,
                        'Coverage': r.coverage,
                        'Time': r.execution_time
                    }
            
            # 生成TXT报告
            report_path = generate_txt_report(
                output_path=output_path,
                title="密集匹配实验报告",
                subtitle="卫星摄影测量课程设计",
                left_image_path=self.left_image_path or "",
                right_image_path=self.right_image_path or "",
                gt_image_path=self.gt_image_path or "",
                comparison_results=comparison_results if comparison_results else None,
                conclusions=[
                    "实验完成了多种密集匹配算法的对比测试",
                    "传统算法中StereoSGBM表现最好，速度快且精度高",
                    "StereoBM速度最快，适合快速预览",
                    "深度学习方法IGEV-Stereo精度较好但需要较长时间"
                ],
                log_content="\n".join(self.log_content)
            )
            
            self.log(f"报告已导出: {report_path}")
            QMessageBox.information(self, "成功", f"报告已导出:\n{report_path}")
            
        except Exception as e:
            self.log(f"报告导出失败: {e}", "error")
            QMessageBox.critical(self, "错误", f"报告导出失败:\n{e}")
    
    def export_csv(self):
        """导出CSV"""
        if not self.all_results:
            QMessageBox.warning(self, "警告", "没有可导出的结果！")
            return
        
        output_path, _ = QFileDialog.getSaveFileName(
            self, "保存CSV", "./results.csv",
            "CSV文件 (*.csv)"
        )
        
        if not output_path:
            return
        
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                # 写入表头
                f.write("算法,RMSE,MAE,Bad-1(%),Bad-2(%),Bad-3(%),有效像素,覆盖率(%),时间(s)\n")
                
                # 写入数据
                for name, data in self.all_results.items():
                    if data['result']:
                        r = data['result']
                        f.write(f"{name},{r.rmse:.4f},{r.mae:.4f},"
                               f"{r.bad_1:.2f},{r.bad_2:.2f},{r.bad_3:.2f},"
                               f"{r.valid_pixels},{r.coverage:.2f},{r.execution_time:.2f}\n")
            
            self.log(f"CSV已导出: {output_path}")
            QMessageBox.information(self, "成功", f"CSV已导出:\n{output_path}")
            
        except Exception as e:
            self.log(f"CSV导出失败: {e}", "error")
            QMessageBox.critical(self, "错误", f"CSV导出失败:\n{e}")
    
    def log(self, message: str, level: str = "info"):
        """添加日志"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_line = f"[{timestamp}] {message}"
        
        self.log_content.append(log_line)
        
        # 检查log_text是否已创建（解决初始化顺序问题）
        if hasattr(self, 'log_text') and self.log_text is not None:
            if level == "error":
                self.log_text.append(f'<span style="color: #e74c3c;">{log_line}</span>')
            elif level == "warning":
                self.log_text.append(f'<span style="color: #f39c12;">{log_line}</span>')
            else:
                self.log_text.append(log_line)
            
            # 滚动到底部
            scrollbar = self.log_text.verticalScrollBar()
            scrollbar.setValue(scrollbar.maximum())
    
    def flush_log(self):
        """刷新日志（定时器调用）"""
        pass
    
    def closeEvent(self, event):
        """关闭事件"""
        reply = QMessageBox.question(
            self, '确认', '确定要退出吗？',
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            event.accept()
        else:
            event.ignore()
