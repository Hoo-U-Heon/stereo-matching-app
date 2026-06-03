"""
密集匹配可视化程序
Stereo Matching Visualization Application
==========================================

功能：
1. 支持多种密集匹配算法（Census、NCC、SSD、SAD、StereoBM、StereoSGBM、深度学习网络）
2. 实时参数调节和可视化
3. 精度评价（RMSE、MAE、Bad1等）
4. PDF报告生成
5. 3D视差可视化

依赖：
- PySide6: GUI界面
- OpenCV: 图像处理和传统匹配算法
- NumPy: 数值计算
- Matplotlib: 可视化
- PyTorch: 深度学习
- ReportLab: PDF生成
"""

import sys
import os
import time
import logging
from datetime import datetime
from pathlib import Path

# 设置日志
LOG_DIR = Path(__file__).parent / "logs"
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_DIR / f"stereo_app_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log", encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

def check_dependencies():
    """检查依赖包是否安装"""
    required = {
        'PySide6': 'PySide6',
        'cv2': 'opencv-python',
        'numpy': 'numpy',
        'torch': 'torch',
        'matplotlib': 'matplotlib',
        'reportlab': 'reportlab'
    }
    
    missing = []
    for module, package in required.items():
        try:
            __import__(module)
            logger.info(f"✓ {package} 已安装")
        except ImportError:
            missing.append(package)
            logger.warning(f"✗ {package} 未安装")
    
    if missing:
        logger.warning(f"缺少依赖包: {', '.join(missing)}")
        logger.info("请运行: pip install " + " ".join(missing))
        return False
    return True

def main():
    """主函数"""
    logger.info("=" * 60)
    logger.info("密集匹配可视化程序启动")
    logger.info("=" * 60)
    
    # 检查依赖
    if not check_dependencies():
        logger.error("依赖检查失败，程序将退出")
        return
    
    try:
        from ui.main_window import MainWindow
        from PySide6.QtWidgets import QApplication
        
        app = QApplication(sys.argv)
        app.setApplicationName("密集匹配可视化工具")
        app.setOrganizationName("卫星摄影测量课程设计")
        
        window = MainWindow()
        window.show()
        
        logger.info("程序启动成功")
        sys.exit(app.exec())
        
    except Exception as e:
        logger.exception(f"程序启动失败: {e}")
        raise

if __name__ == "__main__":
    main()
