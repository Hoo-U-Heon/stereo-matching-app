"""
精度评价模块
Stereo Matching Evaluation Metrics
"""

import numpy as np
import cv2
from typing import Dict, Optional, Tuple
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """评价结果数据类"""
    rmse: float = 0.0          # 均方根误差
    mae: float = 0.0           # 平均绝对误差
    bad_1: float = 0.0         # 误差大于1像素的比例(%)
    bad_2: float = 0.0         # 误差大于2像素的比例(%)
    bad_3: float = 0.0         # 误差大于3像素的比例(%)
    valid_pixels: int = 0      # 有效像素数
    total_pixels: int = 0      # 总像素数
    coverage: float = 0.0      # 覆盖率
    mean_error: float = 0.0    # 平均误差
    std_error: float = 0.0     # 误差标准差
    execution_time: float = 0.0  # 执行时间
    
    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            "RMSE": f"{self.rmse:.4f}",
            "MAE": f"{self.mae:.4f}",
            "Bad-1": f"{self.bad_1:.2f}%",
            "Bad-2": f"{self.bad_2:.2f}%",
            "Bad-3": f"{self.bad_3:.2f}%",
            "Valid": self.valid_pixels,
            "Total": self.total_pixels,
            "Coverage": f"{self.coverage:.2f}%",
            "Mean": f"{self.mean_error:.4f}",
            "Std": f"{self.std_error:.4f}",
            "Time": f"{self.execution_time:.2f}s"
        }
    
    def to_csv_row(self) -> list:
        """转换为CSV行"""
        return [
            f"{self.rmse:.4f}",
            f"{self.mae:.4f}",
            f"{self.bad_1:.2f}",
            f"{self.bad_2:.2f}",
            f"{self.bad_3:.2f}",
            str(self.valid_pixels),
            f"{self.coverage:.2f}",
            f"{self.execution_time:.2f}"
        ]
    
    @staticmethod
    def csv_header() -> list:
        """CSV表头"""
        return ["RMSE", "MAE", "Bad-1(%)", "Bad-2(%)", "Bad-3(%)", 
                "Valid_Pixels", "Coverage(%)", "Time(s)"]


class DisparityEvaluator:
    """
    视差图评价器
    
    功能：
    - 计算多种精度指标
    - 生成误差分布统计
    - 可视化误差热力图
    """
    
    def __init__(self, 
                 nodata_value: Optional[float] = None,
                 epsilon: float = 1e-6):
        """
        参数：
            nodata_value: 无效值标记
            epsilon: 防止除零的小常数
        """
        self.nodata_value = nodata_value
        self.epsilon = epsilon
        self.last_error_map = None
        self.last_valid_mask = None
    
    def evaluate(self, 
                 pred_disp: np.ndarray, 
                 gt_disp: np.ndarray,
                 execution_time: float = 0.0) -> EvaluationResult:
        """
        评价视差图
        
        参数：
            pred_disp: 预测视差图
            gt_disp: 真值视差图
            execution_time: 执行时间
            
        返回：
            EvaluationResult: 评价结果
        """
        # 创建有效掩膜
        valid_mask = self._create_valid_mask(pred_disp, gt_disp)
        self.last_valid_mask = valid_mask
        
        # 提取有效像素
        pred_valid = pred_disp[valid_mask]
        gt_valid = gt_disp[valid_mask]
        
        # 计算误差
        error = pred_valid - gt_valid
        abs_error = np.abs(error)
        self.last_error_map = error
        
        # 计算各项指标
        result = EvaluationResult()
        
        # 基本统计
        result.total_pixels = pred_disp.size
        result.valid_pixels = np.sum(valid_mask)
        result.coverage = result.valid_pixels / result.total_pixels * 100
        result.execution_time = execution_time
        
        if result.valid_pixels == 0:
            logger.warning("没有有效像素进行评价")
            return result
        
        # 均方根误差 (RMSE)
        result.rmse = np.sqrt(np.mean(error ** 2))
        
        # 平均绝对误差 (MAE)
        result.mae = np.mean(abs_error)
        
        # 平均误差 (可能有系统性偏差)
        result.mean_error = np.mean(error)
        
        # 误差标准差
        result.std_error = np.std(error)
        
        # Bad像素比例
        result.bad_1 = np.sum(abs_error > 1) / result.valid_pixels * 100
        result.bad_2 = np.sum(abs_error > 2) / result.valid_pixels * 100
        result.bad_3 = np.sum(abs_error > 3) / result.valid_pixels * 100
        
        logger.info(f"评价完成: RMSE={result.rmse:.4f}, MAE={result.mae:.4f}, "
                   f"Bad-3={result.bad_3:.2f}%")
        
        return result
    
    def _create_valid_mask(self, pred_disp: np.ndarray, gt_disp: np.ndarray) -> np.ndarray:
        """
        创建有效像素掩膜 - 支持负视差
        
        有效像素条件：
        1. 预测视差和真值视差都不是NaN
        2. 预测视差和真值视差都不等于nodata_value
        3. 预测视差在合理范围内（支持负视差）
        4. 真值视差在合理范围内
        """
        # 初始掩膜
        mask = np.ones_like(pred_disp, dtype=bool)
        
        # 排除NaN
        if np.any(np.isnan(pred_disp)):
            mask &= ~np.isnan(pred_disp)
        if np.any(np.isnan(gt_disp)):
            mask &= ~np.isnan(gt_disp)
        
        # 排除nodata
        if self.nodata_value is not None:
            mask &= (pred_disp != self.nodata_value)
            mask &= (gt_disp != self.nodata_value)
        
        # 排除过大值（nodata标记如-99999）
        # 支持负视差，所以只排除极端值
        mask &= (gt_disp > -1000)  # 排除nodata值
        mask &= (pred_disp > -1000)
        
        return mask
    
    def get_error_statistics(self) -> Dict:
        """
        获取误差统计信息
        
        返回：
            Dict: 误差统计信息
        """
        if self.last_error_map is None:
            return {}
        
        error = self.last_error_map.flatten()
        
        return {
            "Min Error": np.min(error),
            "Max Error": np.max(error),
            "Mean Error": np.mean(error),
            "Median Error": np.median(error),
            "Std Error": np.std(error),
            "Percentile-25": np.percentile(error, 25),
            "Percentile-75": np.percentile(error, 75),
            "Percentile-95": np.percentile(error, 95),
            "Percentile-99": np.percentile(error, 99),
        }
    
    def generate_error_map(self, 
                          pred_disp: np.ndarray, 
                          gt_disp: np.ndarray,
                          normalize: bool = True,
                          colormap: int = cv2.COLORMAP_JET) -> np.ndarray:
        """
        生成误差热力图
        
        参数：
            pred_disp: 预测视差图
            gt_disp: 真值视差图
            normalize: 是否归一化
            colormap: OpenCV colormap
            
        返回：
            np.ndarray: 误差热力图 (BGR格式)
        """
        # 计算绝对误差
        abs_error = np.abs(pred_disp - gt_disp)
        
        # 创建有效掩膜
        valid_mask = self._create_valid_mask(pred_disp, gt_disp)
        error_with_invalid = abs_error.copy().astype(np.float32)
        error_with_invalid[~valid_mask] = 0
        
        # 归一化
        if normalize:
            max_error = np.percentile(error_with_invalid[valid_mask], 95) if np.any(valid_mask) else 10
            error_normalized = np.clip(error_with_invalid / max_error, 0, 1)
        else:
            error_normalized = error_with_invalid / 255.0 if error_with_invalid.max() > 1 else error_with_invalid
        
        # 转换为0-255
        error_uint8 = (error_normalized * 255).astype(np.uint8)
        
        # 应用colormap
        error_color = cv2.applyColorMap(error_uint8, colormap)
        
        # 将无效区域设为黑色
        error_color[~valid_mask] = [0, 0, 0]
        
        return error_color
    
    def generate_disparity_diff(self, 
                               pred_disp: np.ndarray, 
                               gt_disp: np.ndarray,
                               scale: float = 1.0) -> np.ndarray:
        """
        生成视差差异图（有符号）
        
        返回：
            差异图，正值表示预测大于真值（过估），负值表示预测小于真值（欠估）
        """
        diff = pred_disp - gt_disp
        
        # 创建有效掩膜
        valid_mask = self._create_valid_mask(pred_disp, gt_disp)
        
        # 裁剪到合理范围
        max_diff = np.percentile(np.abs(diff[valid_mask]), 95) if np.any(valid_mask) else 10
        diff = np.clip(diff, -max_diff, max_diff)
        
        # 归一化到0-255
        diff_normalized = ((diff + max_diff) / (2 * max_diff) * 255).astype(np.uint8)
        
        return diff_normalized, valid_mask


def compare_multiple_methods(results: Dict[str, EvaluationResult]) -> np.ndarray:
    """
    比较多种方法的结果
    
    参数：
        results: 方法名到评价结果的字典
        
    返回：
        np.ndarray: 对比表格数据
    """
    headers = ["Method", "RMSE", "MAE", "Bad-1(%)", "Bad-3(%)", "Coverage(%)", "Time(s)"]
    
    rows = [headers]
    for name, result in results.items():
        row = [
            name,
            f"{result.rmse:.4f}",
            f"{result.mae:.4f}",
            f"{result.bad_1:.2f}",
            f"{result.bad_3:.2f}",
            f"{result.coverage:.2f}",
            f"{result.execution_time:.2f}"
        ]
        rows.append(row)
    
    return np.array(rows)


def load_ground_truth(path: str) -> Tuple[np.ndarray, Optional[float]]:
    """
    加载真值视差图
    
    参数：
        path: 真值文件路径
        
    返回：
        Tuple[视差图, nodata值或None]
    """
    from pathlib import Path
    
    path = Path(path)
    suffix = path.suffix.lower()
    
    if suffix == '.tif':
        # GeoTIFF格式
        import tifffile
        disp = tifffile.imread(path)
        
        # 尝试读取nodata值
        nodata = None
        try:
            with tifffile.TiffFile(path) as tif:
                geo = tif.geodata
                if geo and 'nodata' in geo:
                    nodata = geo['nodata']
        except:
            pass
        
        return disp, nodata
        
    elif suffix == '.npy':
        return np.load(path), None
    
    elif suffix == '.png':
        disp = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        return disp, None
    
    else:
        raise ValueError(f"不支持的文件格式: {suffix}")
