"""
传统密集匹配算法模块 - 修复版（支持负视差）
Traditional Stereo Matching Algorithms - Fixed (supports negative disparity)
"""

import cv2
import numpy as np
from typing import Tuple, Optional
from abc import ABC, abstractmethod
import time


class BaseMatcher(ABC):
    """匹配器基类"""
    
    def __init__(self):
        self.disparity_map = None
        self.execution_time = 0
        self.cost_volume = None
    
    @abstractmethod
    def match(self, left_img: np.ndarray, right_img: np.ndarray) -> np.ndarray:
        """执行匹配，返回视差图"""
        pass
    
    def preprocess(self, img: np.ndarray) -> np.ndarray:
        """图像预处理"""
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img.copy()
        return gray.astype(np.float32)


class CensusMatcher(BaseMatcher):
    """
    Census变换密集匹配算法 - 支持负视差
    """
    
    def __init__(self, 
                 window_size: int = 7,
                 min_disparity: int = -96,
                 max_disparity: int = 32,
                 aggregation_window: int = 11,
                 use_aggregation: bool = True):
        """
        参数：
            window_size: Census变换窗口大小（奇数）
            min_disparity: 最小视差值（支持负值）
            max_disparity: 最大视差值
            aggregation_window: 代价聚合窗口大小
            use_aggregation: 是否使用代价聚合
        """
        super().__init__()
        self.window_size = window_size
        self.min_disparity = min_disparity
        self.max_disparity = max_disparity
        self.aggregation_window = aggregation_window
        self.use_aggregation = use_aggregation
        self.name = "Census"
    
    def _census_transform(self, img: np.ndarray) -> np.ndarray:
        """计算Census变换"""
        h, w = img.shape
        half = self.window_size // 2
        
        padded = cv2.copyMakeBorder(img, half, half, half, half, 
                                     cv2.BORDER_CONSTANT, value=0)
        
        census_bits = self.window_size * self.window_size - 1
        census = np.zeros((h, w, census_bits), dtype=np.uint8)
        
        center_val = img.copy()
        
        idx = 0
        for u in range(self.window_size):
            for v in range(self.window_size):
                if u == half and v == half:
                    continue
                neighbor = padded[u:u+h, v:v+w]
                census[:, :, idx] = (neighbor >= center_val).astype(np.uint8)
                idx += 1
        
        return census
    
    def _hamming_distance(self, census1: np.ndarray, census2: np.ndarray) -> np.ndarray:
        """计算汉明距离"""
        diff = census1 != census2
        return np.sum(diff, axis=2).astype(np.float32)
    
    def _aggregate_cost(self, cost_volume: np.ndarray) -> np.ndarray:
        """代价聚合"""
        aggregated = np.zeros_like(cost_volume)
        for d in range(cost_volume.shape[2]):
            aggregated[:, :, d] = cv2.blur(cost_volume[:, :, d], 
                                            (self.aggregation_window, self.aggregation_window))
        return aggregated
    
    def _wta(self, cost_volume: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Winner Takes All - 返回视差值和对应的视差索引"""
        min_idx = np.argmin(cost_volume, axis=2)
        # 将索引转换为实际视差值
        disparity_range = np.arange(self.min_disparity, self.max_disparity)
        disparity = disparity_range[min_idx]
        return disparity.astype(np.float32), min_idx
    
    def match(self, left_img: np.ndarray, right_img: np.ndarray) -> np.ndarray:
        """执行Census密集匹配（支持负视差）"""
        start_time = time.time()
        
        left_gray = self.preprocess(left_img)
        right_gray = self.preprocess(right_img)
        
        h, w = left_gray.shape
        
        # Census变换
        left_census = self._census_transform(left_gray)
        right_census = self._census_transform(right_gray)
        
        # 视差范围
        disparity_range = list(range(self.min_disparity, self.max_disparity))
        num_disp = len(disparity_range)
        
        # 代价计算 - 支持正负视差
        cost_volume = np.full((h, w, num_disp), 255, dtype=np.float32)
        
        for i, d in enumerate(disparity_range):
            if d >= 0:
                # 正视差：右影像向左移动d像素
                if d < w:
                    cost_volume[:, d:, i] = self._hamming_distance(
                        left_census[:, d:, :], 
                        right_census[:, :w-d, :]
                    )
            else:
                # 负视差：左影像向左移动|d|像素（或右影像向右移动）
                abs_d = abs(d)
                if abs_d < w:
                    cost_volume[:, :w-abs_d, i] = self._hamming_distance(
                        left_census[:, :w-abs_d, :],
                        right_census[:, abs_d:, :]
                    )
        
        self.cost_volume = cost_volume
        
        # 代价聚合
        if self.use_aggregation:
            cost_volume = self._aggregate_cost(cost_volume)
        
        # WTA获取视差
        disparity, _ = self._wta(cost_volume)
        
        # 后处理
        disparity = cv2.medianBlur(disparity.astype(np.float32), 5)
        
        self.disparity_map = disparity
        self.execution_time = time.time() - start_time
        
        return disparity
    
    def get_info(self) -> dict:
        return {
            "算法名称": self.name,
            "Census窗口": f"{self.window_size}x{self.window_size}",
            "视差范围": f"{self.min_disparity} ~ {self.max_disparity}",
            "聚合窗口": f"{self.aggregation_window}x{self.aggregation_window}",
            "执行时间": f"{self.execution_time:.2f}秒"
        }


class NCCMatcher(BaseMatcher):
    """
    归一化互相关（NCC）密集匹配算法 - 支持负视差
    """
    
    def __init__(self, 
                 window_size: int = 11,
                 min_disparity: int = -96,
                 max_disparity: int = 32,
                 subpixel: bool = True):
        super().__init__()
        self.window_size = window_size
        self.min_disparity = min_disparity
        self.max_disparity = max_disparity
        self.subpixel = subpixel
        self.name = "NCC"
    
    def match(self, left_img: np.ndarray, right_img: np.ndarray) -> np.ndarray:
        """执行NCC密集匹配（支持负视差）"""
        start_time = time.time()
        
        left_gray = self.preprocess(left_img)
        right_gray = self.preprocess(right_img)
        
        h, w = left_gray.shape
        ws = self.window_size
        
        left_f = left_gray.astype(np.float32)
        right_f = right_gray.astype(np.float32)
        
        # 视差范围
        disparity_range = list(range(self.min_disparity, self.max_disparity))
        num_disp = len(disparity_range)
        
        # 构建代价立方体
        cost_volume = np.full((h, w, num_disp), -np.inf, dtype=np.float32)
        
        area = ws * ws
        
        for i, d in enumerate(disparity_range):
            if d >= 0:
                # 正视差
                if d < w:
                    left_crop = left_f[:, d:w]
                    right_crop = right_f[:, :w-d]
                    
                    left_sq = left_crop * left_crop
                    right_sq = right_crop * right_crop
                    lr_prod = left_crop * right_crop
                    
                    sum_L = cv2.boxFilter(left_crop, -1, (ws, ws), normalize=False)
                    sum_R = cv2.boxFilter(right_crop, -1, (ws, ws), normalize=False)
                    sum_L2 = cv2.boxFilter(left_sq, -1, (ws, ws), normalize=False)
                    sum_R2 = cv2.boxFilter(right_sq, -1, (ws, ws), normalize=False)
                    sum_LR = cv2.boxFilter(lr_prod, -1, (ws, ws), normalize=False)
                    
                    mean_L = sum_L / area
                    mean_R = sum_R / area
                    var_L = sum_L2 - sum_L * mean_L
                    var_R = sum_R2 - sum_R * mean_R
                    
                    denom = np.sqrt(np.maximum(var_L * var_R, 1e-10))
                    ncc = (sum_LR - sum_L * mean_R) / denom
                    ncc = np.clip(ncc, -1, 1)
                    
                    cost_volume[:, d:w, i] = ncc
            else:
                # 负视差
                abs_d = abs(d)
                if abs_d < w:
                    left_crop = left_f[:, :w-abs_d]
                    right_crop = right_f[:, abs_d:w]
                    
                    left_sq = left_crop * left_crop
                    right_sq = right_crop * right_crop
                    lr_prod = left_crop * right_crop
                    
                    sum_L = cv2.boxFilter(left_crop, -1, (ws, ws), normalize=False)
                    sum_R = cv2.boxFilter(right_crop, -1, (ws, ws), normalize=False)
                    sum_L2 = cv2.boxFilter(left_sq, -1, (ws, ws), normalize=False)
                    sum_R2 = cv2.boxFilter(right_sq, -1, (ws, ws), normalize=False)
                    sum_LR = cv2.boxFilter(lr_prod, -1, (ws, ws), normalize=False)
                    
                    mean_L = sum_L / area
                    mean_R = sum_R / area
                    var_L = sum_L2 - sum_L * mean_L
                    var_R = sum_R2 - sum_R * mean_R
                    
                    denom = np.sqrt(np.maximum(var_L * var_R, 1e-10))
                    ncc = (sum_LR - sum_L * mean_R) / denom
                    ncc = np.clip(ncc, -1, 1)
                    
                    cost_volume[:, :w-abs_d, i] = ncc
        
        # WTA
        min_idx = np.argmax(cost_volume, axis=2)
        disparity_range_arr = np.arange(self.min_disparity, self.max_disparity)
        disparity = disparity_range_arr[min_idx].astype(np.float32)
        
        # 后处理
        disparity = cv2.medianBlur(disparity, 5)
        
        self.disparity_map = disparity
        self.execution_time = time.time() - start_time
        
        return disparity
    
    def get_info(self) -> dict:
        return {
            "算法名称": self.name,
            "匹配窗口": f"{self.window_size}x{self.window_size}",
            "视差范围": f"{self.min_disparity} ~ {self.max_disparity}",
            "亚像素精化": "是" if self.subpixel else "否",
            "执行时间": f"{self.execution_time:.2f}秒"
        }


class SSDMatcher(BaseMatcher):
    """
    平方差和（SSD）密集匹配算法 - 支持负视差
    """
    
    def __init__(self, 
                 window_size: int = 11, 
                 min_disparity: int = -96,
                 max_disparity: int = 32):
        super().__init__()
        self.window_size = window_size
        self.min_disparity = min_disparity
        self.max_disparity = max_disparity
        self.name = "SSD"
    
    def match(self, left_img: np.ndarray, right_img: np.ndarray) -> np.ndarray:
        """执行SSD密集匹配（支持负视差）"""
        start_time = time.time()
        
        left_gray = self.preprocess(left_img)
        right_gray = self.preprocess(right_img)
        
        h, w = left_gray.shape
        ws = self.window_size
        
        left_f = left_gray.astype(np.float32)
        right_f = right_gray.astype(np.float32)
        
        disparity_range = list(range(self.min_disparity, self.max_disparity))
        num_disp = len(disparity_range)
        
        cost_volume = np.full((h, w, num_disp), np.inf, dtype=np.float32)
        
        for i, d in enumerate(disparity_range):
            if d >= 0:
                if d < w:
                    diff_sq = (left_f[:, d:w] - right_f[:, :w-d]) ** 2
                    cost = cv2.boxFilter(diff_sq, -1, (ws, ws), normalize=False)
                    cost_volume[:, d:w, i] = cost
            else:
                abs_d = abs(d)
                if abs_d < w:
                    diff_sq = (left_f[:, :w-abs_d] - right_f[:, abs_d:w]) ** 2
                    cost = cv2.boxFilter(diff_sq, -1, (ws, ws), normalize=False)
                    cost_volume[:, :w-abs_d, i] = cost
        
        # WTA
        min_idx = np.argmin(cost_volume, axis=2)
        disparity_range_arr = np.arange(self.min_disparity, self.max_disparity)
        disparity = disparity_range_arr[min_idx].astype(np.float32)
        
        disparity = cv2.medianBlur(disparity, 5)
        
        self.disparity_map = disparity
        self.execution_time = time.time() - start_time
        
        return disparity
    
    def get_info(self) -> dict:
        return {
            "算法名称": self.name,
            "匹配窗口": f"{self.window_size}x{self.window_size}",
            "视差范围": f"{self.min_disparity} ~ {self.max_disparity}",
            "执行时间": f"{self.execution_time:.2f}秒"
        }


class SADMatcher(BaseMatcher):
    """
    绝对差值和（SAD）密集匹配算法 - 支持负视差
    """
    
    def __init__(self, 
                 window_size: int = 11, 
                 min_disparity: int = -96,
                 max_disparity: int = 32):
        super().__init__()
        self.window_size = window_size
        self.min_disparity = min_disparity
        self.max_disparity = max_disparity
        self.name = "SAD"
    
    def match(self, left_img: np.ndarray, right_img: np.ndarray) -> np.ndarray:
        """执行SAD密集匹配（支持负视差）"""
        start_time = time.time()
        
        left_gray = self.preprocess(left_img)
        right_gray = self.preprocess(right_img)
        
        h, w = left_gray.shape
        ws = self.window_size
        
        left_f = left_gray.astype(np.float32)
        right_f = right_gray.astype(np.float32)
        
        disparity_range = list(range(self.min_disparity, self.max_disparity))
        num_disp = len(disparity_range)
        
        cost_volume = np.full((h, w, num_disp), np.inf, dtype=np.float32)
        
        for i, d in enumerate(disparity_range):
            if d >= 0:
                if d < w:
                    diff_abs = np.abs(left_f[:, d:w] - right_f[:, :w-d])
                    cost = cv2.boxFilter(diff_abs, -1, (ws, ws), normalize=False)
                    cost_volume[:, d:w, i] = cost
            else:
                abs_d = abs(d)
                if abs_d < w:
                    diff_abs = np.abs(left_f[:, :w-abs_d] - right_f[:, abs_d:w])
                    cost = cv2.boxFilter(diff_abs, -1, (ws, ws), normalize=False)
                    cost_volume[:, :w-abs_d, i] = cost
        
        # WTA
        min_idx = np.argmin(cost_volume, axis=2)
        disparity_range_arr = np.arange(self.min_disparity, self.max_disparity)
        disparity = disparity_range_arr[min_idx].astype(np.float32)
        
        disparity = cv2.medianBlur(disparity, 5)
        
        self.disparity_map = disparity
        self.execution_time = time.time() - start_time
        
        return disparity
    
    def get_info(self) -> dict:
        return {
            "算法名称": self.name,
            "匹配窗口": f"{self.window_size}x{self.window_size}",
            "视差范围": f"{self.min_disparity} ~ {self.max_disparity}",
            "执行时间": f"{self.execution_time:.2f}秒"
        }


class OpenCVStereoMatcher(BaseMatcher):
    """
    OpenCV立体匹配算法封装 - 支持负视差
    """
    
    def __init__(self, 
                 method: str = 'SGBM',
                 min_disparity: int = -96,
                 num_disparities: int = 128,
                 block_size: int = 11,
                 **kwargs):
        """
        参数：
            method: 'BM' 或 'SGBM'
            min_disparity: 最小视差（支持负值）
            num_disparities: 视差范围（需为16的倍数）
            block_size: 匹配块大小（奇数）
        """
        super().__init__()
        self.method = method.upper()
        self.min_disparity = min_disparity
        self.num_disparities = num_disparities
        self.block_size = block_size
        self.extra_params = kwargs
        self.name = f"OpenCV_{method}"
        
        self._create_matcher()
    
    def _create_matcher(self):
        """创建OpenCV匹配器"""
        if self.method == 'BM':
            self.matcher = cv2.StereoBM_create(
                numDisparities=self.num_disparities,
                blockSize=self.block_size
            )
            self.matcher.setMinDisparity(self.min_disparity)
            
            if 'pre_filter_size' in self.extra_params:
                self.matcher.setPreFilterSize(self.extra_params['pre_filter_size'])
            if 'pre_filter_cap' in self.extra_params:
                self.matcher.setPreFilterCap(self.extra_params['pre_filter_cap'])
            if 'texture_threshold' in self.extra_params:
                self.matcher.setTextureThreshold(self.extra_params['texture_threshold'])
            if 'uniqueness_ratio' in self.extra_params:
                self.matcher.setUniquenessRatio(self.extra_params['uniqueness_ratio'])
            if 'speckle_window_size' in self.extra_params:
                self.matcher.setSpeckleWindowSize(self.extra_params['speckle_window_size'])
            if 'speckle_range' in self.extra_params:
                self.matcher.setSpeckleRange(self.extra_params['speckle_range'])
                
        elif self.method == 'SGBM':
            self.matcher = cv2.StereoSGBM_create(
                minDisparity=self.min_disparity,
                numDisparities=self.num_disparities,
                blockSize=self.block_size,
                P1=self.extra_params.get('P1', 8 * 3 * self.block_size ** 2),
                P2=self.extra_params.get('P2', 32 * 3 * self.block_size ** 2),
                disp12MaxDiff=self.extra_params.get('disp12MaxDiff', 1),
                uniquenessRatio=self.extra_params.get('uniquenessRatio', 10),
                speckleWindowSize=self.extra_params.get('speckleWindowSize', 100),
                speckleRange=self.extra_params.get('speckleRange', 32),
                mode=self.extra_params.get('mode', cv2.STEREO_SGBM_MODE_SGBM_3WAY)
            )
        else:
            raise ValueError(f"不支持的方法: {self.method}")
    
    def match(self, left_img: np.ndarray, right_img: np.ndarray) -> np.ndarray:
        """执行OpenCV立体匹配"""
        start_time = time.time()
        
        if len(left_img.shape) == 3:
            left_gray = cv2.cvtColor(left_img, cv2.COLOR_BGR2GRAY)
            right_gray = cv2.cvtColor(right_img, cv2.COLOR_BGR2GRAY)
        else:
            left_gray = left_img
            right_gray = right_img
        
        disparity = self.matcher.compute(left_gray, right_gray)
        
        if disparity is not None:
            disparity = disparity.astype(np.float32) / 16.0
        else:
            disparity = np.zeros_like(left_gray, dtype=np.float32)
        
        disparity = cv2.medianBlur(disparity, 5)
        
        self.disparity_map = disparity
        self.execution_time = time.time() - start_time
        
        return disparity
    
    def get_info(self) -> dict:
        info = {
            "算法名称": self.name,
            "方法": self.method,
            "视差范围": f"{self.min_disparity} ~ {self.min_disparity + self.num_disparities}",
            "块大小": self.block_size,
            "执行时间": f"{self.execution_time:.2f}秒"
        }
        info.update(self.extra_params)
        return info


def create_matcher(algorithm: str, **kwargs) -> BaseMatcher:
    """
    工厂函数：创建匹配器
    
    参数：
        algorithm: 算法名称
        **kwargs: 算法参数，可包含 min_disparity 和 max_disparity
    """
    algorithm = algorithm.lower()
    
    # 默认视差范围（基于真值分析：-87到13）
    if 'min_disparity' not in kwargs:
        kwargs['min_disparity'] = -96
    if 'max_disparity' not in kwargs and algorithm not in ['bm', 'sgbm']:
        kwargs['max_disparity'] = 32
    if algorithm in ['bm', 'sgbm'] and 'num_disparities' not in kwargs:
        # OpenCV需要num_disparities而不是max_disparity
        min_d = kwargs.pop('min_disparity', -96)
        max_d = kwargs.pop('max_disparity', 32)
        kwargs['min_disparity'] = min_d
        kwargs['num_disparities'] = ((max_d - min_d + 15) // 16) * 16  # 向上取整到16的倍数
    
    if algorithm == 'census':
        return CensusMatcher(**kwargs)
    elif algorithm == 'ncc':
        return NCCMatcher(**kwargs)
    elif algorithm == 'ssd':
        return SSDMatcher(**kwargs)
    elif algorithm == 'sad':
        return SADMatcher(**kwargs)
    elif algorithm == 'bm':
        return OpenCVStereoMatcher(method='BM', **kwargs)
    elif algorithm == 'sgbm':
        return OpenCVStereoMatcher(method='SGBM', **kwargs)
    else:
        raise ValueError(f"不支持的算法: {algorithm}")


# 预设配置
PRESETS = {
    'census_fast': {'algorithm': 'census', 'window_size': 5, 'min_disparity': -96, 'max_disparity': 32, 'use_aggregation': False},
    'census_accurate': {'algorithm': 'census', 'window_size': 9, 'min_disparity': -96, 'max_disparity': 32, 'use_aggregation': True},
    'ncc_balanced': {'algorithm': 'ncc', 'window_size': 11, 'min_disparity': -96, 'max_disparity': 32, 'subpixel': True},
    'bm_fast': {'algorithm': 'bm', 'min_disparity': -96, 'num_disparities': 128, 'block_size': 9},
    'sgbm_balanced': {'algorithm': 'sgbm', 'min_disparity': -96, 'num_disparities': 128, 'block_size': 11},
}
