"""
传统密集匹配算法模块
Traditional Stereo Matching Algorithms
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
    Census变换密集匹配算法
    
    算法原理：
    1. 对每个像素，以其灰度值为基准，比较窗口内其他像素与中心像素的灰度大小关系
    2. 将比较结果编码为二进制串（Census向量）
    3. 通过计算两个Census向量的汉明距离来衡量相似度
    4. 使用WTA（Winner Takes All）策略选择最佳视差
    """
    
    def __init__(self, 
                 window_size: int = 7,
                 max_disparity: int = 64,
                 aggregation_window: int = 11,
                 use_aggregation: bool = True):
        """
        参数：
            window_size: Census变换窗口大小（奇数）
            max_disparity: 最大视差值
            aggregation_window: 代价聚合窗口大小
            use_aggregation: 是否使用代价聚合
        """
        super().__init__()
        self.window_size = window_size
        self.max_disparity = max_disparity
        self.aggregation_window = aggregation_window
        self.use_aggregation = use_aggregation
        self.name = "Census"
    
    def _census_transform(self, img: np.ndarray) -> np.ndarray:
        """
        计算Census变换
        
        参数：
            img: 输入灰度图像
            
        返回：
            census: Census变换结果，三维数组 (H, W, window_size*window_size-1)
        """
        h, w = img.shape
        half = self.window_size // 2
        
        # 边界填充
        padded = cv2.copyMakeBorder(img, half, half, half, half, 
                                     cv2.BORDER_CONSTANT, value=0)
        
        # 创建Census数组
        census_bits = self.window_size * self.window_size - 1
        census = np.zeros((h, w, census_bits), dtype=np.uint8)
        
        # 逐像素计算Census变换
        center_val = img.copy()  # (H, W)
        
        idx = 0
        for u in range(self.window_size):
            for v in range(self.window_size):
                if u == half and v == half:
                    continue
                # 比较邻居与中心像素
                neighbor = padded[u:u+h, v:v+w]
                census[:, :, idx] = (neighbor >= center_val).astype(np.uint8)
                idx += 1
        
        return census
    
    def _hamming_distance(self, census1: np.ndarray, census2: np.ndarray) -> np.ndarray:
        """计算汉明距离"""
        diff = census1 != census2
        return np.sum(diff, axis=2).astype(np.float32)
    
    def _aggregate_cost(self, cost_volume: np.ndarray) -> np.ndarray:
        """代价聚合 - 使用盒式滤波"""
        aggregated = np.zeros_like(cost_volume)
        for d in range(cost_volume.shape[2]):
            aggregated[:, :, d] = cv2.blur(cost_volume[:, :, d], 
                                            (self.aggregation_window, self.aggregation_window))
        return aggregated
    
    def _wta(self, cost_volume: np.ndarray) -> np.ndarray:
        """Winner Takes All - 选择代价最小的视差"""
        return np.argmin(cost_volume, axis=2).astype(np.float32)
    
    def match(self, left_img: np.ndarray, right_img: np.ndarray) -> np.ndarray:
        """
        执行Census密集匹配
        
        参数：
            left_img: 左影像
            right_img: 右影像
            
        返回：
            disparity: 视差图
        """
        start_time = time.time()
        
        # 预处理
        left_gray = self.preprocess(left_img)
        right_gray = self.preprocess(right_img)
        
        h, w = left_gray.shape
        
        # Census变换
        left_census = self._census_transform(left_gray)
        right_census = self._census_transform(right_gray)
        
        # 代价计算
        cost_volume = np.full((h, w, self.max_disparity), 255, dtype=np.float32)
        
        for d in range(self.max_disparity):
            # 右移左影像（或左移右影像）
            if d < w:
                cost_volume[:, d:, d] = self._hamming_distance(
                    left_census[:, d:, :], 
                    right_census[:, :w-d, :]
                )
        
        self.cost_volume = cost_volume
        
        # 代价聚合（可选）
        if self.use_aggregation:
            cost_volume = self._aggregate_cost(cost_volume)
        
        # WTA获取视差
        disparity = self._wta(cost_volume)
        
        # 后处理 - 中值滤波
        disparity = cv2.medianBlur(disparity.astype(np.float32), 5)
        
        self.disparity_map = disparity
        self.execution_time = time.time() - start_time
        
        return disparity
    
    def get_info(self) -> dict:
        """获取算法信息"""
        return {
            "算法名称": self.name,
            "Census窗口": f"{self.window_size}x{self.window_size}",
            "最大视差": self.max_disparity,
            "聚合窗口": f"{self.aggregation_window}x{self.aggregation_window}",
            "执行时间": f"{self.execution_time:.2f}秒"
        }


class NCCMatcher(BaseMatcher):
    """
    归一化互相关（NCC）密集匹配算法 - 向量化优化版
    
    算法原理：
    1. 以左影像像素为中心提取匹配窗口
    2. 在右影像对应行搜索范围内滑动窗口
    3. 计算两窗口的NCC系数作为相似度度量
    4. 选择NCC最大的位置作为最佳匹配
    
    优化：使用积分图和NumPy向量化，消除Python三重循环
    """
    
    def __init__(self, 
                 window_size: int = 11,
                 max_disparity: int = 64,
                 subpixel: bool = True):
        super().__init__()
        self.window_size = window_size
        self.max_disparity = max_disparity
        self.subpixel = subpixel
        self.name = "NCC"
    
    def match(self, left_img: np.ndarray, right_img: np.ndarray) -> np.ndarray:
        """执行NCC密集匹配（向量化优化）"""
        start_time = time.time()
        
        left_gray = self.preprocess(left_img)
        right_gray = self.preprocess(right_img)
        
        h, w = left_gray.shape
        ws = self.window_size
        max_d = self.max_disparity
        
        left_f = left_gray.astype(np.float32)
        right_f = right_gray.astype(np.float32)
        
        # 构建代价立方体 (h, w, max_d)
        cost_volume = np.full((h, w, max_d), -np.inf, dtype=np.float32)
        
        area = ws * ws
        
        # 对每个视差d，计算整幅图像的NCC
        for d in range(max_d):
            if d >= w:
                break
            
            # 左右影像裁剪到相同宽度（右影像平移d像素）
            left_crop = left_f[:, :w-d]
            right_crop = right_f[:, d:w]
            
            # 计算平方和和乘积
            left_sq = left_crop * left_crop
            right_sq = right_crop * right_crop
            lr_prod = left_crop * right_crop
            
            # 使用盒式滤波计算局部均值和平方和
            sum_L = cv2.boxFilter(left_crop, -1, (ws, ws), normalize=False)
            sum_R = cv2.boxFilter(right_crop, -1, (ws, ws), normalize=False)
            sum_L2 = cv2.boxFilter(left_sq, -1, (ws, ws), normalize=False)
            sum_R2 = cv2.boxFilter(right_sq, -1, (ws, ws), normalize=False)
            sum_LR = cv2.boxFilter(lr_prod, -1, (ws, ws), normalize=False)
            
            # NCC公式
            mean_L = sum_L / area
            mean_R = sum_R / area
            var_L = sum_L2 - sum_L * mean_L
            var_R = sum_R2 - sum_R * mean_R
            
            denom = np.sqrt(np.maximum(var_L * var_R, 1e-10))
            ncc = (sum_LR - sum_L * mean_R) / denom
            ncc = np.clip(ncc, -1, 1)
            
            cost_volume[:, :w-d, d] = ncc
        
        # WTA: 选择NCC最大的视差
        disparity = np.argmax(cost_volume, axis=2).astype(np.float32)
        
        # 后处理 - 中值滤波
        disparity = cv2.medianBlur(disparity, 5)
        
        self.disparity_map = disparity
        self.execution_time = time.time() - start_time
        
        return disparity
    
    def get_info(self) -> dict:
        return {
            "算法名称": self.name,
            "匹配窗口": f"{self.window_size}x{self.window_size}",
            "最大视差": self.max_disparity,
            "亚像素精化": "是" if self.subpixel else "否",
            "执行时间": f"{self.execution_time:.2f}秒"
        }


class SSDMatcher(BaseMatcher):
    """
    平方差和（SSD）密集匹配算法 - 向量化优化版
    """
    
    def __init__(self, window_size: int = 11, max_disparity: int = 64):
        super().__init__()
        self.window_size = window_size
        self.max_disparity = max_disparity
        self.name = "SSD"
    
    def match(self, left_img: np.ndarray, right_img: np.ndarray) -> np.ndarray:
        """执行SSD密集匹配（向量化优化）"""
        start_time = time.time()
        
        left_gray = self.preprocess(left_img)
        right_gray = self.preprocess(right_img)
        
        h, w = left_gray.shape
        ws = self.window_size
        max_d = self.max_disparity
        
        left_f = left_gray.astype(np.float32)
        right_f = right_gray.astype(np.float32)
        
        # 构建代价立方体
        cost_volume = np.full((h, w, max_d), np.inf, dtype=np.float32)
        
        for d in range(max_d):
            if d >= w:
                break
            
            # 计算差值的平方
            diff_sq = (left_f[:, :w-d] - right_f[:, d:w]) ** 2
            
            # 盒式滤波（等价于窗口求和）
            cost = cv2.boxFilter(diff_sq, -1, (ws, ws), normalize=False)
            
            cost_volume[:, :w-d, d] = cost[:, :w-d]
        
        # WTA
        disparity = np.argmin(cost_volume, axis=2).astype(np.float32)
        
        # 后处理
        disparity = cv2.medianBlur(disparity, 5)
        
        self.disparity_map = disparity
        self.execution_time = time.time() - start_time
        
        return disparity
    
    def get_info(self) -> dict:
        return {
            "算法名称": self.name,
            "匹配窗口": f"{self.window_size}x{self.window_size}",
            "最大视差": self.max_disparity,
            "执行时间": f"{self.execution_time:.2f}秒"
        }


class SADMatcher(BaseMatcher):
    """
    绝对差值和（SAD）密集匹配算法 - 向量化优化版
    """
    
    def __init__(self, window_size: int = 11, max_disparity: int = 64):
        super().__init__()
        self.window_size = window_size
        self.max_disparity = max_disparity
        self.name = "SAD"
    
    def match(self, left_img: np.ndarray, right_img: np.ndarray) -> np.ndarray:
        """执行SAD密集匹配（向量化优化）"""
        start_time = time.time()
        
        left_gray = self.preprocess(left_img)
        right_gray = self.preprocess(right_img)
        
        h, w = left_gray.shape
        ws = self.window_size
        max_d = self.max_disparity
        
        left_f = left_gray.astype(np.float32)
        right_f = right_gray.astype(np.float32)
        
        # 构建代价立方体
        cost_volume = np.full((h, w, max_d), np.inf, dtype=np.float32)
        
        for d in range(max_d):
            if d >= w:
                break
            
            # 计算绝对差值
            diff_abs = np.abs(left_f[:, :w-d] - right_f[:, d:w])
            
            # 盒式滤波
            cost = cv2.boxFilter(diff_abs, -1, (ws, ws), normalize=False)
            
            cost_volume[:, :w-d, d] = cost[:, :w-d]
        
        # WTA
        disparity = np.argmin(cost_volume, axis=2).astype(np.float32)
        
        # 后处理
        disparity = cv2.medianBlur(disparity, 5)
        
        self.disparity_map = disparity
        self.execution_time = time.time() - start_time
        
        return disparity
    
    def get_info(self) -> dict:
        return {
            "算法名称": self.name,
            "匹配窗口": f"{self.window_size}x{self.window_size}",
            "最大视差": self.max_disparity,
            "执行时间": f"{self.execution_time:.2f}秒"
        }


class OpenCVStereoMatcher(BaseMatcher):
    """
    OpenCV立体匹配算法封装
    支持StereoBM和StereoSGBM
    """
    
    def __init__(self, 
                 method: str = 'SGBM',
                 num_disparities: int = 64,
                 block_size: int = 11,
                 **kwargs):
        """
        参数：
            method: 'BM' 或 'SGBM'
            num_disparities: 视差范围（需为16的倍数）
            block_size: 匹配块大小（奇数）
            **kwargs: 其他参数
        """
        super().__init__()
        self.method = method.upper()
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
            # 设置额外参数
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
                minDisparity=0,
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
            raise ValueError(f"不支持的方法: {method}")
    
    def match(self, left_img: np.ndarray, right_img: np.ndarray) -> np.ndarray:
        """执行OpenCV立体匹配"""
        start_time = time.time()
        
        # 预处理
        if len(left_img.shape) == 3:
            left_gray = cv2.cvtColor(left_img, cv2.COLOR_BGR2GRAY)
            right_gray = cv2.cvtColor(right_img, cv2.COLOR_BGR2GRAY)
        else:
            left_gray = left_img
            right_gray = right_img
        
        # 计算视差
        disparity = self.matcher.compute(left_gray, right_gray)
        
        # 转换为浮点数并归一化（OpenCV返回16位定点数）
        if disparity is not None:
            disparity = disparity.astype(np.float32) / 16.0
            # 处理无效值
            disparity[disparity < 0] = 0
            disparity[disparity > self.num_disparities] = self.num_disparities
        else:
            disparity = np.zeros_like(left_gray, dtype=np.float32)
        
        # 中值滤波
        disparity = cv2.medianBlur(disparity, 5)
        
        self.disparity_map = disparity
        self.execution_time = time.time() - start_time
        
        return disparity
    
    def get_info(self) -> dict:
        info = {
            "算法名称": self.name,
            "方法": self.method,
            "视差范围": f"0-{self.num_disparities}",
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
            - 'census': Census变换
            - 'ncc': 归一化互相关
            - 'ssd': 平方差和
            - 'sad': 绝对差值和
            - 'bm': OpenCV StereoBM
            - 'sgbm': OpenCV StereoSGBM
        **kwargs: 算法参数
        
    返回：
        BaseMatcher: 匹配器实例
    """
    algorithm = algorithm.lower()
    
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
    'census_fast': {'algorithm': 'census', 'window_size': 5, 'max_disparity': 64, 'use_aggregation': False},
    'census_accurate': {'algorithm': 'census', 'window_size': 9, 'max_disparity': 128, 'use_aggregation': True},
    'ncc_balanced': {'algorithm': 'ncc', 'window_size': 11, 'max_disparity': 64, 'subpixel': True},
    'bm_fast': {'algorithm': 'bm', 'num_disparities': 64, 'block_size': 9},
    'sgbm_balanced': {'algorithm': 'sgbm', 'num_disparities': 64, 'block_size': 11},
}
