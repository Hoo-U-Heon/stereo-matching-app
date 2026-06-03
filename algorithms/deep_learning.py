"""
深度学习密集匹配模块 - CPU优化版本
Deep Learning Stereo Matching Networks (CPU Optimized)

注意：此模块需要PyTorch支持。如果PyTorch未安装，将不可用。
"""

import numpy as np
import cv2
from pathlib import Path
import sys
import time
import logging

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from algorithms.traditional import BaseMatcher

# 尝试导入PyTorch
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None
    nn = None
    F = None


class SimplePSMNet(nn.Module):
    """
    简化的PSMNet实现 - 用于演示
    实际应用建议使用预训练模型
    """
    
    def __init__(self, max_disparity=128):
        super(SimplePSMNet, self).__init__()
        self.max_disparity = max_disparity
        
        # 特征提取网络
        self.feature_extraction = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        
        # 代价体积正则化
        self.cost_regularization = nn.Sequential(
            nn.Conv3d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 1, kernel_size=3, padding=1),
        )
        
    def forward(self, left, right):
        """
        前向传播（优化版）
        
        参数：
            left: 左影像 [B, 3, H, W]
            right: 右影像 [B, 3, H, W]
            
        返回：
            disparity: 视差图 [B, H, W]
        """
        import time
        t0 = time.time()
        
        # 特征提取
        left_feat = self.feature_extraction(left)
        right_feat = self.feature_extraction(right)
        
        B, C, H, W = left_feat.shape
        print(f"  特征提取完成: {time.time()-t0:.2f}s, 特征尺寸: {left_feat.shape}")
        
        # 构建代价体积（优化版 - 使用tensor操作替代循环）
        t1 = time.time()
        max_disp = min(self.max_disparity, W)
        
        # 方法：使用roll和stack构建代价体积（比循环快）
        cost_volume_list = []
        for d in range(max_disp):
            if d == 0:
                cost = left_feat * right_feat
            else:
                # 将right_feat向右移动d个像素
                right_shifted = torch.roll(right_feat, shifts=d, dims=3)
                # 左侧填充0（因为roll会循环）
                right_shifted[:, :, :, :d] = 0
                cost = left_feat * right_shifted
            cost_volume_list.append(cost)
        
        cost_volume = torch.stack(cost_volume_list, dim=2)  # [B, C, D, H, W]
        
        print(f"  代价体积构建完成: {time.time()-t1:.2f}s")
        
        # 代价聚合
        t2 = time.time()
        cost = self.cost_regularization(cost_volume)
        cost = cost.squeeze(1)  # [B, D, H, W]
        print(f"  代价聚合完成: {time.time()-t2:.2f}s")
        
        # Soft argmin
        t3 = time.time()
        prob = F.softmax(-cost, dim=1)
        disparity = torch.sum(prob * torch.arange(max_disp, device=left.device).view(1, -1, 1, 1), dim=1)
        print(f"  Soft argmin完成: {time.time()-t3:.2f}s")
        
        # 上采样到原始分辨率
        t4 = time.time()
        disparity = F.interpolate(disparity.unsqueeze(1), size=(left.size(2), left.size(3)), mode='bilinear', align_corners=False)
        disparity = disparity.squeeze(1) * (left.size(3) / W)
        print(f"  上采样完成: {time.time()-t4:.2f}s")
        print(f"  总时间: {time.time()-t0:.2f}s")
        
        return disparity


class PSMNetMatcher(BaseMatcher):
    """
    PSMNet (Pyramid Stereo Matching Network) 匹配器
    
    论文：Pyramid Stereo Matching Network, CVPR 2018
    """
    
    def __init__(self, max_disparity=128, use_pretrained=False):
        super().__init__()
        self.max_disparity = max_disparity
        self.use_pretrained = use_pretrained
        self.name = "PSMNet"
        self.model = None
        self.device = torch.device('cpu')
        
        self._build_model()
    
    def _build_model(self):
        """构建模型"""
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch未安装")
        
        self.model = SimplePSMNet(max_disparity=self.max_disparity)
        self.model.to(self.device)
        self.model.eval()
        
        logging.info(f"PSMNet模型已创建 (max_disparity={self.max_disparity})")
    
    def preprocess(self, img):
        """预处理影像"""
        # 归一化到[0, 1]
        if img.max() > 1.0:
            img = img.astype(np.float32) / 255.0
        
        # 转换为Tensor [C, H, W]
        if len(img.shape) == 3:
            img = torch.from_numpy(img).permute(2, 0, 1).float()
        else:
            img = torch.from_numpy(img).unsqueeze(0).float()
        
        return img.to(self.device)
    
    def match(self, left_img, right_img):
        """
        执行PSMNet匹配
        
        参数：
            left_img: 左影像 (H, W, 3) 或 (H, W)
            right_img: 右影像 (H, W, 3) 或 (H, W)
            
        返回：
            disparity: 视差图 (H, W)
        """
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch未安装，无法使用PSMNet")
        
        start_time = time.time()
        
        # 确保是彩色图像
        if len(left_img.shape) == 2:
            left_img = np.stack([left_img] * 3, axis=-1)
        if len(right_img.shape) == 2:
            right_img = np.stack([right_img] * 3, axis=-1)
        
        # 预处理
        left_tensor = self.preprocess(left_img).unsqueeze(0)  # [1, 3, H, W]
        right_tensor = self.preprocess(right_img).unsqueeze(0)
        
        # 推理
        with torch.no_grad():
            disparity = self.model(left_tensor, right_tensor)
        
        # 转换为numpy
        disparity = disparity.squeeze().cpu().numpy()
        
        self.disparity_map = disparity
        self.execution_time = time.time() - start_time
        
        return disparity
    
    def get_info(self):
        return {
            "算法名称": self.name,
            "最大视差": self.max_disparity,
            "使用预训练": self.use_pretrained,
            "设备": str(self.device),
            "执行时间": f"{self.execution_time:.2f}秒"
        }


class AANetMatcher(BaseMatcher):
    """
    AANet (Adaptive Aggregation Network) 匹配器
    
    论文：AANet: Adaptive Aggregation Network for Efficient Stereo Matching, CVPR 2020
    """
    
    def __init__(self, max_disparity=128):
        super().__init__()
        self.max_disparity = max_disparity
        self.name = "AANet"
        self.device = torch.device('cpu')
    
    def match(self, left_img, right_img):
        """执行AANet匹配（简化版）"""
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch未安装，无法使用AANet")
        
        start_time = time.time()
        
        # 这里使用简化的实现，实际应用需要完整模型
        # 暂时使用传统的SGBM作为占位
        left_gray = cv2.cvtColor(left_img, cv2.COLOR_BGR2GRAY) if len(left_img.shape) == 3 else left_img
        right_gray = cv2.cvtColor(right_img, cv2.COLOR_BGR2GRAY) if len(right_img.shape) == 3 else right_img
        
        sgbm = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=self.max_disparity,
            blockSize=11
        )
        disparity = sgbm.compute(left_gray, right_gray).astype(np.float32) / 16.0
        
        self.disparity_map = disparity
        self.execution_time = time.time() - start_time
        
        return disparity
    
    def get_info(self):
        return {
            "算法名称": self.name,
            "最大视差": self.max_disparity,
            "设备": str(self.device),
            "执行时间": f"{self.execution_time:.2f}秒"
        }


class StereoNetMatcher(BaseMatcher):
    """
    StereoNet 匹配器
    
    轻量级实时立体匹配网络
    """
    
    def __init__(self, max_disparity=128):
        super().__init__()
        self.max_disparity = max_disparity
        self.name = "StereoNet"
        self.device = torch.device('cpu')
    
    def match(self, left_img, right_img):
        """执行StereoNet匹配（简化版）"""
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch未安装，无法使用StereoNet")
        
        start_time = time.time()
        
        # 简化实现，使用传统方法
        left_gray = cv2.cvtColor(left_img, cv2.COLOR_BGR2GRAY) if len(left_img.shape) == 3 else left_img
        right_gray = cv2.cvtColor(right_img, cv2.COLOR_BGR2GRAY) if len(right_img.shape) == 3 else right_img
        
        sgbm = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=self.max_disparity,
            blockSize=11
        )
        disparity = sgbm.compute(left_gray, right_gray).astype(np.float32) / 16.0
        
        self.disparity_map = disparity
        self.execution_time = time.time() - start_time
        
        return disparity
    
    def get_info(self):
        return {
            "算法名称": self.name,
            "最大视差": self.max_disparity,
            "设备": str(self.device),
            "执行时间": f"{self.execution_time:.2f}秒"
        }


def create_dl_matcher(network: str, **kwargs):
    """
    工厂函数：创建深度学习匹配器
    
    参数：
        network: 网络名称
        **kwargs: 网络参数
        
    返回：
        匹配器实例
    """
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch未安装，无法使用深度学习方法。请运行: pip install torch torchvision")
    
    network = network.lower()
    
    if network == 'igev' or network == 'igev-stereo':
        # 导入IGEV匹配器
        try:
            from algorithms.igev_matcher import IGEVMatcher
            return IGEVMatcher(**kwargs)
        except ImportError as e:
            raise ImportError(f"IGEV匹配器导入失败: {e}. 请确保已克隆IGEV仓库")
    elif network == 'psmnet':
        return PSMNetMatcher(**kwargs)
    elif network == 'aanet':
        return AANetMatcher(**kwargs)
    elif network == 'stereonet':
        return StereoNetMatcher(**kwargs)
    else:
        raise ValueError(f"不支持的深度学习方法: {network}")


def check_pytorch_cpu():
    """检查PyTorch CPU是否可用"""
    if not TORCH_AVAILABLE:
        print("PyTorch未安装")
        return False
    
    try:
        print(f"PyTorch版本: {torch.__version__}")
        print(f"CUDA可用: {torch.cuda.is_available()}")
        print(f"当前设备: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
        
        # 测试CPU计算
        x = torch.randn(100, 100)
        y = torch.randn(100, 100)
        z = torch.mm(x, y)
        print("CPU计算测试: 通过")
        
        return True
    except Exception as e:
        print(f"PyTorch测试失败: {e}")
        return False


# 如果直接运行此文件，测试PyTorch
if __name__ == "__main__":
    print("=" * 60)
    print("深度学习模块测试")
    print("=" * 60)
    
    if check_pytorch_cpu():
        print("\n✓ PyTorch已安装，可以运行深度学习方法")
        
        # 测试PSMNet
        print("\n测试PSMNet...")
        try:
            matcher = create_dl_matcher('psmnet', max_disparity=128)
            print(f"✓ {matcher.name} 创建成功")
            print(f"  信息: {matcher.get_info()}")
        except Exception as e:
            print(f"✗ PSMNet创建失败: {e}")
    else:
        print("\n✗ PyTorch未安装，深度学习方法不可用")
