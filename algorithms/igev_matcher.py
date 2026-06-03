"""
IGEV-Stereo 深度学习匹配器封装
基于: https://github.com/gangweiX/IGEV (CVPR 2023)

需要下载预训练权重:
- Scene Flow: https://drive.google.com/drive/folders/1SsMHRyN7808jDViMN1sKz1Nx-71JxUuz
"""

import sys
import os
from pathlib import Path
import numpy as np
import torch
import cv2
import time
import logging

# 添加IGEV到路径
IGEV_PATH = Path(__file__).parent.parent / "IGEV" / "IGEV-Stereo"
if str(IGEV_PATH) not in sys.path:
    sys.path.insert(0, str(IGEV_PATH))
    sys.path.insert(0, str(IGEV_PATH / "core"))

from algorithms.traditional import BaseMatcher

logger = logging.getLogger(__name__)


class IGEVArgs:
    """IGEV模型参数配置"""
    def __init__(self):
        self.hidden_dims = [128] * 3
        self.corr_levels = 2
        self.corr_radius = 4
        self.n_downsample = 2
        self.n_gru_layers = 3
        self.max_disp = 192
        self.mixed_precision = False
        self.precision_dtype = 'float32'
        self.valid_iters = 32


class IGEVMatcher(BaseMatcher):
    """
    IGEV-Stereo 匹配器 (CVPR 2023)
    
    论文: Iterative Geometry Encoding Volume for Stereo Matching
    """
    
    def __init__(self, 
                 model_path: str = None,
                 valid_iters: int = 32,
                 max_disp: int = 192,
                 device: str = 'cpu'):
        """
        参数:
            model_path: 预训练权重路径 (.pth文件)
            valid_iters: 迭代次数 (默认32)
            max_disp: 最大视差 (默认192)
            device: 运行设备 ('cpu' 或 'cuda')
        """
        super().__init__()
        self.name = "IGEV-Stereo"
        self.valid_iters = valid_iters
        self.max_disp = max_disp
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # 默认权重路径
        if model_path is None:
            default_path = IGEV_PATH.parent.parent / "pretrained_models" / "sceneflow" / "sceneflow.pth"
            if default_path.exists():
                model_path = str(default_path)
        
        self.model_path = model_path
        self.model = None
        self.args = None
        
        self._build_model()
    
    def _build_model(self):
        """构建模型"""
        try:
            # 延迟导入，避免IGEV未安装时出错
            from igev_stereo import IGEVStereo
            from utils.utils import InputPadder
            
            self.args = IGEVArgs()
            self.args.valid_iters = self.valid_iters
            self.args.max_disp = self.max_disp
            
            # 创建模型
            self.model = IGEVStereo(self.args)
            
            # 加载预训练权重
            if self.model_path and os.path.exists(self.model_path):
                logger.info(f"加载IGEV预训练权重: {self.model_path}")
                state_dict = torch.load(self.model_path, map_location=self.device)
                
                # 处理DataParallel的权重
                if 'module.' in list(state_dict.keys())[0]:
                    state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
                
                self.model.load_state_dict(state_dict, strict=False)
                logger.info("权重加载成功 (strict=False，允许部分键不匹配)")
            else:
                logger.warning(f"未找到预训练权重: {self.model_path}")
                logger.warning("模型将以随机权重运行")
            
            self.model.to(self.device)
            self.model.eval()
            
            self.InputPadder = InputPadder
            logger.info(f"IGEV模型已创建，设备: {self.device}")
            
        except Exception as e:
            logger.error(f"IGEV模型创建失败: {e}")
            raise ImportError(f"IGEV模型创建失败: {e}. 请确保已克隆IGEV仓库并安装依赖")
    
    def preprocess(self, img: np.ndarray) -> torch.Tensor:
        """
        预处理影像
        
        参数:
            img: 输入影像 (H, W, 3) uint8
            
        返回:
            tensor: [1, 3, H, W] float32 tensor
        """
        # 确保是RGB格式
        if len(img.shape) == 2:
            img = np.stack([img] * 3, axis=-1)
        
        # 转换为tensor [1, 3, H, W]
        img_tensor = torch.from_numpy(img).permute(2, 0, 1).float()
        return img_tensor[None].to(self.device)
    
    def match(self, left_img: np.ndarray, right_img: np.ndarray) -> np.ndarray:
        """
        执行IGEV匹配
        
        参数:
            left_img: 左影像 (H, W, 3) uint8
            right_img: 右影像 (H, W, 3) uint8
            
        返回:
            disparity: 视差图 (H, W) float32
        """
        start_time = time.time()
        
        try:
            # 预处理
            left_tensor = self.preprocess(left_img)
            right_tensor = self.preprocess(right_img)
            
            # Padding (确保尺寸能被32整除)
            padder = self.InputPadder(left_tensor.shape, divis_by=32)
            left_padded, right_padded = padder.pad(left_tensor, right_tensor)
            
            # 推理
            with torch.no_grad():
                if self.args.mixed_precision and self.device.type == 'cuda':
                    with torch.cuda.amp.autocast():
                        disp = self.model(left_padded, right_padded, 
                                         iters=self.valid_iters, test_mode=True)
                else:
                    disp = self.model(left_padded, right_padded, 
                                     iters=self.valid_iters, test_mode=True)
            
            # 去除padding
            disp = disp.cpu().numpy()
            disp = padder.unpad(disp)
            
            disparity = disp.squeeze()
            
            self.disparity_map = disparity
            self.execution_time = time.time() - start_time
            
            logger.info(f"IGEV推理完成，耗时: {self.execution_time:.2f}s")
            return disparity
            
        except Exception as e:
            logger.error(f"IGEV推理失败: {e}")
            raise
    
    def get_info(self) -> dict:
        """获取算法信息"""
        return {
            "算法名称": self.name,
            "论文": "CVPR 2023",
            "迭代次数": self.valid_iters,
            "最大视差": self.max_disp,
            "设备": str(self.device),
            "权重路径": self.model_path if self.model_path else "未加载",
            "执行时间": f"{self.execution_time:.2f}秒"
        }


def check_igev_available() -> bool:
    """检查IGEV是否可用"""
    try:
        sys.path.insert(0, str(IGEV_PATH))
        sys.path.insert(0, str(IGEV_PATH / "core"))
        from igev_stereo import IGEVStereo
        return True
    except Exception as e:
        logger.warning(f"IGEV不可用: {e}")
        return False


def download_pretrained_weights():
    """
    提示用户下载预训练权重
    """
    print("""
    ================================================
    IGEV-Stereo 预训练权重下载
    ================================================
    
    请从以下链接下载预训练权重:
    https://drive.google.com/drive/folders/1SsMHRyN7808jDViMN1sKz1Nx-71JxUuz
    
    建议下载:
    - sceneflow/sceneflow.pth (通用场景)
    - kitti/kitti.pth (KITTI数据集)
    - middlebury/middlebury.pth (Middlebury数据集)
    
    下载后放置到:
    stereo_matching_app/pretrained_models/sceneflow/sceneflow.pth
    
    ================================================
    """)


if __name__ == "__main__":
    # 测试
    print("=" * 60)
    print("IGEV匹配器测试")
    print("=" * 60)
    
    if check_igev_available():
        print("✓ IGEV模块可用")
        
        # 检查权重文件
        weight_path = IGEV_PATH.parent.parent / "pretrained_models" / "sceneflow" / "sceneflow.pth"
        if weight_path.exists():
            print(f"✓ 找到预训练权重: {weight_path}")
            
            # 创建匹配器
            try:
                matcher = IGEVMatcher(str(weight_path), device='cpu')
                print(f"✓ 匹配器创建成功")
                print(f"  信息: {matcher.get_info()}")
            except Exception as e:
                print(f"✗ 匹配器创建失败: {e}")
        else:
            print(f"✗ 未找到预训练权重: {weight_path}")
            download_pretrained_weights()
    else:
        print("✗ IGEV模块不可用")
        print("  请确保已克隆IGEV仓库:")
        print("  git clone https://github.com/gangweiX/IGEV.git")
