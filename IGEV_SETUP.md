# IGEV-Stereo 集成说明

## 概述

IGEV-Stereo (CVPR 2023) 已集成到本程序中。

- **论文**: Iterative Geometry Encoding Volume for Stereo Matching
- **GitHub**: https://github.com/gangweiX/IGEV
- **特点**: 高性能、预训练权重可用、支持CPU推理

## 预训练权重下载

### 下载地址
https://drive.google.com/drive/folders/1SsMHRyN7808jDViMN1sKz1Nx-71JxUuz

### 推荐下载

| 权重文件 | 适用场景 | 下载路径 |
|---------|---------|---------|
| `sceneflow.pth` | 通用场景（推荐） | `sceneflow/sceneflow.pth` |
| `kitti.pth` | KITTI数据集场景 | `kitti/kitti.pth` |
| `middlebury.pth` | Middlebury数据集场景 | `middlebury/middlebury.pth` |

### 安装步骤

1. **创建权重目录**
   ```
   stereo_matching_app/
   └── pretrained_models/
       └── sceneflow/
           └── sceneflow.pth
   ```

2. **将下载的权重文件放入对应目录**

3. **验证安装**
   - 运行程序
   - 选择算法 "IGEV-Stereo（深度学习 - 推荐）"
   - 如果权重未找到，程序会提示下载

## 性能对比

| 方法 | KITTI 2015 (D1-all) | 内存 | 运行时间 |
|------|-------------------|------|---------|
| RAFT-Stereo | 1.82% | 1.02G | 0.38s |
| **IGEV-Stereo** | **1.59%** | **0.66G** | **0.18s** |

## 使用说明

1. 在算法选择下拉框中选择 "IGEV-Stereo（深度学习 - 推荐）"
2. 设置合适的最大视差（默认192）
3. 点击 "开始匹配"
4. 等待推理完成（CPU上可能需要几分钟）

## 注意事项

- IGEV需要PyTorch支持，请确保已安装
- 首次运行时会自动加载预训练权重
- 如果没有预训练权重，程序会提示下载链接
- CPU推理较慢，建议用于小尺寸图像或测试

## 引用

```bibtex
@inproceedings{xu2023iterative,
  title={Iterative Geometry Encoding Volume for Stereo Matching},
  author={Xu, Gangwei and Wang, Xianqi and Ding, Xiaohuan and Yang, Xin},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={21919--21928},
  year={2023}
}
```
