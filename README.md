# 卫星摄影测量课程设计 - 密集匹配可视化程序

## 项目概述

本项目是《卫星摄影测量课程设计》任务4的实现，提供了一套完整的立体密集匹配算法可视化工具。

## 功能特性

### 支持的算法

#### 传统算法
- **Census变换** - 基于局部结构信息的鲁棒匹配
- **NCC（归一化互相关）** - 基于灰度相关性的匹配
- **SSD（平方差和）** - 基于灰度差异的匹配
- **SAD（绝对差值和）** - 快速灰度差异匹配
- **StereoBM** - OpenCV块匹配算法
- **StereoSGBM** - OpenCV半全局匹配算法

#### 深度学习算法
- **IGEV-Stereo** (CVPR 2023) ⭐ 推荐
  - 高性能迭代几何编码体积网络
  - 支持预训练权重
  - 论文: https://github.com/gangweiX/IGEV
- **PSMNet** - 金字塔立体匹配网络

### 主要功能
- 左右影像加载与显示
- 真值视差图加载与对比
- 多种匹配算法一键运行
- 评价指标计算（RMSE、MAE、Bad-X%）
- 视差图可视化与导出
- PDF报告生成
- 支持32bit TIFF、16bit PNG、8bit PNG输出格式

## 项目结构

```
stereo_matching_app/
├── main.py                      # 程序入口
├── requirements.txt             # 依赖列表
├── README.md                    # 本文件
├── IGEV_SETUP.md               # IGEV配置说明
├── 快速参考.md                  # 快速使用指南
│
├── algorithms/                  # 算法模块
│   ├── __init__.py
│   ├── traditional.py          # 传统匹配算法
│   ├── deep_learning.py        # 深度学习算法入口
│   └── igev_matcher.py         # IGEV封装类
│
├── evaluation/                  # 评估模块
│   ├── __init__.py
│   ├── evaluator.py            # 评价指标计算
│   └── report_generator.py     # PDF报告生成
│
├── ui/                         # 用户界面
│   ├── __init__.py
│   └── main_window.py          # 主窗口
│
├── IGEV/                       # IGEV仓库 (git submodule)
│   ├── IGEV-Stereo/           # 立体匹配代码
│   └── IGEV-MVS/              # 多视图立体代码
│
├── pretrained_models/          # 预训练权重目录 (需手动创建)
│   └── sceneflow/
│       └── sceneflow.pth      # IGEV预训练权重
│
└── logs/                       # 日志目录
```

## 安装与配置

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 安装PyTorch (用于深度学习)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### 3. 下载IGEV预训练权重 (可选，用于深度学习)

1. 访问: https://drive.google.com/drive/folders/1SsMHRyN7808jDViMN1sKz1Nx-71JxUuz
2. 下载 `sceneflow/sceneflow.pth`
3. 放入 `pretrained_models/sceneflow/` 目录

详细说明见: [IGEV_SETUP.md](IGEV_SETUP.md)

## 使用方法

### 启动程序

```bash
python main.py
```

### 基本流程

1. **加载影像**
   - 选择左影像 (建议: JAX_Tile_163_RGB_001_EPI.tif)
   - 选择右影像 (建议: JAX_Tile_163_RGB_005_EPI.tif)
   - 选择真值视差图 (可选)

2. **设置参数**
   - 选择算法
   - 设置最大视差 (默认192)
   - 选择输出格式 (32bit TIFF / 16bit PNG / 8bit PNG)

3. **运行匹配**
   - 点击"开始匹配"
   - 查看结果和评价指标

4. **导出结果**
   - 视差图自动保存到输出目录
   - 可生成PDF报告

## 数据说明

### 核线影像
- 左影像: `JAX_Tile_163_RGB_001_EPI.tif`
- 右影像: `JAX_Tile_163_RGB_005_EPI.tif`

### 真值视差
- 文件: `JAX_Tile_163_RGB_005_vs_JAX_Tile_163_RGB_001_DSP.tif`
- 格式: 32位浮点TIFF
- 范围: [-87.47, 13.59]
- 包含负视差值

## 注意事项

1. **影像顺序**: 真值文件名 `005_vs_001` 表示005相对于001的视差
   - 建议使用 001 作为左影像，005 作为右影像

2. **视差范围**: 真值包含负视差，传统算法建议设置 min_disparity = -96

3. **输出格式**:
   - 32bit TIFF: 保留原始浮点精度
   - 16bit PNG: 乘以16存储
   - 8bit PNG: 归一化到0-255

## 算法性能对比

| 算法 | 运行时间 | RMSE | MAE | 特点 |
|------|---------|------|-----|------|
| StereoBM | ~0.2s | 中等 | 中等 | 快速 |
| StereoSGBM | ~0.6s | 较好 | 较好 | 平衡 |
| Census | ~80s | 中等 | 中等 | 鲁棒 |
| NCC | ~30s | 较好 | 较好 | 精度高 |
| IGEV-Stereo | ~30s | 最优 | 最优 | 深度学习方法 |

## 引用

### IGEV-Stereo
```bibtex
@inproceedings{xu2023iterative,
  title={Iterative Geometry Encoding Volume for Stereo Matching},
  author={Xu, Gangwei and Wang, Xianqi and Ding, Xiaohuan and Yang, Xin},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={21919--21928},
  year={2023}
}
```

## 许可证

本项目仅供学习和研究使用。

## 更新日志

- 2024-06-01: 初始版本，支持6种传统算法
- 2024-06-01: 添加IGEV-Stereo深度学习支持
- 2024-06-01: 添加32bit TIFF输出支持
