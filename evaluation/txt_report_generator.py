"""
TXT报告生成模块
生成详细的实验报告文本文件
"""

from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional
import numpy as np
import logging

logger = logging.getLogger(__name__)


def generate_txt_report(
    output_path: str,
    title: str = "密集匹配实验报告",
    subtitle: str = "卫星摄影测量课程设计",
    author: str = "",
    left_image_path: str = "",
    right_image_path: str = "",
    gt_image_path: str = "",
    results: Dict = None,
    comparison_results: Dict = None,
    conclusions: List[str] = None,
    log_content: str = "",
    algorithm_params: Dict = None
) -> str:
    """
    生成详细的TXT实验报告
    
    参数：
        output_path: 输出TXT文件路径
        title: 报告标题
        subtitle: 副标题
        author: 作者
        left_image_path: 左影像路径
        right_image_path: 右影像路径
        gt_image_path: 真值视差图路径
        results: 单个算法结果
        comparison_results: 多算法对比结果
        conclusions: 结论列表
        log_content: 运行日志
        algorithm_params: 算法参数
        
    返回：
        str: 生成的TXT文件路径
    """
    lines = []
    
    # 分隔线
    separator = "=" * 80
    sub_separator = "-" * 80
    
    # 标题
    lines.append(separator)
    lines.append(f"  {title}")
    lines.append(f"  {subtitle}")
    lines.append(separator)
    lines.append("")
    
    # 基本信息
    lines.append("【基本信息】")
    lines.append(sub_separator)
    lines.append(f"  生成时间: {datetime.now().strftime('%Y年%m月%d日 %H:%M:%S')}")
    if author:
        lines.append(f"  作者: {author}")
    lines.append("")
    
    # 实验数据
    lines.append("【实验数据】")
    lines.append(sub_separator)
    lines.append(f"  左影像: {left_image_path or '未指定'}")
    lines.append(f"  右影像: {right_image_path or '未指定'}")
    lines.append(f"  真值视差: {gt_image_path or '未指定'}")
    lines.append("")
    
    # 算法参数
    if algorithm_params:
        lines.append("【算法参数】")
        lines.append(sub_separator)
        for param_name, param_value in algorithm_params.items():
            lines.append(f"  {param_name}: {param_value}")
        lines.append("")
    
    # 算法说明
    lines.append("【算法说明】")
    lines.append(sub_separator)
    lines.append("  传统算法:")
    lines.append("    - Census变换: 基于窗口内像素比较的二进制描述子匹配，对光照变化鲁棒")
    lines.append("    - NCC(归一化互相关): 基于灰度相似性的区域匹配，值范围[-1,1]")
    lines.append("    - SSD(平方差和): 计算匹配窗口的灰度差异平方和")
    lines.append("    - SAD(绝对差值和): 计算灰度差异的绝对值之和，速度快")
    lines.append("  OpenCV算法:")
    lines.append("    - StereoBM: 基于SAD的块匹配算法，速度最快")
    lines.append("    - StereoSGBM: 半全局块匹配，结合局部和全局优化，精度高")
    lines.append("  深度学习算法:")
    lines.append("    - IGEV-Stereo: 迭代几何编码体积网络 (CVPR 2023)")
    lines.append("    - PSMNet: 金字塔立体匹配网络 (CVPR 2018)")
    lines.append("")
    
    # 实验结果
    if comparison_results:
        lines.append("【实验结果 - 多算法对比】")
        lines.append(sub_separator)
        
        # 表头
        headers = ["算法", "RMSE", "MAE", "Bad-1%", "Bad-2%", "Bad-3%", "覆盖率%", "时间(s)"]
        header_line = "  " + " | ".join([f"{h:<12}" for h in headers])
        lines.append(header_line)
        lines.append("  " + "-" * (len(header_line) - 2))
        
        # 数据行
        for method_name, res in comparison_results.items():
            row = [
                method_name[:12],
                f"{res.get('RMSE', 'N/A'):.4f}" if isinstance(res.get('RMSE'), (int, float)) else str(res.get('RMSE', 'N/A')),
                f"{res.get('MAE', 'N/A'):.4f}" if isinstance(res.get('MAE'), (int, float)) else str(res.get('MAE', 'N/A')),
                f"{res.get('Bad-1', 'N/A'):.2f}" if isinstance(res.get('Bad-1'), (int, float)) else str(res.get('Bad-1', 'N/A')),
                f"{res.get('Bad-2', 'N/A'):.2f}" if isinstance(res.get('Bad-2'), (int, float)) else str(res.get('Bad-2', 'N/A')),
                f"{res.get('Bad-3', 'N/A'):.2f}" if isinstance(res.get('Bad-3'), (int, float)) else str(res.get('Bad-3', 'N/A')),
                f"{res.get('Coverage', 'N/A'):.2f}" if isinstance(res.get('Coverage'), (int, float)) else str(res.get('Coverage', 'N/A')),
                f"{res.get('Time', 'N/A'):.2f}" if isinstance(res.get('Time'), (int, float)) else str(res.get('Time', 'N/A')),
            ]
            lines.append("  " + " | ".join([f"{v:<12}" for v in row]))
        
        lines.append("")
        
        # 找出最佳算法
        if comparison_results:
            rmse_values = {name: res.get('RMSE', float('inf')) 
                          for name, res in comparison_results.items() 
                          if isinstance(res.get('RMSE'), (int, float))}
            if rmse_values:
                best_method = min(rmse_values, key=rmse_values.get)
                lines.append(f"  ★ RMSE最优算法: {best_method} (RMSE={rmse_values[best_method]:.4f})")
            
            mae_values = {name: res.get('MAE', float('inf')) 
                         for name, res in comparison_results.items() 
                         if isinstance(res.get('MAE'), (int, float))}
            if mae_values:
                best_method = min(mae_values, key=mae_values.get)
                lines.append(f"  ★ MAE最优算法: {best_method} (MAE={mae_values[best_method]:.4f})")
            
            time_values = {name: res.get('Time', float('inf')) 
                          for name, res in comparison_results.items() 
                          if isinstance(res.get('Time'), (int, float))}
            if time_values:
                fastest = min(time_values, key=time_values.get)
                lines.append(f"  ★ 最快算法: {fastest} (耗时={time_values[fastest]:.2f}s)")
        
        lines.append("")
    
    elif results:
        lines.append("【实验结果 - 单算法】")
        lines.append(sub_separator)
        for key, value in results.items():
            if isinstance(value, float):
                lines.append(f"  {key}: {value:.4f}")
            else:
                lines.append(f"  {key}: {value}")
        lines.append("")
    
    # 评价指标说明
    lines.append("【评价指标说明】")
    lines.append(sub_separator)
    lines.append("  RMSE (均方根误差): sqrt(mean((pred - gt)^2))")
    lines.append("    - 单位: 像素")
    lines.append("    - 越小越好，对大误差敏感")
    lines.append("")
    lines.append("  MAE (平均绝对误差): mean(|pred - gt|)")
    lines.append("    - 单位: 像素")
    lines.append("    - 越小越好，对异常值鲁棒")
    lines.append("")
    lines.append("  Bad-X% (误差大于X像素的比例):")
    lines.append("    - Bad-1%: 误差>1像素的比例")
    lines.append("    - Bad-2%: 误差>2像素的比例")
    lines.append("    - Bad-3%: 误差>3像素的比例")
    lines.append("    - 越小越好，反映匹配成功率")
    lines.append("")
    lines.append("  Coverage (覆盖率): 有效匹配像素/总像素")
    lines.append("    - 单位: %")
    lines.append("    - 越高越好，反映匹配完整性")
    lines.append("")
    
    # 结论
    if conclusions:
        lines.append("【实验结论】")
        lines.append(sub_separator)
        for i, conclusion in enumerate(conclusions, 1):
            lines.append(f"  {i}. {conclusion}")
        lines.append("")
    
    # 运行日志
    if log_content:
        lines.append("【运行日志】")
        lines.append(sub_separator)
        log_lines = log_content.split('\n')
        # 限制日志行数
        if len(log_lines) > 100:
            lines.append(f"  (显示最近100行，共{len(log_lines)}行)")
            log_lines = log_lines[-100:]
        for log_line in log_lines:
            lines.append(f"  {log_line}")
        lines.append("")
    
    # 结尾
    lines.append(separator)
    lines.append("  报告生成完成")
    lines.append(separator)
    
    # 写入文件
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    
    logger.info(f"TXT报告已生成: {output_path}")
    return str(output_path)


def generate_csv_report(
    output_path: str,
    comparison_results: Dict = None
) -> str:
    """
    生成CSV格式的结果报告
    
    参数：
        output_path: 输出CSV文件路径
        comparison_results: 多算法对比结果
        
    返回：
        str: 生成的CSV文件路径
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        # 表头
        f.write("算法,RMSE,MAE,Bad-1(%),Bad-2(%),Bad-3(%),覆盖率(%),时间(s)\n")
        
        # 数据
        if comparison_results:
            for method_name, res in comparison_results.items():
                rmse = f"{res.get('RMSE', 'N/A'):.4f}" if isinstance(res.get('RMSE'), (int, float)) else "N/A"
                mae = f"{res.get('MAE', 'N/A'):.4f}" if isinstance(res.get('MAE'), (int, float)) else "N/A"
                bad1 = f"{res.get('Bad-1', 'N/A'):.2f}" if isinstance(res.get('Bad-1'), (int, float)) else "N/A"
                bad2 = f"{res.get('Bad-2', 'N/A'):.2f}" if isinstance(res.get('Bad-2'), (int, float)) else "N/A"
                bad3 = f"{res.get('Bad-3', 'N/A'):.2f}" if isinstance(res.get('Bad-3'), (int, float)) else "N/A"
                coverage = f"{res.get('Coverage', 'N/A'):.2f}" if isinstance(res.get('Coverage'), (int, float)) else "N/A"
                time = f"{res.get('Time', 'N/A'):.2f}" if isinstance(res.get('Time'), (int, float)) else "N/A"
                
                f.write(f"{method_name},{rmse},{mae},{bad1},{bad2},{bad3},{coverage},{time}\n")
    
    logger.info(f"CSV报告已生成: {output_path}")
    return str(output_path)


# 兼容旧接口
class ReportGenerator:
    """兼容旧接口的包装类"""
    
    def __init__(self, output_path: str, title: str = "密集匹配实验报告"):
        self.output_path = output_path
        self.title = title
        self.results = {}
        self.comparison_results = {}
        self.log_content = ""
        self.conclusions = []
    
    def add_title_page(self, subtitle: str = "", author: str = ""):
        self.subtitle = subtitle
        self.author = author
    
    def add_section(self, title: str):
        pass
    
    def add_subsection(self, title: str):
        pass
    
    def add_text(self, text: str):
        pass
    
    def add_evaluation_results(self, results: Dict):
        self.results = results
    
    def add_comparison_table(self, method_results: Dict):
        self.comparison_results = method_results
    
    def add_conclusion(self, conclusions: List[str]):
        self.conclusions = conclusions
    
    def add_log_content(self, log_content: str):
        self.log_content = log_content
    
    def build(self):
        return generate_txt_report(
            output_path=self.output_path,
            title=self.title,
            comparison_results=self.comparison_results,
            conclusions=self.conclusions,
            log_content=self.log_content
        )
