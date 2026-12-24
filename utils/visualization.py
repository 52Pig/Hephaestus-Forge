# coding=utf8
"""
可视化工具
"""

import matplotlib
# matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 或者 'Microsoft YaHei'
# matplotlib.rcParams['axes.unicode_minus'] = False

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from typing import Dict, List, Any
import pandas as pd
import torch


class Visualizer:
    """可视化工具类"""

    def __init__(self, output_dir: str = "./visualizations"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        # self._download_chinese_font()
        # # 更完整的中文字体设置
        # self._setup_fonts_simple()

        # # 设置中文字体和样式
        # try:
        #     plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        #     plt.rcParams['axes.unicode_minus'] = False
        # except:
        #     pass
        # 强制使用英文字体，避免中文乱码
        self._force_english_font()

        # 设置绘图样式
        self._setup_plot_style()


    def _force_english_font(self):
        """强制使用英文字体，避免乱码问题"""
        import matplotlib

        # 方法1：直接设置英文标签（推荐）
        # 我们将在绘图函数中使用英文标签

        # 方法2：强制使用支持ASCII的字体
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica', 'Times New Roman']
        plt.rcParams['axes.unicode_minus'] = False

        # 清除字体缓存
        matplotlib.font_manager._rebuild()

        print("已强制使用英文字体设置")

    def plot_loss_history(self, history: Dict[str, List], title: str = "Training History"):
        """绘制损失历史（使用英文标签）"""
        fig, axes = plt.subplots(2, 1, figsize=(12, 10))

        # 绘制总损失
        if 'train_total_loss' in history and 'val_total_loss' in history:
            train_loss = history['train_total_loss']
            val_loss = history['val_total_loss']

            epochs = range(1, len(train_loss) + 1)

            axes[0].plot(epochs, train_loss, 'b-', label='Training Loss', linewidth=2)
            axes[0].plot(epochs, val_loss, 'r-', label='Validation Loss', linewidth=2)
            axes[0].set_xlabel('Epoch', fontsize=12)
            axes[0].set_ylabel('Loss', fontsize=12)
            axes[0].set_title('Total Loss', fontsize=14, fontweight='bold')
            axes[0].legend(fontsize=11)
            axes[0].grid(True, alpha=0.3)

            if len(train_loss) > 0 and max(train_loss) / (min(train_loss) + 1e-8) > 100:
                axes[0].set_yscale('log')

        # 绘制学习率
        if 'learning_rate' in history:
            lr = history['learning_rate']
            epochs = range(1, len(lr) + 1)

            axes[1].plot(epochs, lr, 'g-', linewidth=2)
            axes[1].set_xlabel('Epoch', fontsize=12)
            axes[1].set_ylabel('Learning Rate', fontsize=12)
            axes[1].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
            axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'training_history.png'),
                    dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()

    def plot_target_loss(self, history: Dict[str, List], target_name: str):
        """绘制特定目标的损失（使用英文标签）"""
        fig, ax = plt.subplots(figsize=(10, 6))

        train_key = f'train_{target_name}_loss'
        val_key = f'val_{target_name}_loss'

        if train_key in history and val_key in history:
            train_loss = history[train_key]
            val_loss = history[val_key]

            epochs = range(1, len(train_loss) + 1)

            ax.plot(epochs, train_loss, 'b-', label='Training Loss', linewidth=2)
            ax.plot(epochs, val_loss, 'r-', label='Validation Loss', linewidth=2)

            # 将target_name中的下划线替换为空格，并首字母大写
            display_name = target_name.replace('_', ' ').title()
            ax.set_xlabel('Epoch', fontsize=12)
            ax.set_ylabel('Loss', fontsize=12)
            ax.set_title(f'{display_name} Loss', fontsize=14, fontweight='bold')
            ax.legend(fontsize=11)
            ax.grid(True, alpha=0.3)

            if len(train_loss) > 0 and max(train_loss) / (min(train_loss) + 1e-8) > 100:
                ax.set_yscale('log')

        # 确保文件名也是英文的
        safe_filename = target_name.replace('_', '_')  # 保持原名，但可以过滤特殊字符
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, f'{safe_filename}_loss.png'),
                    dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()

    def plot_predictions_vs_targets(self, predictions: Dict[str, np.ndarray],
                                    targets: Dict[str, np.ndarray]):
        """绘制预测值与真实值对比（使用英文标签）"""
        num_targets = len(predictions)
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()

        target_names = list(predictions.keys())

        for i, target_name in enumerate(target_names[:6]):
            if i < len(axes):
                pred = predictions[target_name].flatten()
                true = targets[target_name].flatten()

                max_points = min(1000, len(pred))
                indices = np.random.choice(len(pred), max_points, replace=False)
                pred_sample = pred[indices]
                true_sample = true[indices]

                axes[i].scatter(true_sample, pred_sample, alpha=0.5, s=10)

                min_val = min(true_sample.min(), pred_sample.min())
                max_val = max(true_sample.max(), pred_sample.max())
                axes[i].plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.7)

                # 使用英文标签
                axes[i].set_xlabel('True Value', fontsize=10)
                axes[i].set_ylabel('Predicted Value', fontsize=10)

                # 美化目标名称显示
                display_name = target_name.replace('_', ' ').title()
                axes[i].set_title(display_name, fontsize=12)

                from sklearn.metrics import r2_score
                if len(pred) > 0:
                    r2 = r2_score(true, pred)
                    axes[i].text(0.05, 0.95, f'R² = {r2:.3f}',
                                 transform=axes[i].transAxes,
                                 fontsize=10,
                                 verticalalignment='top',
                                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'predictions_vs_targets.png'),
                    dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()

    def _download_chinese_font(self):
        """下载中文字体（如果需要）"""
        try:
            import urllib.request
            import tempfile

            # SimHei字体下载URL（示例，需要替换为实际可用的URL）
            font_url = "https://github.com/Python3WebSpider/SimHei/raw/master/SimHei.ttf"

            # 创建临时文件
            temp_dir = tempfile.gettempdir()
            font_path = os.path.join(temp_dir, "SimHei.ttf")

            # 如果字体不存在则下载
            if not os.path.exists(font_path):
                print("正在下载中文字体...")
                urllib.request.urlretrieve(font_url, font_path)

            # 添加到matplotlib字体路径
            matplotlib.font_manager.fontManager.addfont(font_path)
            font_name = matplotlib.font_manager.FontProperties(fname=font_path).get_name()

            # 设置字体
            plt.rcParams['font.sans-serif'] = [font_name]
            plt.rcParams['axes.unicode_minus'] = False

            print(f"已使用下载的字体: {font_name}")

        except Exception as e:
            print(f"下载字体失败: {e}")
            # 回退到英文字体
            plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False

    def _setup_fonts(self):
        """设置中文字体，解决中文乱码问题"""
        try:
            # 方法1：使用系统字体路径
            font_dirs = [
                'C:/Windows/Fonts',  # Windows
                '/System/Library/Fonts',  # macOS
                '/usr/share/fonts',  # Linux
                '/usr/local/share/fonts',  # Linux
            ]

            # 中文字体文件名（按优先级排序）
            chinese_fonts = [
                'simhei.ttf',  # 黑体
                'SimHei.ttf',
                'msyh.ttc',  # 微软雅黑
                'Microsoft YaHei.ttf',
                'stsong.ttf',  # 宋体
                'SimSun.ttf',
                'arialuni.ttf',  # Arial Unicode MS
            ]

            # 查找可用的中文字体
            font_path = None
            for font_dir in font_dirs:
                if os.path.exists(font_dir):
                    for font_file in chinese_fonts:
                        font_full_path = os.path.join(font_dir, font_file)
                        if os.path.exists(font_full_path):
                            font_path = font_full_path
                            break
                    if font_path:
                        break

            if font_path:
                # 方法1：直接设置字体属性
                plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
                plt.rcParams['axes.unicode_minus'] = False

                # 方法2：使用matplotlib的字体管理器
                font_prop = matplotlib.font_manager.FontProperties(fname=font_path)
                font_name = font_prop.get_name()

                # 更新rcParams
                matplotlib.rcParams['font.sans-serif'] = [font_name, 'DejaVu Sans']
                matplotlib.rcParams['axes.unicode_minus'] = False

                print(f"已设置中文字体: {font_name}")
            else:
                # 如果找不到系统字体，尝试使用内置字体
                plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS']
                plt.rcParams['axes.unicode_minus'] = False
                print("使用默认英文字体，中文可能显示为方框")

        except Exception as e:
            print(f"设置字体失败: {e}")
            # 回退方案
            plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False

    def _setup_fonts_simple(self):
        """简化版中文字体设置"""
        # 清除之前的字体缓存
        matplotlib.font_manager._rebuild()

        # 尝试多种中文字体配置
        font_options = [
            # Windows
            ['SimHei', 'Microsoft YaHei', 'DejaVu Sans'],
            # macOS
            ['Arial Unicode MS', 'PingFang SC', 'Hiragino Sans GB', 'DejaVu Sans'],
            # Linux
            ['DejaVu Sans', 'WenQuanYi Zen Hei', 'Noto Sans CJK SC'],
            # 通用回退
            ['DejaVu Sans']
        ]

        for fonts in font_options:
            try:
                plt.rcParams['font.sans-serif'] = fonts
                plt.rcParams['axes.unicode_minus'] = False

                # 测试设置是否有效
                test_fig, test_ax = plt.subplots()
                test_ax.set_xlabel('测试中文')
                plt.close(test_fig)

                print(f"字体设置成功: {fonts}")
                return
            except:
                continue

        print("警告: 无法设置中文字体，将使用英文字体")

    def _setup_plot_style(self):
        """设置绘图样式"""
        try:
            # 尝试设置seaborn样式
            sns.set_style("darkgrid")
            print("使用seaborn darkgrid样式")
        except Exception as e:
            print(f"设置seaborn样式失败: {e}")
            try:
                # 使用matplotlib内置样式
                available_styles = plt.style.available
                if 'seaborn' in available_styles:
                    plt.style.use('seaborn')
                elif 'ggplot' in available_styles:
                    plt.style.use('ggplot')
                else:
                    # 使用matplotlib默认样式
                    print("使用默认matplotlib样式")
            except Exception as e2:
                print(f"设置matplotlib样式失败: {e2}")

    # def plot_loss_history(self, history: Dict[str, List], title: str = "训练历史"):
    #     """绘制损失历史"""
    #     fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    #
    #     # 设置标题（测试中文显示）
    #     fig.suptitle(title, fontsize=16, fontweight='bold')
    #
    #     # 绘制总损失
    #     if 'train_total_loss' in history and 'val_total_loss' in history:
    #         train_loss = history['train_total_loss']
    #         val_loss = history['val_total_loss']
    #
    #         epochs = range(1, len(train_loss) + 1)
    #
    #         axes[0].plot(epochs, train_loss, 'b-', label='训练损失', linewidth=2)
    #         axes[0].plot(epochs, val_loss, 'r-', label='验证损失', linewidth=2)
    #         axes[0].set_xlabel('轮次', fontsize=12)
    #         axes[0].set_ylabel('损失', fontsize=12)
    #         axes[0].set_title('总损失变化', fontsize=14, fontweight='bold')
    #         axes[0].legend(fontsize=11)
    #         axes[0].grid(True, alpha=0.3)
    #
    #         # 使用对数刻度如果损失值变化很大
    #         if len(train_loss) > 0 and max(train_loss) / (min(train_loss) + 1e-8) > 100:
    #             axes[0].set_yscale('log')
    #
    #     # 绘制学习率
    #     if 'learning_rate' in history:
    #         lr = history['learning_rate']
    #         epochs = range(1, len(lr) + 1)
    #
    #         axes[1].plot(epochs, lr, 'g-', linewidth=2)
    #         axes[1].set_xlabel('轮次', fontsize=12)
    #         axes[1].set_ylabel('学习率', fontsize=12)
    #         axes[1].set_title('学习率变化', fontsize=14, fontweight='bold')
    #         axes[1].grid(True, alpha=0.3)
    #
    #     plt.tight_layout()
    #     plt.savefig(os.path.join(self.output_dir, 'training_history.png'),
    #                 dpi=300, bbox_inches='tight')
    #     plt.close()
    #
    # def plot_target_loss(self, history: Dict[str, List], target_name: str):
    #     """绘制特定目标的损失"""
    #     fig, ax = plt.subplots(figsize=(10, 6))
    #
    #     train_key = f'train_{target_name}_loss'
    #     val_key = f'val_{target_name}_loss'
    #
    #     if train_key in history and val_key in history:
    #         train_loss = history[train_key]
    #         val_loss = history[val_key]
    #
    #         epochs = range(1, len(train_loss) + 1)
    #
    #         ax.plot(epochs, train_loss, 'b-', label='训练损失', linewidth=2)
    #         ax.plot(epochs, val_loss, 'r-', label='验证损失', linewidth=2)
    #         ax.set_xlabel('轮次', fontsize=12)
    #         ax.set_ylabel('损失', fontsize=12)
    #         ax.set_title(f'{target_name} 损失变化', fontsize=14, fontweight='bold')
    #         ax.legend(fontsize=11)
    #         ax.grid(True, alpha=0.3)
    #
    #         # 使用对数刻度如果损失值变化很大
    #         if len(train_loss) > 0 and max(train_loss) / (min(train_loss) + 1e-8) > 100:
    #             ax.set_yscale('log')
    #
    #     plt.tight_layout()
    #     plt.savefig(os.path.join(self.output_dir, f'{target_name}_loss.png'), dpi=300, bbox_inches='tight')
    #     plt.close()
    #
    # def plot_predictions_vs_targets(self, predictions: Dict[str, np.ndarray],
    #                                 targets: Dict[str, np.ndarray]):
    #     """绘制预测值与真实值对比"""
    #     num_targets = len(predictions)
    #     fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    #     axes = axes.flatten()
    #
    #     target_names = list(predictions.keys())
    #
    #     for i, target_name in enumerate(target_names[:6]):  # 最多显示6个目标
    #         if i < len(axes):
    #             pred = predictions[target_name].flatten()
    #             true = targets[target_name].flatten()
    #
    #             # 限制样本数量以提高性能
    #             max_points = min(1000, len(pred))
    #             indices = np.random.choice(len(pred), max_points, replace=False)
    #             pred_sample = pred[indices]
    #             true_sample = true[indices]
    #
    #             # 散点图
    #             axes[i].scatter(true_sample, pred_sample, alpha=0.5, s=10)
    #
    #             # 添加对角线
    #             min_val = min(true_sample.min(), pred_sample.min())
    #             max_val = max(true_sample.max(), pred_sample.max())
    #             axes[i].plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.7)
    #
    #             axes[i].set_xlabel('真实值', fontsize=10)
    #             axes[i].set_ylabel('预测值', fontsize=10)
    #             axes[i].set_title(target_name, fontsize=12)
    #
    #             # 计算R²分数
    #             from sklearn.metrics import r2_score
    #             if len(pred) > 0:
    #                 r2 = r2_score(true, pred)
    #                 axes[i].text(0.05, 0.95, f'R² = {r2:.3f}',
    #                              transform=axes[i].transAxes,
    #                              fontsize=10,
    #                              verticalalignment='top',
    #                              bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    #
    #     plt.tight_layout()
    #     plt.savefig(os.path.join(self.output_dir, 'predictions_vs_targets.png'), dpi=300, bbox_inches='tight')
    #     plt.close()

    def plot_training_history(self, history: Dict[str, Any]):
        """绘制完整的训练历史（兼容旧接口）"""
        try:
            # 首先尝试绘制简化的总损失
            simple_history = {}

            # 提取总损失
            if 'train_loss' in history:
                if isinstance(history['train_loss'], dict):
                    # 如果是字典，直接使用
                    if 'total' in history['train_loss']:
                        simple_history['train_total_loss'] = history['train_loss']['total']
                elif isinstance(history['train_loss'], list) and len(history['train_loss']) > 0:
                    # 如果是列表，检查第一个元素
                    if isinstance(history['train_loss'][0], dict):
                        # 字典列表，提取总损失
                        train_total_loss = []
                        for epoch_data in history['train_loss']:
                            if isinstance(epoch_data, dict):
                                train_total_loss.append(epoch_data.get('total', 0))
                            else:
                                train_total_loss.append(float(epoch_data))
                        simple_history['train_total_loss'] = train_total_loss
                    else:
                        simple_history['train_total_loss'] = [float(x) for x in history['train_loss']]

            if 'val_loss' in history:
                if isinstance(history['val_loss'], dict):
                    # 如果是字典，直接使用
                    if 'total' in history['val_loss']:
                        simple_history['val_total_loss'] = history['val_loss']['total']
                elif isinstance(history['val_loss'], list) and len(history['val_loss']) > 0:
                    # 如果是列表，检查第一个元素
                    if isinstance(history['val_loss'][0], dict):
                        # 字典列表，提取总损失
                        val_total_loss = []
                        for epoch_data in history['val_loss']:
                            if isinstance(epoch_data, dict):
                                val_total_loss.append(epoch_data.get('total', 0))
                            else:
                                val_total_loss.append(float(epoch_data))
                        simple_history['val_total_loss'] = val_total_loss
                    else:
                        simple_history['val_total_loss'] = [float(x) for x in history['val_loss']]

            if 'learning_rate' in history:
                simple_history['learning_rate'] = [float(x) for x in history['learning_rate']]

            # 绘制损失
            if 'train_total_loss' in simple_history and 'val_total_loss' in simple_history:
                self.plot_loss_history(simple_history)
            else:
                print("警告: 无法提取总损失数据，跳过总损失可视化")

            # 绘制各目标损失
            if isinstance(history.get('train_loss'), dict):
                # 收集所有目标键
                target_keys = [k for k in history['train_loss'].keys() if k != 'total']

                # 为每个目标绘制损失
                for target_key in target_keys:
                    if target_key in history['train_loss'] and target_key in history.get('val_loss', {}):
                        target_history = {
                            f'train_{target_key}_loss': history['train_loss'][target_key],
                            f'val_{target_key}_loss': history['val_loss'][target_key]
                        }

                        if target_history[f'train_{target_key}_loss'] and target_history[f'val_{target_key}_loss']:
                            self.plot_target_loss(target_history, target_key)

        except Exception as e:
            print(f"绘制训练历史失败: {e}")
            import traceback
            traceback.print_exc()