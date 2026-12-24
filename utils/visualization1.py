#coding=utf8


"""
可视化模块 - 绘制图表和可视化结果
"""
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os


class Visualizer:
    """可视化器"""

    def __init__(self, output_dir: str = "./output", style: str = "seaborn"):
        """
        初始化可视化器

        Args:
            output_dir: 输出目录
            style: 绘图样式 ('seaborn', 'matplotlib', 'plotly')
        """
        self.output_dir = output_dir
        self.style = style

        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)

        # 设置绘图样式
        self._setup_style()

    def _setup_style(self):
        """设置绘图样式"""
        if self.style == "seaborn":
            sns.set_style("whitegrid")
            sns.set_palette("husl")
            plt.rcParams['figure.figsize'] = (12, 8)
            plt.rcParams['font.size'] = 12
        elif self.style == "matplotlib":
            plt.style.use('ggplot')
            plt.rcParams['figure.figsize'] = (12, 8)
            plt.rcParams['font.size'] = 12

    def plot_training_history(self, history: Dict[str, List], save_path: Optional[str] = None):
        """绘制训练历史"""
        if save_path is None:
            save_path = os.path.join(self.output_dir, "training_history.png")

        if self.style in ["seaborn", "matplotlib"]:
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))

            # 绘制训练和验证损失
            if 'train_loss' in history and 'val_loss' in history:
                axes[0, 0].plot(history['train_loss'], label='Train Loss')
                axes[0, 0].plot(history['val_loss'], label='Val Loss')
                axes[0, 0].set_xlabel('Epoch')
                axes[0, 0].set_ylabel('Loss')
                axes[0, 0].set_title('Training and Validation Loss')
                axes[0, 0].legend()
                axes[0, 0].grid(True)

            # 绘制学习率
            if 'learning_rate' in history:
                axes[0, 1].plot(history['learning_rate'], color='green')
                axes[0, 1].set_xlabel('Epoch')
                axes[0, 1].set_ylabel('Learning Rate')
                axes[0, 1].set_title('Learning Rate Schedule')
                axes[0, 1].grid(True)

            # 绘制准确率（如果有）
            if 'train_accuracy' in history and 'val_accuracy' in history:
                axes[1, 0].plot(history['train_accuracy'], label='Train Accuracy')
                axes[1, 0].plot(history['val_accuracy'], label='Val Accuracy')
                axes[1, 0].set_xlabel('Epoch')
                axes[1, 0].set_ylabel('Accuracy')
                axes[1, 0].set_title('Training and Validation Accuracy')
                axes[1, 0].legend()
                axes[1, 0].grid(True)

            # 绘制其他指标
            if 'metrics' in history:
                metrics_history = history['metrics']
                for i, (metric_name, metric_values) in enumerate(metrics_history.items()):
                    if i < 4:  # 只显示前4个指标
                        row = 1 + i // 2
                        col = i % 2
                        axes[row, col].plot(metric_values)
                        axes[row, col].set_xlabel('Epoch')
                        axes[row, col].set_ylabel(metric_name)
                        axes[row, col].set_title(f'{metric_name} History')
                        axes[row, col].grid(True)

            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

        elif self.style == "plotly":
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=('Training and Validation Loss', 'Learning Rate',
                                'Accuracy', 'Metrics')
            )

            if 'train_loss' in history and 'val_loss' in history:
                fig.add_trace(
                    go.Scatter(y=history['train_loss'], mode='lines', name='Train Loss'),
                    row=1, col=1
                )
                fig.add_trace(
                    go.Scatter(y=history['val_loss'], mode='lines', name='Val Loss'),
                    row=1, col=1
                )

            if 'learning_rate' in history:
                fig.add_trace(
                    go.Scatter(y=history['learning_rate'], mode='lines', name='LR'),
                    row=1, col=2
                )

            if 'train_accuracy' in history and 'val_accuracy' in history:
                fig.add_trace(
                    go.Scatter(y=history['train_accuracy'], mode='lines', name='Train Acc'),
                    row=2, col=1
                )
                fig.add_trace(
                    go.Scatter(y=history['val_accuracy'], mode='lines', name='Val Acc'),
                    row=2, col=1
                )

            fig.update_layout(height=800, width=1200, title_text="Training History")
            fig.write_html(os.path.join(self.output_dir, "training_history.html"))
            fig.write_image(save_path)

    def plot_backtest_results(self, results: Dict[str, Any], metrics: Dict[str, float],
                              save_path: Optional[str] = None):
        """绘制回测结果"""
        if save_path is None:
            save_path = os.path.join(self.output_dir, "backtest_results.png")

        portfolio_values = results.get('portfolio_values', [])
        benchmark_values = results.get('benchmark_values', [])
        dates = results.get('dates', [])

        if self.style in ["seaborn", "matplotlib"]:
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))

            # 1. 净值曲线
            axes[0, 0].plot(dates, portfolio_values, label='Portfolio', linewidth=2)
            if benchmark_values:
                axes[0, 0].plot(dates, benchmark_values, label='Benchmark', linewidth=2, alpha=0.7)
            axes[0, 0].set_xlabel('Date')
            axes[0, 0].set_ylabel('Portfolio Value')
            axes[0, 0].set_title('Portfolio Value Over Time')
            axes[0, 0].legend()
            axes[0, 0].grid(True)

            # 2. 收益率分布
            returns = results.get('returns', [])
            if returns:
                axes[0, 1].hist(returns, bins=50, edgecolor='black', alpha=0.7)
                axes[0, 1].axvline(x=0, color='red', linestyle='--')
                axes[0, 1].set_xlabel('Daily Return')
                axes[0, 1].set_ylabel('Frequency')
                axes[0, 1].set_title('Distribution of Daily Returns')
                axes[0, 1].grid(True)

            # 3. 回撤曲线
            drawdown = results.get('drawdown', [])
            if drawdown:
                axes[0, 2].fill_between(dates, 0, drawdown, color='red', alpha=0.3)
                axes[0, 2].plot(dates, drawdown, color='red', linewidth=1)
                axes[0, 2].set_xlabel('Date')
                axes[0, 2].set_ylabel('Drawdown')
                axes[0, 2].set_title('Portfolio Drawdown')
                axes[0, 2].grid(True)

            # 4. 月度收益率热力图
            monthly_returns = results.get('monthly_returns', pd.DataFrame())
            if not monthly_returns.empty:
                # 创建月度收益热力图
                monthly_pivot = monthly_returns.pivot_table(index='year', columns='month', values='return')
                im = axes[1, 0].imshow(monthly_pivot.values, cmap='RdYlGn', aspect='auto')
                axes[1, 0].set_xlabel('Month')
                axes[1, 0].set_ylabel('Year')
                axes[1, 0].set_title('Monthly Returns Heatmap')
                plt.colorbar(im, ax=axes[1, 0])

            # 5. 指标雷达图
            if metrics:
                # 选择关键指标
                key_metrics = ['annual_return', 'sharpe_ratio', 'max_drawdown', 'win_rate', 'profit_factor']
                metric_values = [metrics.get(m, 0) for m in key_metrics]

                # 归一化（除了最大回撤）
                normalized = []
                for i, (metric, value) in enumerate(zip(key_metrics, metric_values)):
                    if metric == 'max_drawdown':
                        # 回撤越小越好，所以取倒数
                        normalized.append(1 - min(value, 0.5) * 2)  # 假设最大回撤不超过50%
                    elif metric == 'annual_return':
                        normalized.append(min(value * 5, 1))  # 假设年化收益不超过20%
                    elif metric == 'sharpe_ratio':
                        normalized.append(min(value / 3, 1))  # 假设夏普不超过3
                    elif metric == 'win_rate':
                        normalized.append(value)
                    elif metric == 'profit_factor':
                        normalized.append(min(value / 5, 1))  # 假设盈亏比不超过5

                # 绘制雷达图
                angles = np.linspace(0, 2 * np.pi, len(key_metrics), endpoint=False).tolist()
                normalized += normalized[:1]  # 闭合图形
                angles += angles[:1]

                axes[1, 1] = plt.subplot(236, polar=True)
                axes[1, 1].plot(angles, normalized, 'o-', linewidth=2)
                axes[1, 1].fill(angles, normalized, alpha=0.25)
                axes[1, 1].set_xticks(angles[:-1])
                axes[1, 1].set_xticklabels(key_metrics)
                axes[1, 1].set_title('Performance Metrics Radar', size=14, color='blue', pad=20)

            # 6. 持仓分布（最后一个交易日）
            positions = results.get('positions', {})
            if positions:
                stock_codes = list(positions.keys())
                values = list(positions.values())

                # 只显示前10大持仓
                if len(stock_codes) > 10:
                    indices = np.argsort(values)[-10:]
                    stock_codes = [stock_codes[i] for i in indices]
                    values = [values[i] for i in indices]

                axes[1, 2].barh(stock_codes, values)
                axes[1, 2].set_xlabel('Position Value')
                axes[1, 2].set_title('Top Holdings')
                axes[1, 2].grid(True, axis='x')

            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

        elif self.style == "plotly":
            # 使用Plotly创建交互式图表
            fig = make_subplots(
                rows=2, cols=3,
                subplot_titles=('Portfolio Value', 'Return Distribution', 'Drawdown',
                                'Monthly Returns', 'Metrics Radar', 'Holdings')
            )

            # 净值曲线
            fig.add_trace(
                go.Scatter(x=dates, y=portfolio_values, mode='lines', name='Portfolio'),
                row=1, col=1
            )

            if benchmark_values:
                fig.add_trace(
                    go.Scatter(x=dates, y=benchmark_values, mode='lines', name='Benchmark'),
                    row=1, col=1
                )

            # 收益率分布
            if returns:
                fig.add_trace(
                    go.Histogram(x=returns, nbinsx=50, name='Returns'),
                    row=1, col=2
                )

            # 回撤曲线
            if drawdown:
                fig.add_trace(
                    go.Scatter(x=dates, y=drawdown, mode='lines', fill='tozeroy', name='Drawdown'),
                    row=1, col=3
                )

            fig.update_layout(height=800, width=1200, title_text="Backtest Results")
            fig.write_html(os.path.join(self.output_dir, "backtest_results.html"))
            fig.write_image(save_path)

    def plot_prediction_results(self, predictions: np.ndarray, targets: np.ndarray,
                                feature_names: Optional[List[str]] = None,
                                save_path: Optional[str] = None):
        """绘制预测结果"""
        if save_path is None:
            save_path = os.path.join(self.output_dir, "prediction_results.png")

        if self.style in ["seaborn", "matplotlib"]:
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))

            # 1. 预测vs真实散点图
            axes[0, 0].scatter(targets, predictions, alpha=0.5)
            axes[0, 0].plot([targets.min(), targets.max()], [targets.min(), targets.max()],
                            'r--', linewidth=2)
            axes[0, 0].set_xlabel('True Values')
            axes[0, 0].set_ylabel('Predictions')
            axes[0, 0].set_title('Predictions vs True Values')
            axes[0, 0].grid(True)

            # 2. 残差图
            residuals = predictions - targets
            axes[0, 1].scatter(predictions, residuals, alpha=0.5)
            axes[0, 1].axhline(y=0, color='r', linestyle='--')
            axes[0, 1].set_xlabel('Predictions')
            axes[0, 1].set_ylabel('Residuals')
            axes[0, 1].set_title('Residual Plot')
            axes[0, 1].grid(True)

            # 3. 残差分布
            axes[1, 0].hist(residuals, bins=50, edgecolor='black', alpha=0.7)
            axes[1, 0].axvline(x=0, color='red', linestyle='--')
            axes[1, 0].set_xlabel('Residuals')
            axes[1, 0].set_ylabel('Frequency')
            axes[1, 0].set_title('Distribution of Residuals')
            axes[1, 0].grid(True)

            # 4. 时间序列图（如果是时间序列数据）
            if len(predictions) > 100:  # 只显示前100个点
                n_show = 100
                indices = np.arange(n_show)

                axes[1, 1].plot(indices, targets[:n_show], label='True', linewidth=2)
                axes[1, 1].plot(indices, predictions[:n_show], label='Predicted', linewidth=2, alpha=0.7)
                axes[1, 1].set_xlabel('Sample Index')
                axes[1, 1].set_ylabel('Value')
                axes[1, 1].set_title('Time Series Prediction')
                axes[1, 1].legend()
                axes[1, 1].grid(True)

            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

    def plot_feature_importance(self, feature_importance: Dict[str, float],
                                top_n: int = 20, save_path: Optional[str] = None):
        """绘制特征重要性"""
        if save_path is None:
            save_path = os.path.join(self.output_dir, "feature_importance.png")

        # 排序并选择top_n
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        top_features = sorted_features[:top_n]

        feature_names = [f[0] for f in top_features]
        importance_values = [f[1] for f in top_features]

        if self.style in ["seaborn", "matplotlib"]:
            fig, ax = plt.subplots(figsize=(12, 8))

            y_pos = np.arange(len(feature_names))
            ax.barh(y_pos, importance_values, align='center')
            ax.set_yticks(y_pos)
            ax.set_yticklabels(feature_names)
            ax.invert_yaxis()  # 最重要的在顶部
            ax.set_xlabel('Importance')
            ax.set_title('Top Feature Importance')
            ax.grid(True, axis='x')

            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

        elif self.style == "plotly":
            fig = go.Figure(go.Bar(
                x=importance_values,
                y=feature_names,
                orientation='h'
            ))

            fig.update_layout(
                title="Top Feature Importance",
                xaxis_title="Importance",
                yaxis_title="Features",
                height=600,
                width=800
            )

            fig.write_html(os.path.join(self.output_dir, "feature_importance.html"))
            fig.write_image(save_path)

    def plot_correlation_matrix(self, data: pd.DataFrame, save_path: Optional[str] = None):
        """绘制相关性矩阵"""
        if save_path is None:
            save_path = os.path.join(self.output_dir, "correlation_matrix.png")

        # 计算相关性矩阵
        corr_matrix = data.corr()

        if self.style in ["seaborn", "matplotlib"]:
            fig, ax = plt.subplots(figsize=(12, 10))

            mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
            cmap = sns.diverging_palette(230, 20, as_cmap=True)

            sns.heatmap(corr_matrix, mask=mask, cmap=cmap, center=0,
                        square=True, linewidths=.5, cbar_kws={"shrink": .5},
                        annot=False, fmt=".2f")

            plt.title('Feature Correlation Matrix')
            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                              labels: Optional[List[str]] = None,
                              save_path: Optional[str] = None):
        """绘制混淆矩阵"""
        if save_path is None:
            save_path = os.path.join(self.output_dir, "confusion_matrix.png")

        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y_true, y_pred)

        if self.style in ["seaborn", "matplotlib"]:
            fig, ax = plt.subplots(figsize=(8, 6))

            if labels is None:
                labels = [f"Class {i}" for i in range(cm.shape[0])]

            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                        xticklabels=labels, yticklabels=labels)

            plt.xlabel('Predicted')
            plt.ylabel('True')
            plt.title('Confusion Matrix')
            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

    def create_dashboard(self, results: Dict[str, Any], save_path: Optional[str] = None):
        """创建综合仪表板"""
        if save_path is None:
            save_path = os.path.join(self.output_dir, "dashboard.html")

        if self.style == "plotly":
            # 创建仪表板
            fig = make_subplots(
                rows=3, cols=4,
                specs=[[{"type": "scatter"}, {"type": "scatter"}, {"type": "scatter"}, {"type": "scatter"}],
                       [{"type": "histogram"}, {"type": "heatmap"}, {"type": "bar"}, {"type": "scatter"}],
                       [{"colspan": 2, "type": "scatter"}, None, {"type": "pie"}, {"type": "table"}]],
                subplot_titles=('Portfolio Value', 'Cumulative Returns', 'Drawdown', 'Daily Returns',
                                'Return Distribution', 'Correlation Heatmap', 'Top Holdings', 'Rolling Sharpe',
                                'Monthly Returns', None, 'Sector Allocation', 'Performance Metrics')
            )

            # 这里添加具体的图表内容
            # 由于内容较多，省略具体实现

            fig.update_layout(height=1200, width=1600, title_text="Trading Dashboard")
            fig.write_html(save_path)