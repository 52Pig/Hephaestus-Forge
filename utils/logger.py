#coding=utf8

"""
日志记录模块 - 统一的日志记录和实验跟踪
"""
import logging
import os
import json
from datetime import datetime
from typing import Dict, Any, Optional
import wandb
import numpy as np


class Logger:
    """统一的日志记录器"""

    def __init__(self, log_dir: str = "./output/architecture/logs", use_wandb: bool = False,
                 project_name: str = "a_stock_drl_trading"):
        """
        初始化日志记录器

        Args:
            log_dir: 日志目录
            use_wandb: 是否使用WandB
            project_name: WandB项目名
        """
        self.log_dir = log_dir
        self.use_wandb = use_wandb
        self.project_name = project_name

        # 创建日志目录
        os.makedirs(log_dir, exist_ok=True)

        # 初始化文件日志
        self._setup_file_logger()

        # 初始化WandB（如果启用）
        if use_wandb:
            self._setup_wandb()

    def _setup_file_logger(self):
        """设置文件日志记录器"""
        # 创建主日志记录器
        self.logger = logging.getLogger('trading_system')
        self.logger.setLevel(logging.DEBUG)

        # 避免重复添加处理器
        if not self.logger.handlers:
            # 控制台处理器
            console_handler = logging.StreamHandler()
            console_handler.setLevel(logging.INFO)
            console_format = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            console_handler.setFormatter(console_format)
            self.logger.addHandler(console_handler)

            # 文件处理器
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            log_file = os.path.join(self.log_dir, f'trading_{timestamp}.log')
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(logging.DEBUG)
            file_format = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s'
            )
            file_handler.setFormatter(file_format)
            self.logger.addHandler(file_handler)

    def _setup_wandb(self):
        """设置WandB"""
        wandb.init(project=self.project_name, resume="allow")
        self.wandb_run = wandb.run

    def log_epoch(self, epoch: int, train_loss: float, val_loss: float,
                  metrics: Optional[Dict[str, float]] = None):
        """
        记录epoch信息

        Args:
            epoch: epoch编号
            train_loss: 训练损失
            val_loss: 验证损失
            metrics: 其他指标
        """
        log_msg = f"Epoch {epoch}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}"

        if metrics:
            metrics_str = ", ".join([f"{k} = {v:.4f}" for k, v in metrics.items()])
            log_msg += f", Metrics: {metrics_str}"

        self.info(log_msg)

        # 记录到WandB
        if self.use_wandb and self.wandb_run:
            log_data = {
                'epoch': epoch,
                'train_loss': train_loss,
                'val_loss': val_loss
            }
            if metrics:
                log_data.update(metrics)
            wandb.log(log_data)

    def log_trade(self, trade_info: Dict[str, Any]):
        """记录交易信息"""
        self.debug(f"Trade executed: {trade_info}")

        # 保存到交易日志文件
        trade_log_file = os.path.join(self.log_dir, 'trades.jsonl')
        with open(trade_log_file, 'a') as f:
            f.write(json.dumps(trade_info) + '\n')

    def log_portfolio(self, portfolio_info: Dict[str, Any]):
        """记录投资组合信息"""
        self.info(f"Portfolio update: {portfolio_info}")

        # 保存到投资组合日志文件
        portfolio_log_file = os.path.join(self.log_dir, 'portfolio.jsonl')
        with open(portfolio_log_file, 'a') as f:
            f.write(json.dumps(portfolio_info) + '\n')

    def log_experiment_config(self, config: Dict[str, Any]):
        """记录实验配置"""
        config_file = os.path.join(self.log_dir, 'config.json')
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2, default=str)

        self.info(f"Experiment config saved to {config_file}")

        # 记录到WandB
        if self.use_wandb and self.wandb_run:
            wandb.config.update(config)

    def log_metrics(self, metrics: Dict[str, Any], prefix: str = ""):
        """记录指标"""
        for key, value in metrics.items():
            if isinstance(value, (int, float, np.number)):
                full_key = f"{prefix}/{key}" if prefix else key
                self.info(f"{full_key}: {value:.4f}")

                if self.use_wandb and self.wandb_run:
                    wandb.log({full_key: value})

    def debug(self, msg: str):
        """调试级别日志"""
        self.logger.debug(msg)

    def info(self, msg: str):
        """信息级别日志"""
        self.logger.info(msg)

    def warning(self, msg: str):
        """警告级别日志"""
        self.logger.warning(msg)

    def error(self, msg: str):
        """错误级别日志"""
        self.logger.error(msg)

    def critical(self, msg: str):
        """严重级别日志"""
        self.logger.critical(msg)

    def log_hyperparameters(self, params: Dict[str, Any]):
        """记录超参数"""
        params_file = os.path.join(self.log_dir, 'hyperparameters.json')
        with open(params_file, 'w') as f:
            json.dump(params, f, indent=2)

        self.info(f"Hyperparameters saved to {params_file}")

    def save_model_info(self, model_name: str, model_info: Dict[str, Any]):
        """保存模型信息"""
        model_info_file = os.path.join(self.log_dir, f'{model_name}_info.json')
        with open(model_info_file, 'w') as f:
            json.dump(model_info, f, indent=2)

        self.info(f"Model info for {model_name} saved to {model_info_file}")

    def close(self):
        """关闭日志记录器"""
        if self.use_wandb and self.wandb_run:
            wandb.finish()

        # 关闭所有处理器
        for handler in self.logger.handlers:
            handler.close()
            self.logger.removeHandler(handler)
