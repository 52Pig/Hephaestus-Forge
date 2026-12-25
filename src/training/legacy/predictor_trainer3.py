#coding=utf8
"""
多目标预测模型训练器
位置：Hephaestus-Forge/training/predictor_trainer.py
"""
import os,sys
import pickle

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import json
from datetime import datetime
# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.recall.models.multi_target.multi_target_predictor import MultiTargetPredictor
from src.training.adaptive_loss import AdaptiveLossWeights  # 导入自适应权重类
from utils.logger import Logger


class PredictorTrainer:
    """多目标预测模型训练器"""

    def __init__(self, config, device='cuda'):
        self.config = config
        self.device = torch.device(device)

        log_dir = config.training.log_dir
        os.makedirs(log_dir, exist_ok=True)
        log_filename = datetime.now().strftime("train_%Y%m%d_%H%M%S.log")
        self.logger = Logger(os.path.join(log_dir, log_filename))
        # self.logger = Logger(config.training.log_dir)
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.train_dataset = None  # 添加对训练数据集的引用

        # 初始化自适应损失权重管理器
        self.adaptive_weights = None
        self.use_adaptive_weights = getattr(config.training, 'use_adaptive_weights', False)

        if self.use_adaptive_weights:
            print("启用自适应损失权重")
            self.initialize_adaptive_weights()
        else:
            print("未启用自适应损失权重")

    def initialize_adaptive_weights(self):
        """初始化自适应权重管理器"""
        if not hasattr(self.config.model, 'loss_weights'):
            # 创建默认损失权重
            self.config.model.loss_weights = {
                'next_2d_7d_log_return': 1.5,
                'next_1d_buy_timing': 1.0,
                'next_2d_rank_score': 1.2,
                'next_2d_sector_strength': 0.8,
                'next_2d_log_return_over_sectors': 1.3,
                'next_2d_market_positive_log_return': 1.0,
                'next_2d_7d_max_drawdown': 2.0
            }

        initial_weights = self.config.model.loss_weights.copy()
        # 确保配置中的目标列都有对应的权重
        for target in self.config.data.target_columns:
            if target not in initial_weights:
                print(f"警告: 目标 {target} 没有配置损失权重，使用默认值 1.0")
                initial_weights[target] = 1.0

        self.adaptive_weights = AdaptiveLossWeights(
            initial_weights=initial_weights,
            min_weight=getattr(self.config.training, 'min_loss_weight', 0.1),
            max_weight=getattr(self.config.training, 'max_loss_weight', 5.0),
            adjustment_factor=getattr(self.config.training, 'adjustment_factor', 1.2),
            patience=getattr(self.config.training, 'weight_adjust_patience', 3),
            performance_window=getattr(self.config.training, 'performance_window', 5)
        )

        print(f"启用自适应损失权重")
        print(f"初始权重: {initial_weights}")
        print(f"权重范围: [{self.adaptive_weights.min_weight}, {self.adaptive_weights.max_weight}]")

    def set_train_dataset(self, train_dataset):
        """设置训练数据集以便保存归一化器"""
        self.train_dataset = train_dataset

    def initialize_model(self, num_numerical_features, num_sectors, num_global_features):
        """初始化预测模型"""
        self.model = MultiTargetPredictor(
            config=self.config.model,
            num_numerical_features=num_numerical_features,
            num_sectors=num_sectors,
            num_global_features=num_global_features
        ).to(self.device)

        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config.training.learning_rate,
            weight_decay=self.config.training.weight_decay
        )

        if self.config.training.use_scheduler:
            if self.config.training.scheduler_type == 'cosine':
                self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                    self.optimizer,
                    T_max=self.config.training.num_epochs,
                    eta_min=self.config.training.scheduler_params.get('eta_min', 1e-6)
                )
            elif self.config.training.scheduler_type == 'plateau':
                # 从 scheduler_params 中提取 ReduceLROnPlateau 的参数
                params = self.config.training.scheduler_params
                self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                    self.optimizer,
                    mode=params.get('mode', 'min'),
                    factor=params.get('factor', 0.5),
                    patience=params.get('patience', 3),
                    threshold=params.get('threshold', 1e-4),
                    min_lr=params.get('min_lr', 1e-6)
                )
            else:
                # 默认使用余弦退火
                self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                    self.optimizer,
                    T_max=self.config.training.num_epochs
                )

        print(f"预测模型初始化完成")
        print(f"设备: {self.device}")
        print(f"参数数量: {sum(p.numel() for p in self.model.parameters()):,}")

    def train_epoch(self, train_loader):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        epoch_losses = {}
        individual_losses_history = {k: [] for k in self.config.data.target_columns}
        max_grad_norm = 1.0  # 梯度裁剪阈值

        for batch_idx, batch in enumerate(tqdm(train_loader, desc="训练")):
            # 检查批数据
            if torch.isnan(batch['features']).any() or torch.isinf(batch['features']).any():
                print(f"批 {batch_idx}: 特征包含NaN或Inf，跳过")
                continue

            # 准备数据
            features = batch['features'].to(self.device)
            sectors = batch['sectors'].to(self.device)
            historical_features = batch.get('historical_features', None)  # 获取历史数据
            if historical_features is not None:
                historical_features = historical_features.to(self.device)
            sample_weights = batch.get('weights')   # 样本权重
            if sample_weights is not None:
                sample_weights = sample_weights.to(self.device)

            # 获取当天接近涨停标记
            is_near_limit_up = batch.get('is_near_limit_up', 0)
            if is_near_limit_up is not None:
                is_near_limit_up = is_near_limit_up.to(self.device)
                if sample_weights is None:
                    sample_weights = torch.ones_like(is_near_limit_up, dtype=torch.float32)
                # 涨停样本权重置零（即不参与损失计算）
                sample_weights = torch.where(is_near_limit_up, torch.zeros_like(sample_weights), sample_weights)



            global_features = batch.get('global_features', None)
            if global_features is not None:
                global_features = global_features.to(self.device)

            # 准备目标
            targets = {}
            for i, target_name in enumerate(self.config.data.target_columns):
                targets[target_name] = batch['targets'][:, i].to(self.device)

            # 获取日期信息用于listwise损失
            dates = batch.get('date', None)
            if dates is None:
                # 如果没有date字段，尝试从其他字段构造
                dates = [f"sample_{i}" for i in range(len(batch['features']))]
            # 前向传播
            predictions , logits_dict= self.model(features, sectors, global_features=global_features, historical_data=historical_features, return_logits=True, dates=dates)
            # 记录 logits 统计（例如每 100 个 batch 打印一次）
            if batch_idx % 10000 == 0:
                for target_name, logits in logits_dict.items():
                    if self.model.use_sigmoid[target_name]:  # 只关注使用了 sigmoid 的目标
                        logits_np = logits.detach().cpu().numpy()
                        print(
                            f"  {target_name} logits: min={logits_np.min():.2f}, max={logits_np.max():.2f}, mean={logits_np.mean():.2f}, std={logits_np.std():.2f}")
                        if np.abs(logits_np).max() > 10:
                            print(f"    警告：{target_name} logits 绝对值过大！")


            # 获取当前权重
            current_weights = self.adaptive_weights.get_weights() if self.use_adaptive_weights else self.config.model.loss_weights

            # 检查预测值
            for target_name, pred in predictions.items():
                if torch.isnan(pred).any() or torch.isinf(pred).any():
                    print(f"批 {batch_idx}: {target_name} 预测值异常")
                    # 修复预测值
                    predictions[target_name] = torch.nan_to_num(pred, nan=0.5, posinf=1.0, neginf=0.0)

            # # 获取当前权重（如果是自适应权重）
            # if self.use_adaptive_weights and self.adaptive_weights:
            #     current_weights = self.adaptive_weights.get_weights()
            # else:
            #     # 使用配置中的权重
            #     current_weights = {}
            #     for target_name in self.config.data.target_columns:
            #         if hasattr(self.config.model, 'loss_weights') and target_name in self.config.model.loss_weights:
            #             current_weights[target_name] = self.config.model.loss_weights[target_name]
            #         else:
            #             current_weights[target_name] = 1.0

            # 计算损失
            loss, individual_losses = self.model.compute_loss(
                predictions, targets, current_weights, sample_weights, dates, is_near_limit_up
            )

            # 如果损失为NaN或太大，跳过这个批次
            if torch.isnan(loss) or torch.isinf(loss) or loss.item() > 1000:
                print(f"批 {batch_idx}: 损失过大 ({loss.item():.2f})，跳过")
                self.optimizer.zero_grad()
                continue

            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
            # torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.training.grad_clip)

            # 单独对LSTM参数更严格的裁剪
            lstm_params = [p for n, p in self.model.named_parameters() if 'lstm' in n]
            if lstm_params:
                torch.nn.utils.clip_grad_norm_(lstm_params, self.config.training.grad_clip * 0.5)

            # 检查梯度
            for name, param in self.model.named_parameters():
                if param.grad is not None and (torch.isnan(param.grad).any() or torch.isinf(param.grad).any()):
                    print(f"警告: {name} 梯度包含NaN或Inf")
                    param.grad = torch.nan_to_num(param.grad, nan=0.0, posinf=1.0, neginf=-1.0)

            self.optimizer.step()

            # 记录损失
            total_loss += loss.item()
            for key, val in individual_losses.items():
                if key not in epoch_losses:
                    epoch_losses[key] = 0.0
                epoch_losses[key] += val
                individual_losses_history[key].append(val)

        # 计算平均损失
        num_batches = len(train_loader)
        avg_total_loss = total_loss / num_batches
        avg_losses = {k: v / num_batches for k, v in epoch_losses.items()}
        avg_losses['total'] = avg_total_loss

        return avg_losses, individual_losses_history

    def validate(self, val_loader):
        """验证模型"""
        self.model.eval()
        total_loss = 0
        val_losses = {}
        individual_losses_history = {k: [] for k in self.config.data.target_columns}

        with torch.no_grad():
            for batch in tqdm(val_loader, desc="验证"):
                # 准备数据
                features = batch['features'].to(self.device)
                sectors = batch['sectors'].to(self.device)
                historical_features = batch.get('historical_features', None)
                if historical_features is not None:
                    historical_features = historical_features.to(self.device)
                sample_weights = batch.get('weights')  # 样本权重
                if sample_weights is not None:
                    sample_weights = sample_weights.to(self.device)
                global_features = batch.get('global_features', None)
                if global_features is not None:
                    global_features = global_features.to(self.device)

                # 准备目标
                targets = {}
                for i, target_name in enumerate(self.config.data.target_columns):
                    targets[target_name] = batch['targets'][:, i].to(self.device)
                dates = batch.get('date', None)
                is_near_limit_up = batch.get('is_near_limit_up', 0)
                # 前向传播
                # predictions = self.model(features, sectors, global_features=global_features)
                predictions = self.model(features, sectors, global_features=global_features,
                                         historical_data=historical_features, dates=dates, is_near_limit_up=is_near_limit_up)
                # 获取当前权重
                if self.use_adaptive_weights and self.adaptive_weights:
                    current_weights = self.adaptive_weights.get_weights()
                else:
                    # current_weights = self.config.model.loss_weights
                    # 使用配置中的权重
                    current_weights = {}
                    for target_name in self.config.data.target_columns:
                        if hasattr(self.config.model, 'loss_weights') and target_name in self.config.model.loss_weights:
                            current_weights[target_name] = self.config.model.loss_weights[target_name]
                        else:
                            current_weights[target_name] = 1.0
                # 计算损失
                loss, individual_losses = self.model.compute_loss(
                    predictions, targets, current_weights, sample_weights, dates, is_near_limit_up
                )

                # 记录损失
                total_loss += loss.item()
                for key, val in individual_losses.items():
                    if key not in val_losses:
                        val_losses[key] = 0.0
                    val_losses[key] += val
                    individual_losses_history[key].append(val)

        # 计算平均损失
        num_batches = len(val_loader)
        avg_total_loss = total_loss / num_batches
        avg_losses = {k: v / num_batches for k, v in val_losses.items()}
        avg_losses['total'] = avg_total_loss


        # 计算各目标的平均损失
        target_losses = {}
        for key in individual_losses_history:
            if individual_losses_history[key]:
                target_losses[key] = np.mean(individual_losses_history[key])
        return avg_losses, target_losses

    def train(self, train_loader, val_loader, num_epochs=50):
        """主训练循环"""
        history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rate': [],
            'loss_weights': []  # 记录权重变化
        }

        best_val_loss = float('inf')
        best_epoch = -1

        for epoch in range(num_epochs):
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"\n{'=' * 60}")
            print(f"[{current_time}] Epoch {epoch + 1}/{num_epochs}")
            print(f"{'=' * 60}")

            # 训练
            train_losses, train_individual_losses = self.train_epoch(train_loader)

            # 验证
            val_losses, val_target_losses = self.validate(val_loader)

            # 自适应调整权重（只在验证集上调整）
            if self.use_adaptive_weights and self.adaptive_weights and val_target_losses:
                # 使用验证集上各目标的损失来调整权重
                new_weights = self.adaptive_weights.adaptive_update(
                    val_target_losses,
                    metric_type='loss'
                )

                # 记录权重变化
                history['loss_weights'].append(new_weights.copy())
                # 打印当前权重
                if (epoch + 1) % 5 == 0:
                    self.adaptive_weights.print_status()
            # 更新学习率
            if self.scheduler:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    # 对于 ReduceLROnPlateau，需要传入验证损失
                    self.scheduler.step(val_losses['total'])
                else:
                    self.scheduler.step()

            # 记录历史
            history['train_loss'].append(train_losses)
            history['val_loss'].append(val_losses)
            history['learning_rate'].append(self.optimizer.param_groups[0]['lr'])

            # 打印结果
            print(f"[{current_time}] 训练结果:")
            print(f"  训练损失: {train_losses['total']:.6f}")
            print(f"  验证损失: {val_losses['total']:.6f}")
            print(f"  学习率: {self.optimizer.param_groups[0]['lr']:.6f}")
            # 打印各目标损失
            print(f"\n各目标验证损失:")
            for target_name in self.config.data.target_columns:
                if target_name in val_losses:
                    print(f"  {target_name}: {val_losses[target_name]:.6f}")
            # 保存最佳模型
            if val_losses['total'] < best_val_loss:
                best_val_loss = val_losses['total']
                self.save_model(f"best_predictor_model.pth")

                # 同时保存归一化器
                if self.train_dataset:
                    self.save_scalers("predictor_scalers.pkl")
                # 保存自适应权重状态
                if self.use_adaptive_weights and self.adaptive_weights:
                    self.save_adaptive_weights("best_adaptive_weights.pkl")

                current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                print(f"[{current_time}] 保存最佳模型 (验证损失: {best_val_loss:.6f})")

            # 定期保存检查点
            if (epoch + 1) % 10 == 0:
                self.save_model(f"predictor_epoch_{epoch + 1}.pth")
                # 保存自适应权重状态
                if self.use_adaptive_weights and self.adaptive_weights:
                    self.save_adaptive_weights(f"adaptive_weights_epoch_{epoch + 1}.pkl")

        # 保存最终模型
        self.save_model("final_predictor_model.pth")
        # 保存最终归一化器
        if self.train_dataset:
            self.save_scalers("predictor_scalers_final.pkl")
        # 保存最终自适应权重状态
        if self.use_adaptive_weights and self.adaptive_weights:
            self.save_adaptive_weights("final_adaptive_weights.pkl")
        print(f"\n训练完成!")
        print(f"最佳模型在 Epoch {best_epoch}, 验证损失: {best_val_loss:.6f}")
        return history

    def save_adaptive_weights(self, filename: str):
        """保存自适应权重状态"""
        if not self.adaptive_weights:
            return

        save_dir = self.config.training.checkpoint_dir
        os.makedirs(save_dir, exist_ok=True)

        save_path = os.path.join(save_dir, filename)

        weight_state = {
            'current_weights': self.adaptive_weights.current_weights,
            'initial_weights': self.adaptive_weights.initial_weights,
            'performance_history': self.adaptive_weights.performance_history,
            'poor_performance_count': self.adaptive_weights.poor_performance_count,
            'best_performance': self.adaptive_weights.best_performance,
            'config': {
                'min_weight': self.adaptive_weights.min_weight,
                'max_weight': self.adaptive_weights.max_weight,
                'adjustment_factor': self.adaptive_weights.adjustment_factor,
                'patience': self.adaptive_weights.patience,
                'performance_window': self.adaptive_weights.performance_window
            }
        }

        with open(save_path, 'wb') as f:
            pickle.dump(weight_state, f)

        print(f"自适应权重状态已保存到: {save_path}")

    def load_adaptive_weights(self, filepath: str):
        """加载自适应权重状态"""
        if not self.adaptive_weights:
            self.initialize_adaptive_weights()

        with open(filepath, 'rb') as f:
            weight_state = pickle.load(f)

        self.adaptive_weights.current_weights = weight_state['current_weights']
        self.adaptive_weights.performance_history = weight_state['performance_history']
        self.adaptive_weights.poor_performance_count = weight_state['poor_performance_count']
        self.adaptive_weights.best_performance = weight_state['best_performance']

        print(f"自适应权重状态已从 {filepath} 加载")
        print(f"当前权重: {self.adaptive_weights.current_weights}")

    def save_scalers(self, filename: str):
        """保存特征归一化器"""
        if not self.train_dataset:
            print("警告: 没有训练数据集，无法保存归一化器")
            return

        save_dir = self.config.training.checkpoint_dir
        os.makedirs(save_dir, exist_ok=True)

        save_path = os.path.join(save_dir, filename)

        # 调用数据集的方法保存归一化器
        if hasattr(self.train_dataset, 'save_scalers'):
            self.train_dataset.save_scalers(save_path)
        else:
            # 手动保存
            scaler_data = {
                'feature_scalers': getattr(self.train_dataset, 'feature_scalers', {}),
                'sector_to_idx': getattr(self.train_dataset, 'sector_to_idx', {}),
                'max_sectors_per_stock': getattr(self.train_dataset, 'max_sectors_per_stock', 0),
                'numerical_features': self.config.data.numerical_features,
                'target_columns': self.config.data.target_columns
            }
            with open(save_path, 'wb') as f:
                pickle.dump(scaler_data, f)

        print(f"归一化器已保存到: {save_path}")

    def save_model(self, filename):
        """保存模型"""
        save_dir = self.config.training.checkpoint_dir
        os.makedirs(save_dir, exist_ok=True)

        save_path = os.path.join(save_dir, filename)

        torch.save({
            'epoch': len(self.logger.train_losses) if hasattr(self.logger, 'train_losses') else 0,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'num_numerical_features': self.model.num_numerical_features,
            'num_sectors': self.model.num_sectors
        }, save_path)

        print(f"模型已保存到: {save_path}")

    def load_model(self, model_path, num_numerical_features, num_sectors):
        """加载模型"""
        checkpoint = torch.load(model_path, map_location=self.device)

        # 初始化模型
        self.initialize_model(num_numerical_features, num_sectors)

        # 加载状态
        self.model.load_state_dict(checkpoint['model_state_dict'])

        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        print(f"模型已从 {model_path} 加载")
