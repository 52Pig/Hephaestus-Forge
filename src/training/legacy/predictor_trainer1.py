"""
预测器训练器 - 专门用于多目标预测模型训练
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from tqdm import tqdm
import copy

from src.recall.models.multi_target.multi_target_predictor import MultiTargetPredictor
from utils.metrics import PredictionMetrics


class PredictorTrainer:
    """预测器训练器"""

    def __init__(self, model: MultiTargetPredictor, config: Dict[str, Any]):
        self.model = model
        self.config = config
        self.device = next(model.parameters()).device

        # 优化器
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config.get('learning_rate', 1e-3),
            weight_decay=config.get('weight_decay', 1e-4),
            betas=(0.9, 0.999)
        )

        # 学习率调度器
        scheduler_type = config.get('scheduler_type', 'plateau')
        if scheduler_type == 'plateau':
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                patience=config.get('scheduler_patience', 10),
                factor=0.5,
                verbose=True
            )
        elif scheduler_type == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=config.get('T_max', 100),
                eta_min=config.get('eta_min', 1e-6)
            )
        else:
            self.scheduler = None

        # 损失函数
        self.loss_functions = {
            'bce': nn.BCELoss(),
            'mse': nn.MSELoss(),
            'huber': nn.HuberLoss(delta=1.0),
            'mae': nn.L1Loss()
        }

        # 损失权重
        self.loss_weights = config.get('loss_weights', {
            'intraday_buy_timing': 1.0,
            'next_day_log_return': 1.5,
            'mid_long_log_return': 1.2,
            'max_drawdown': 2.0,
            'sector_strength': 0.8,
            'excess_log_return_over_sectors': 1.3,
            'market_positive_log_return_ratio_2d': 1.5
        })

        # 训练历史
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_metrics': [],
            'val_metrics': [],
            'learning_rate': []
        }

        # 最佳模型
        self.best_model_state = None
        self.best_val_loss = float('inf')

    def train_epoch(self, train_loader: DataLoader, epoch: int) -> Tuple[float, Dict[str, float]]:
        """训练一个epoch"""
        self.model.train()

        total_loss = 0.0
        batch_losses = []
        batch_metrics = {target: [] for target in self.loss_weights.keys()}

        progress_bar = tqdm(train_loader, desc=f"Training Epoch {epoch}", leave=False)

        for batch_idx, batch in enumerate(progress_bar):
            # 准备数据
            features = batch['features'].to(self.device)
            sectors = batch['sectors'].to(self.device)

            # 前向传播
            predictions = self.model(features, sectors)

            # 计算损失
            loss = 0.0
            target_metrics = {}

            for i, target_name in enumerate(self.loss_weights.keys()):
                if target_name in predictions:
                    pred = predictions[target_name].squeeze()

                    # 获取目标值
                    if 'targets' in batch:
                        target = batch['targets'][:, i].to(self.device)
                    else:
                        # 从features中提取目标
                        target_key = f"target_{target_name}"
                        if target_key in batch:
                            target = batch[target_key].to(self.device)
                        else:
                            continue

                    # 选择损失函数
                    if target_name in ['intraday_buy_timing', 'max_drawdown', 'sector_strength']:
                        # BCE损失用于0-1之间的目标
                        loss_fn = self.loss_functions['bce']
                        target = torch.clamp(target, 0.0, 1.0)
                    elif target_name in ['next_day_log_return', 'mid_long_log_return',
                                         'excess_log_return_over_sectors', "market_positive_log_return_ratio_2d"]:
                        # Huber损失用于收益率预测（对异常值鲁棒）
                        loss_fn = self.loss_functions['huber']
                    else:
                        # 其他目标使用MSE
                        loss_fn = self.loss_functions['mse']

                    # 计算损失
                    target_loss = loss_fn(pred, target)
                    weight = self.loss_weights.get(target_name, 1.0)
                    weighted_loss = target_loss * weight
                    loss += weighted_loss

                    # 记录指标
                    with torch.no_grad():
                        if target_name in ['intraday_buy_timing', 'max_drawdown', 'sector_strength', 'market_positive_log_return_ratio_2d']:
                            # 分类准确率
                            pred_binary = (pred > 0.5).float()
                            target_binary = (target > 0.5).float()
                            accuracy = (pred_binary == target_binary).float().mean().item()
                            batch_metrics[target_name].append(accuracy)
                        else:
                            # 回归MSE
                            mse = nn.functional.mse_loss(pred, target).item()
                            batch_metrics[target_name].append(mse)

            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()

            # 梯度裁剪
            if self.config.get('grad_clip', 0) > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.get('grad_clip', 1.0)
                )

            self.optimizer.step()

            # 记录损失
            total_loss += loss.item()
            batch_losses.append(loss.item())

            # 更新进度条
            progress_bar.set_postfix({
                'loss': loss.item(),
                'avg_loss': total_loss / (batch_idx + 1)
            })

        # 计算平均损失和指标
        avg_loss = total_loss / len(train_loader)
        avg_metrics = {k: np.mean(v) for k, v in batch_metrics.items() if v}

        return avg_loss, avg_metrics

    def validate(self, val_loader: DataLoader) -> Tuple[float, Dict[str, float]]:
        """验证"""
        self.model.eval()

        total_loss = 0.0
        batch_metrics = {target: [] for target in self.loss_weights.keys()}

        with torch.no_grad():
            for batch in val_loader:
                # 准备数据
                features = batch['features'].to(self.device)
                sectors = batch['sectors'].to(self.device)

                # 前向传播
                predictions = self.model(features, sectors)

                # 计算损失
                loss = 0.0

                for i, target_name in enumerate(self.loss_weights.keys()):
                    if target_name in predictions:
                        pred = predictions[target_name].squeeze()

                        # 获取目标值
                        if 'targets' in batch:
                            target = batch['targets'][:, i].to(self.device)
                        else:
                            target_key = f"target_{target_name}"
                            if target_key in batch:
                                target = batch[target_key].to(self.device)
                            else:
                                continue

                        # 选择损失函数
                        if target_name in ['intraday_buy_timing', 'max_drawdown', 'sector_strength', 'market_positive_log_return_ratio_2d']:
                            loss_fn = self.loss_functions['bce']
                            target = torch.clamp(target, 0.0, 1.0)
                        elif target_name in ['next_day_log_return', 'mid_long_log_return',
                                             'excess_log_return_over_sectors']:
                            loss_fn = self.loss_functions['huber']
                        else:
                            loss_fn = self.loss_functions['mse']

                        # 计算损失
                        target_loss = loss_fn(pred, target)
                        weight = self.loss_weights.get(target_name, 1.0)
                        loss += target_loss * weight

                        # 记录指标
                        if target_name in ['intraday_buy_timing', 'max_drawdown', 'sector_strength', 'market_positive_log_return_ratio_2d']:
                            # 分类准确率
                            pred_binary = (pred > 0.5).float()
                            target_binary = (target > 0.5).float()
                            accuracy = (pred_binary == target_binary).float().mean().item()
                            batch_metrics[target_name].append(accuracy)
                        else:
                            # 回归MSE
                            mse = nn.functional.mse_loss(pred, target).item()
                            batch_metrics[target_name].append(mse)

                total_loss += loss.item()

        # 计算平均损失和指标
        avg_loss = total_loss / len(val_loader)
        avg_metrics = {k: np.mean(v) for k, v in batch_metrics.items() if v}

        return avg_loss, avg_metrics

    def train(self, train_loader: DataLoader, val_loader: DataLoader,
              num_epochs: int = 100, patience: int = 20) -> Dict[str, List]:
        """训练循环"""
        patience_counter = 0

        for epoch in range(1, num_epochs + 1):
            print(f"\nEpoch {epoch}/{num_epochs}")

            # 训练
            train_loss, train_metrics = self.train_epoch(train_loader, epoch)

            # 验证
            val_loss, val_metrics = self.validate(val_loader)

            # 更新学习率
            if self.scheduler is not None:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_metrics'].append(train_metrics)
            self.history['val_metrics'].append(val_metrics)
            self.history['learning_rate'].append(self.optimizer.param_groups[0]['lr'])

            # 打印进度
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}")
            print(f"Learning Rate: {self.optimizer.param_groups[0]['lr']:.6f}")

            # 检查最佳模型
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_model_state = copy.deepcopy(self.model.state_dict())
                patience_counter = 0

                print(f"New best model! Val Loss: {val_loss:.4f}")
            else:
                patience_counter += 1
                print(f"No improvement for {patience_counter} epochs")

            # 早停
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

        # 加载最佳模型
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            print("Loaded best model weights")

        return self.history

    def evaluate(self, test_loader: DataLoader) -> Dict[str, Any]:
        """评估模型"""
        self.model.eval()

        all_predictions = {target: [] for target in self.loss_weights.keys()}
        all_targets = {target: [] for target in self.loss_weights.keys()}

        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Evaluating"):
                features = batch['features'].to(self.device)
                sectors = batch['sectors'].to(self.device)

                # 预测
                predictions = self.model(features, sectors)

                # 收集预测和目标
                for target_name in self.loss_weights.keys():
                    if target_name in predictions:
                        all_predictions[target_name].append(predictions[target_name].cpu().numpy())

                        # 获取目标值
                        if 'targets' in batch:
                            target_idx = list(self.loss_weights.keys()).index(target_name)
                            all_targets[target_name].append(batch['targets'][:, target_idx].cpu().numpy())
                        else:
                            target_key = f"target_{target_name}"
                            if target_key in batch:
                                all_targets[target_name].append(batch[target_key].cpu().numpy())

        # 合并结果
        for target_name in all_predictions:
            if all_predictions[target_name]:
                all_predictions[target_name] = np.concatenate(all_predictions[target_name], axis=0)
            if all_targets[target_name]:
                all_targets[target_name] = np.concatenate(all_targets[target_name], axis=0)

        # 计算指标
        metrics = {}
        for target_name in self.loss_weights.keys():
            if target_name in all_predictions and target_name in all_targets:
                pred = all_predictions[target_name].flatten()
                target = all_targets[target_name].flatten()

                if len(pred) > 0 and len(target) > 0:
                    if target_name in ['intraday_buy_timing', 'max_drawdown', 'sector_strength', 'market_positive_log_return_ratio_2d']:
                        # 分类指标
                        pred_binary = (pred > 0.5).astype(int)
                        target_binary = (target > 0.5).astype(int)

                        metrics[target_name] = {
                            'accuracy': np.mean(pred_binary == target_binary),
                            'precision': np.sum((pred_binary == 1) & (target_binary == 1)) /
                                         (np.sum(pred_binary == 1) + 1e-8),
                            'recall': np.sum((pred_binary == 1) & (target_binary == 1)) /
                                      (np.sum(target_binary == 1) + 1e-8),
                            'f1': 2 * metrics[target_name].get('precision', 0) *
                                  metrics[target_name].get('recall', 0) /
                                  (metrics[target_name].get('precision', 0) +
                                   metrics[target_name].get('recall', 0) + 1e-8)
                        }
                    else:
                        # 回归指标
                        metrics[target_name] = {
                            'mse': np.mean((pred - target) ** 2),
                            'mae': np.mean(np.abs(pred - target)),
                            'rmse': np.sqrt(np.mean((pred - target) ** 2)),
                            'r2': 1 - np.sum((pred - target) ** 2) /
                                  (np.sum((target - np.mean(target)) ** 2) + 1e-8),
                            'correlation': np.corrcoef(pred, target)[0, 1] if len(pred) > 1 else 0
                        }

        return metrics

    def predict(self, data_loader: DataLoader) -> Dict[str, np.ndarray]:
        """进行预测"""
        self.model.eval()

        all_predictions = {target: [] for target in self.loss_weights.keys()}
        all_features = []
        all_sectors = []

        with torch.no_grad():
            for batch in tqdm(data_loader, desc="Predicting"):
                features = batch['features'].to(self.device)
                sectors = batch['sectors'].to(self.device)

                # 预测
                predictions = self.model(features, sectors)

                # 收集预测
                for target_name in self.loss_weights.keys():
                    if target_name in predictions:
                        all_predictions[target_name].append(predictions[target_name].cpu().numpy())

                # 收集特征和行业
                all_features.append(features.cpu().numpy())
                all_sectors.append(sectors.cpu().numpy())

        # 合并结果
        for target_name in all_predictions:
            if all_predictions[target_name]:
                all_predictions[target_name] = np.concatenate(all_predictions[target_name], axis=0)

        all_features = np.concatenate(all_features, axis=0) if all_features else None
        all_sectors = np.concatenate(all_sectors, axis=0) if all_sectors else None

        return {
            'predictions': all_predictions,
            'features': all_features,
            'sectors': all_sectors
        }

    def save_checkpoint(self, filepath: str, epoch: int, val_loss: float):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'val_loss': val_loss,
            'history': self.history,
            'config': self.config,
            'loss_weights': self.loss_weights
        }

        torch.save(checkpoint, filepath)
        print(f"Predictor checkpoint saved to {filepath}")

    def load_checkpoint(self, filepath: str):
        """加载检查点"""
        checkpoint = torch.load(filepath, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.history = checkpoint.get('history', self.history)
        self.loss_weights = checkpoint.get('loss_weights', self.loss_weights)

        print(f"Predictor checkpoint loaded from {filepath}")
        return checkpoint['epoch'], checkpoint['val_loss']
