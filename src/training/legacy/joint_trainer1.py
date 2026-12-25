#coding=utf8

"""
联合训练器 - 协调预测模型和仓位优化模型的联合训练
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import os
from tqdm import tqdm
import wandb
import json
from datetime import datetime
import torch.nn.functional as F
from config import Config
from src.recall.models.multi_target.multi_target_predictor import MultiTargetPredictor
from src.position_manage.models.portfolio.portfolio_optimizer import PPOPortfolioOptimizer
from src.data.data_loader import StockDataLoader
from utils.logger import Logger
from utils.metrics import TradingMetrics


class JointTrainer:
    """联合训练器"""

    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device(config.model.device)

        # 设置随机种子
        self._set_seed(config.model.seed)

        # 初始化日志
        self.logger = Logger(config.training.log_dir)

        # 初始化指标计算器
        self.metrics = TradingMetrics()

        # 初始化模型
        self.predictor = None
        self.portfolio = None

        # 初始化优化器
        self.predictor_optimizer = None
        self.portfolio_optimizer = None

        # 初始化学习率调度器
        self.predictor_scheduler = None
        self.portfolio_scheduler = None

        # 训练状态
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.patience_counter = 0

        # 经验缓冲区（用于PPO）
        self.buffer = {
            'states': [],
            'actions': [],
            'rewards': [],
            'dones': [],
            'log_probs': [],
            'values': []
        }

        # 初始化WandB（如果启用）
        if config.training.use_wandb:
            wandb.init(
                project=config.training.wandb_project,
                config=self._config_to_dict(config),
                name=f"joint_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )

    def _set_seed(self, seed: int):
        """设置随机种子"""
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def _config_to_dict(self, config: Config) -> Dict:
        """将配置转换为字典"""
        config_dict = {}

        for field_name in config.__dataclass_fields__:
            field_value = getattr(config, field_name)

            if hasattr(field_value, '__dataclass_fields__'):
                # 递归处理嵌套的dataclass
                config_dict[field_name] = self._config_to_dict(field_value)
            else:
                config_dict[field_name] = field_value

        return config_dict

    def initialize_models(self, num_numerical_features: int, num_sectors: int):
        """初始化模型"""
        # 初始化预测器
        self.predictor = MultiTargetPredictor(
            config=self.config.model,
            num_numerical_features=num_numerical_features,
            num_sectors=num_sectors
        ).to(self.device)

        # 初始化仓位优化器
        state_dim = 6 * self.config.ppo.top_n + 5  # 6个预测指标 * top_n + 市场状态
        self.portfolio = PPOPortfolioOptimizer(
            state_dim=state_dim,
            action_dim=self.config.ppo.top_n,
            config=self.config.model,
            ppo_config=self.config.ppo
        ).to(self.device)

        # 初始化优化器
        self.predictor_optimizer = optim.AdamW(
            self.predictor.parameters(),
            lr=self.config.training.learning_rate,
            weight_decay=self.config.training.weight_decay
        )

        self.portfolio_optimizer = optim.Adam(
            self.portfolio.parameters(),
            lr=self.config.training.learning_rate * 0.1  # 通常PPO使用较小的学习率
        )

        # 初始化学习率调度器
        if self.config.training.use_scheduler:
            self.predictor_scheduler = self._create_scheduler(
                self.predictor_optimizer,
                self.config.training.scheduler_type,
                self.config.training.scheduler_params
            )

            self.portfolio_scheduler = self._create_scheduler(
                self.portfolio_optimizer,
                'plateau',
                {'mode': 'min', 'patience': 5, 'factor': 0.5}
            )

    def _create_scheduler(self, optimizer, scheduler_type: str, scheduler_params: Dict):
        """创建学习率调度器"""
        if scheduler_type == 'cosine':
            return optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=scheduler_params.get('T_max', 100),
                eta_min=scheduler_params.get('eta_min', 1e-6)
            )
        elif scheduler_type == 'step':
            return optim.lr_scheduler.StepLR(
                optimizer,
                step_size=scheduler_params.get('step_size', 30),
                gamma=scheduler_params.get('gamma', 0.1)
            )
        elif scheduler_type == 'plateau':
            return optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode=scheduler_params.get('mode', 'min'),
                patience=scheduler_params.get('patience', 10),
                factor=scheduler_params.get('factor', 0.5),
                min_lr=1e-6
            )
        else:
            return None

    def train_predictor_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """
        训练预测器一个epoch

        Returns:
            训练损失字典
        """
        self.predictor.train()

        total_loss = 0.0
        epoch_losses = {}

        progress_bar = tqdm(train_loader, desc="Training Predictor", leave=False)

        for batch_idx, batch in enumerate(progress_bar):
            # 准备数据
            features = batch['features'].to(self.device)
            sectors = batch['sectors'].to(self.device)

            # 准备目标
            targets = {}
            for i, target_name in enumerate(self.config.data.target_columns):
                targets[target_name] = batch['targets'][:, i].to(self.device)

            # 前向传播
            predictions = self.predictor(features, sectors)

            # 计算损失
            loss, individual_losses = self.predictor.compute_loss(
                predictions, targets, self.config.model.loss_weights
            )

            # 反向传播
            self.predictor_optimizer.zero_grad()
            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(
                self.predictor.parameters(),
                self.config.training.grad_clip
            )

            self.predictor_optimizer.step()

            # 记录损失
            total_loss += loss.item()
            for key, val in individual_losses.items():
                if key not in epoch_losses:
                    epoch_losses[key] = 0.0
                epoch_losses[key] += val

            # 更新进度条
            progress_bar.set_postfix({
                'loss': loss.item(),
                'avg_loss': total_loss / (batch_idx + 1)
            })

        # 计算平均损失
        num_batches = len(train_loader)
        avg_total_loss = total_loss / num_batches
        avg_losses = {k: v / num_batches for k, v in epoch_losses.items()}
        avg_losses['total'] = avg_total_loss

        return avg_losses

    def validate_predictor(self, val_loader: DataLoader) -> Dict[str, float]:
        """
        验证预测器

        Returns:
            验证损失字典
        """
        self.predictor.eval()

        total_loss = 0.0
        val_losses = {}

        with torch.no_grad():
            for batch in val_loader:
                # 准备数据
                features = batch['features'].to(self.device)
                sectors = batch['sectors'].to(self.device)

                # 准备目标
                targets = {}
                for i, target_name in enumerate(self.config.data.target_columns):
                    targets[target_name] = batch['targets'][:, i].to(self.device)

                # 前向传播
                predictions = self.predictor(features, sectors)

                # 计算损失
                loss, individual_losses = self.predictor.compute_loss(
                    predictions, targets, self.config.model.loss_weights
                )

                # 记录损失
                total_loss += loss.item()
                for key, val in individual_losses.items():
                    if key not in val_losses:
                        val_losses[key] = 0.0
                    val_losses[key] += val

        # 计算平均损失
        num_batches = len(val_loader)
        avg_total_loss = total_loss / num_batches
        avg_losses = {k: v / num_batches for k, v in val_losses.items()}
        avg_losses['total'] = avg_total_loss

        return avg_losses

    def select_top_stocks(self, predictions_batch: Dict[str, torch.Tensor],
                          top_n: int = 10) -> Tuple[List[int], np.ndarray]:
        """
        选择评分最高的topN只股票

        Args:
            predictions_batch: 批量预测结果
            top_n: 选择股票数量

        Returns:
            top_indices: 选中的股票索引
            scores: 股票评分
        """
        # 计算综合评分
        scores = self._compute_composite_score(predictions_batch)

        # 选择top_n
        sorted_indices = np.argsort(scores)[-top_n:]  # 降序排列
        top_indices = sorted_indices.tolist()

        return top_indices, scores[top_indices]

    def _compute_composite_score(self, predictions: Dict[str, torch.Tensor]) -> np.ndarray:
        """
        计算综合评分

        Args:
            predictions: 预测值字典

        Returns:
            综合评分数组
        """
        batch_size = next(iter(predictions.values())).shape[0]
        scores = np.zeros(batch_size)

        # 获取市场环境权重
        weights = self._get_market_weights()

        # 计算每个股票的评分
        for i in range(batch_size):
            score = 0.0

            for target_name, pred_tensor in predictions.items():
                pred_value = pred_tensor[i].item()

                # 根据目标类型调整权重
                if target_name == 'intraday_buy_timing':
                    score += weights['intraday'] * pred_value
                elif target_name == 'next_day_log_return':
                    score += weights['short_term'] * pred_value
                elif target_name == 'mid_long_log_return':
                    score += weights['mid_term'] * pred_value
                elif target_name == 'max_drawdown':
                    score += weights['risk'] * (1 - pred_value)  # 回撤越小越好
                elif target_name == 'sector_strength':
                    score += weights['sector'] * pred_value
                elif target_name == 'excess_log_return_over_sectors':
                    score += weights['excess'] * pred_value
                elif target_name == 'market_positive_log_return_ratio_2d':
                    score += weights['excess'] * pred_value
            scores[i] = score

        return scores

    def _get_market_weights(self) -> Dict[str, float]:
        """
        根据市场环境获取权重

        Returns:
            权重字典
        """
        # 这里可以根据实际市场数据动态调整权重
        # 简化实现：返回固定权重

        return {
            'intraday': 0.20,
            'short_term': 0.20,
            'mid_term': 0.20,
            'risk': 0.20,
            'sector': 0.10,
            'excess': 0.10
        }

    def train_portfolio_with_ppo(self, batch_size: int = 64) -> Dict[str, float]:
        """
        使用PPO训练仓位优化器

        Args:
            batch_size: 批大小

        Returns:
            训练损失字典
        """
        if len(self.buffer['states']) < batch_size:
            return {'ppo_loss': 0.0, 'value_loss': 0.0, 'policy_loss': 0.0, 'entropy': 0.0}

        self.portfolio.train()

        # 准备数据
        states = torch.FloatTensor(np.array(self.buffer['states'])).to(self.device)
        actions = torch.FloatTensor(np.array(self.buffer['actions'])).to(self.device)
        rewards = torch.FloatTensor(np.array(self.buffer['rewards'])).to(self.device)
        dones = torch.FloatTensor(np.array(self.buffer['dones'])).to(self.device)
        old_log_probs = torch.FloatTensor(np.array(self.buffer['log_probs'])).to(self.device)
        old_values = torch.FloatTensor(np.array(self.buffer['values'])).to(self.device)

        # 计算GAE和returns
        advantages, returns = self._compute_gae(
            rewards, dones, old_values,
            self.config.ppo.gamma, self.config.ppo.gae_lambda
        )

        # PPO多次更新
        total_ppo_loss = 0.0
        total_value_loss = 0.0
        total_policy_loss = 0.0
        total_entropy = 0.0

        for epoch in range(self.config.ppo.ppo_epochs):
            # 随机打乱数据
            indices = torch.randperm(len(states))

            # 小批量训练
            for start_idx in range(0, len(states), batch_size):
                end_idx = min(start_idx + batch_size, len(states))
                batch_indices = indices[start_idx:end_idx]

                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]

                # 评估当前策略
                new_log_probs, entropy, new_values = self.portfolio.evaluate_actions(
                    batch_states, batch_actions
                )

                # 计算比率
                ratio = torch.exp(new_log_probs - batch_old_log_probs)

                # 替代损失
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(
                    ratio,
                    1 - self.config.ppo.ppo_clip_epsilon,
                    1 + self.config.ppo.ppo_clip_epsilon
                ) * batch_advantages

                # 策略损失
                policy_loss = -torch.min(surr1, surr2).mean()

                # 价值损失
                value_loss = F.mse_loss(new_values, batch_returns)

                # 熵奖励
                entropy_loss = -entropy.mean() * self.config.ppo.entropy_coef

                # 总损失
                ppo_loss = policy_loss + value_loss * self.config.ppo.value_coef + entropy_loss

                # 优化
                self.portfolio_optimizer.zero_grad()
                ppo_loss.backward()

                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(
                    self.portfolio.parameters(),
                    self.config.training.grad_clip
                )

                self.portfolio_optimizer.step()

                # 记录损失
                total_ppo_loss += ppo_loss.item()
                total_value_loss += value_loss.item()
                total_policy_loss += policy_loss.item()
                total_entropy += entropy.mean().item()

        # 清空缓冲区
        self.buffer = {k: [] for k in self.buffer.keys()}

        # 更新旧网络
        self.portfolio.update_old_networks()

        # 计算平均损失
        num_updates = self.config.ppo.ppo_epochs * (len(states) // batch_size + 1)

        return {
            'ppo_loss': total_ppo_loss / num_updates,
            'value_loss': total_value_loss / num_updates,
            'policy_loss': total_policy_loss / num_updates,
            'entropy': total_entropy / num_updates
        }

    def _compute_gae(self, rewards: torch.Tensor, dones: torch.Tensor,
                     values: torch.Tensor, gamma: float, gae_lambda: float) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算广义优势估计

        Args:
            rewards: 奖励
            dones: 是否结束
            values: 价值
            gamma: 折扣因子
            gae_lambda: GAE lambda

        Returns:
            advantages: 优势函数
            returns: 回报
        """
        advantages = torch.zeros_like(rewards)
        returns = torch.zeros_like(rewards)

        next_value = 0
        gae = 0

        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_non_terminal = 1.0 - dones[t]
                next_value = values[t]
            else:
                next_non_terminal = 1.0 - dones[t]
                next_value = values[t + 1]

            delta = rewards[t] + gamma * next_value * next_non_terminal - values[t]
            gae = delta + gamma * gae_lambda * next_non_terminal * gae
            advantages[t] = gae
            returns[t] = advantages[t] + values[t]

        # 标准化优势
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        return advantages, returns

    def train_epoch(self, train_loader: DataLoader, val_loader: DataLoader) -> Dict[str, Any]:
        """
        训练一个完整epoch

        Returns:
            训练结果字典
        """
        # 阶段1: 训练预测器
        train_losses = self.train_predictor_epoch(train_loader)

        # 阶段2: 验证预测器
        val_losses = self.validate_predictor(val_loader)

        # 阶段3: 使用预测器选择股票并训练PPO
        ppo_losses = self.train_portfolio_with_ppo()

        # 更新学习率
        if self.predictor_scheduler is not None:
            if isinstance(self.predictor_scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                self.predictor_scheduler.step(val_losses['total'])
            else:
                self.predictor_scheduler.step()

        if self.portfolio_scheduler is not None:
            if isinstance(self.portfolio_scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                self.portfolio_scheduler.step(ppo_losses.get('ppo_loss', 0.0))
            else:
                self.portfolio_scheduler.step()

        # 收集结果
        results = {
            'train_loss': train_losses,
            'val_loss': val_losses,
            'ppo_loss': ppo_losses,
            'learning_rate': self.predictor_optimizer.param_groups[0]['lr'],
            'epoch': self.current_epoch
        }

        # 记录到WandB
        if self.config.training.use_wandb:
            wandb.log({
                'train/total_loss': train_losses['total'],
                'val/total_loss': val_losses['total'],
                'train/learning_rate': results['learning_rate'],
                'epoch': self.current_epoch
            })

            # 记录各个目标的损失
            for target_name in self.config.data.target_columns:
                if target_name in train_losses:
                    wandb.log({
                        f'train/{target_name}_loss': train_losses[target_name],
                        f'val/{target_name}_loss': val_losses.get(target_name, 0.0)
                    })

        # 记录到本地日志
        self.logger.log_epoch(results['epoch'], results['train_loss']['total'], results['val_loss']['total'])

        # 检查是否是最佳模型
        if val_losses['total'] < self.best_val_loss - self.config.training.early_stopping_min_delta:
            self.best_val_loss = val_losses['total']
            self.patience_counter = 0

            # 保存最佳模型
            self.save_checkpoint(is_best=True)
        else:
            self.patience_counter += 1

        # 定期保存检查点
        if self.current_epoch % self.config.training.save_checkpoint_freq == 0:
            self.save_checkpoint(is_best=False)

        self.current_epoch += 1

        return results

    def train(self, train_loader: DataLoader, val_loader: DataLoader,
              num_epochs: int = None) -> Dict[str, List]:
        """
        主训练循环

        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            num_epochs: 训练轮数

        Returns:
            训练历史
        """
        num_epochs = num_epochs or self.config.training.num_epochs

        # 初始化历史记录
        history = {
            'train_loss': [],
            'val_loss': [],
            'ppo_loss': [],
            'learning_rate': []
        }

        # 训练循环
        for epoch in range(num_epochs):
            print(f"\nEpoch {self.current_epoch + 1}/{num_epochs}")

            # 训练一个epoch
            results = self.train_epoch(train_loader, val_loader)

            # 记录历史
            history['train_loss'].append(results['train_loss'])
            history['val_loss'].append(results['val_loss'])
            history['ppo_loss'].append(results['ppo_loss'])
            history['learning_rate'].append(results['learning_rate'])

            # 打印进度
            print(f"Train Loss: {results['train_loss']['total']:.4f}")
            print(f"Val Loss: {results['val_loss']['total']:.4f}")
            print(f"Learning Rate: {results['learning_rate']:.6f}")

            # 早停检查
            if self.patience_counter >= self.config.training.early_stopping_patience:
                print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                break

        # 保存最终模型
        self.save_checkpoint(is_best=False, filename='final_model.pth')

        # 关闭WandB
        if self.config.training.use_wandb:
            wandb.finish()

        return history

    def save_checkpoint(self, is_best: bool = False, filename: str = None):
        """保存检查点"""
        if filename is None:
            filename = f'checkpoint_epoch_{self.current_epoch}.pth'

        checkpoint_path = os.path.join(self.config.training.checkpoint_dir, filename)

        checkpoint = {
            'epoch': self.current_epoch,
            'predictor_state_dict': self.predictor.state_dict(),
            'portfolio_state_dict': self.portfolio.state_dict(),
            'predictor_optimizer_state_dict': self.predictor_optimizer.state_dict(),
            'portfolio_optimizer_state_dict': self.portfolio_optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }

        # 保存学习率调度器状态
        if self.predictor_scheduler is not None:
            checkpoint['predictor_scheduler_state_dict'] = self.predictor_scheduler.state_dict()

        if self.portfolio_scheduler is not None:
            checkpoint['portfolio_scheduler_state_dict'] = self.portfolio_scheduler.state_dict()

        torch.save(checkpoint, checkpoint_path)

        if is_best:
            best_path = os.path.join(self.config.training.checkpoint_dir, 'best_model.pth')
            torch.save(checkpoint, best_path)
            print(f"Saved best model to {best_path}")

        print(f"Saved checkpoint to {checkpoint_path}")

    def load_checkpoint(self, checkpoint_path: str):
        """加载检查点"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # 加载模型状态
        self.predictor.load_state_dict(checkpoint['predictor_state_dict'])
        self.portfolio.load_state_dict(checkpoint['portfolio_state_dict'])

        # 加载优化器状态
        self.predictor_optimizer.load_state_dict(checkpoint['predictor_optimizer_state_dict'])
        self.portfolio_optimizer.load_state_dict(checkpoint['portfolio_optimizer_state_dict'])

        # 加载学习率调度器状态
        if 'predictor_scheduler_state_dict' in checkpoint and self.predictor_scheduler is not None:
            self.predictor_scheduler.load_state_dict(checkpoint['predictor_scheduler_state_dict'])

        if 'portfolio_scheduler_state_dict' in checkpoint and self.portfolio_scheduler is not None:
            self.portfolio_scheduler.load_state_dict(checkpoint['portfolio_scheduler_state_dict'])

        # 加载训练状态
        self.current_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']

        print(f"Loaded checkpoint from {checkpoint_path} (epoch {self.current_epoch})")

    def evaluate(self, test_loader: DataLoader) -> Dict[str, Any]:
        """评估模型性能"""
        # 评估预测器
        self.predictor.eval()

        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Evaluating"):
                features = batch['features'].to(self.device)
                sectors = batch['sectors'].to(self.device)
                targets = batch['targets'].to(self.device)

                predictions = self.predictor(features, sectors)

                # 收集预测结果
                batch_predictions = {}
                for i, target_name in enumerate(self.config.data.target_columns):
                    batch_predictions[target_name] = predictions[target_name].cpu().numpy()

                all_predictions.append(batch_predictions)
                all_targets.append(targets.cpu().numpy())

        # 计算评估指标
        metrics = self.metrics.compute_prediction_metrics(all_predictions, all_targets)

        return metrics
