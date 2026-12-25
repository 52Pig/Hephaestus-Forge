# coding=utf8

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
from src.training.ppo_trainer2 import PPOTrainer  # 导入PPO训练器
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
        self.ppo_trainer = None  # PPO训练器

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
        state_dim = 7 * self.config.ppo.top_n + 5  # 7个预测指标 * top_n + 市场状态
        print(f"PPO状态维度计算: 7个指标 * {self.config.ppo.top_n} + 5个市场状态 = {state_dim}")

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

        # 初始化PPO训练器
        ppo_config = {
            'learning_rate': self.config.training.learning_rate * 0.1,
            'gamma': self.config.ppo.gamma,
            'gae_lambda': self.config.ppo.gae_lambda,
            'ppo_epochs': self.config.ppo.ppo_epochs,
            'clip_epsilon': self.config.ppo.ppo_clip_epsilon,
            'entropy_coef': self.config.ppo.entropy_coef,
            'value_coef': self.config.ppo.value_coef,
            'batch_size': 64,
            'mini_batch_size': 32,
            'max_grad_norm': self.config.training.grad_clip,
            'reward_weights': {
                'return': 1.0,
                'sharpe': 0.5,
                'drawdown': -2.0,
                'diversity': 0.1,
                'turnover': -0.1
            }
        }

        self.ppo_trainer = PPOTrainer(self.portfolio, ppo_config)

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

    def _get_target_columns(self):
        """获取目标列列表（确保顺序一致）"""
        return [
            'intraday_buy_timing',
            'next_day_log_return',
            'mid_long_log_return',
            'max_drawdown',
            'sector_strength',
            'excess_log_return_over_sectors',
            'market_positive_log_return_ratio_2d'
        ]

    def _build_ppo_state(self, predictions: Dict[str, torch.Tensor],
                         features: torch.Tensor, top_n: int = 10) -> torch.Tensor:
        """
        构建PPO状态

        Args:
            predictions: 预测值字典
            features: 原始特征
            top_n: 选择股票数量

        Returns:
            状态张量
        """
        batch_size = features.shape[0]

        # 计算每个样本的综合评分
        scores = self._compute_composite_score_for_batch(predictions)

        # 选择top_n个样本
        if batch_size >= top_n:
            top_indices = torch.topk(scores, top_n).indices
        else:
            # 如果样本数不足，使用所有样本并填充
            top_indices = torch.arange(batch_size)
            # 这里需要处理维度不匹配问题，简化处理：只使用现有样本
            top_n = batch_size

        # 构建状态向量
        state_parts = []

        # 添加top_n个股票的预测特征
        for i in range(top_n):
            idx = top_indices[i] if i < len(top_indices) else top_indices[-1]

            # 获取这个股票的7个预测指标
            stock_features = []
            for target_name in self._get_target_columns():
                if target_name in predictions:
                    stock_features.append(predictions[target_name][idx].unsqueeze(0))

            # 合并这个股票的预测特征
            if stock_features:
                stock_state = torch.cat(stock_features, dim=0)
                state_parts.append(stock_state)

        # 添加市场状态（使用特征的前5个）
        if len(top_indices) > 0:
            # 取第一个股票的特征作为市场状态
            market_state = features[top_indices[0], :5].unsqueeze(0)
            state_parts.append(market_state)
        else:
            # 如果没有选中股票，使用零向量
            market_state = torch.zeros(5, device=features.device).unsqueeze(0)
            state_parts.append(market_state)

        # 合并所有部分
        if state_parts:
            state = torch.cat(state_parts, dim=0)

            # 转置到正确的形状 [1, state_dim]
            expected_dim = 7 * top_n + 5
            if state.shape[0] == expected_dim:
                state = state.unsqueeze(0)  # 添加batch维度
            else:
                # 如果维度不对，调整大小
                print(f"警告: 状态维度 {state.shape} 不等于预期 {expected_dim}")
                # 使用零填充或截断
                if state.numel() < expected_dim:
                    padding = torch.zeros(expected_dim - state.numel(), device=state.device)
                    state = torch.cat([state.flatten(), padding])
                else:
                    state = state.flatten()[:expected_dim]
                state = state.unsqueeze(0)
        else:
            # 创建零状态
            state = torch.zeros(1, 7 * top_n + 5, device=features.device)

        return state

    def _compute_composite_score_for_batch(self, predictions: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        计算批量综合评分（包含7个目标）

        Args:
            predictions: 预测值字典

        Returns:
            综合评分张量
        """
        batch_size = next(iter(predictions.values())).shape[0]
        scores = torch.zeros(batch_size, device=self.device)

        # 获取权重
        weights = self._get_market_weights()

        # 计算每个股票的评分
        for i in range(batch_size):
            score = 0.0

            for target_name, pred_tensor in predictions.items():
                pred_value = pred_tensor[i]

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
                    score += weights['market_positive'] * pred_value

            scores[i] = score

        return scores

    def _get_market_weights(self) -> Dict[str, float]:
        """
        根据市场环境获取权重（更新为7个目标）
        """
        return {
            'intraday': 0.15,  # intraday_buy_timing
            'short_term': 0.15,  # next_day_log_return
            'mid_term': 0.15,  # mid_long_log_return
            'risk': 0.15,  # max_drawdown
            'sector': 0.15,  # sector_strength
            'excess': 0.15,  # excess_log_return_over_sectors
            'market_positive': 0.10  # market_positive_log_return_ratio_2d
        }

    def collect_ppo_experience(self, train_loader: DataLoader) -> Dict[str, Any]:
        """
        收集PPO训练经验

        Args:
            train_loader: 训练数据加载器

        Returns:
            收集的统计数据
        """
        self.predictor.eval()
        self.portfolio.eval()

        collected_stats = {
            'num_experiences': 0,
            'avg_reward': 0.0,
            'avg_portfolio_return': 0.0
        }

        total_reward = 0.0
        total_portfolio_return = 0.0
        num_batches = 0

        # 只收集几个批次的数据，避免缓冲区过大
        max_batches_to_collect = 10

        for batch_idx, batch in enumerate(train_loader):
            if batch_idx >= max_batches_to_collect:
                break

            features = batch['features'].to(self.device)
            sectors = batch['sectors'].to(self.device)

            # 获取预测
            with torch.no_grad():
                predictions = self.predictor(features, sectors)

                # 构建状态
                batch_size = features.shape[0]
                states = []

                # 为每个样本构建状态
                for i in range(batch_size):
                    state_parts = []

                    # 添加预测结果
                    for target_name in self.config.data.target_columns:
                        if target_name in predictions:
                            state_parts.append(predictions[target_name][i].unsqueeze(0))

                    # 添加市场状态（使用特征的前5个作为市场状态）
                    market_state = features[i, :5].unsqueeze(0)
                    state_parts.append(market_state)

                    # 拼接状态
                    if state_parts:
                        state = torch.cat(state_parts, dim=1)
                        states.append(state)

                if not states:
                    continue

                states = torch.cat(states, dim=0)

                # 使用PPO策略选择动作
                actions, log_probs, values = self.portfolio.act(states)

                # 计算奖励
                # 使用next_day_log_return作为基础收益
                if 'next_day_log_return' in predictions:
                    base_returns = predictions['next_day_log_return']

                    # 计算投资组合收益
                    portfolio_returns = torch.sum(actions * base_returns.unsqueeze(-1), dim=1)

                    # 计算奖励
                    rewards = self.ppo_trainer.compute_reward(
                        portfolio_returns,
                        market_return=0.001,  # 假设市场收益率为0.1%
                        max_drawdown=0.02,  # 假设最大回撤为2%
                        positions=actions
                    )

                    # 存储经验
                    for i in range(states.shape[0]):
                        self.ppo_trainer.store_experience(
                            state=states[i],
                            action=actions[i],
                            reward=rewards[i].item() if torch.is_tensor(rewards) else rewards[i],
                            next_state=None,  # 简化处理
                            done=False,
                            log_prob=log_probs[i] if log_probs.dim() > 0 else log_probs,
                            value=values[i] if values.dim() > 0 else values
                        )

                    # 更新统计
                    num_experiences = states.shape[0]
                    collected_stats['num_experiences'] += num_experiences
                    total_reward += rewards.sum().item() if torch.is_tensor(rewards) else sum(rewards)
                    total_portfolio_return += portfolio_returns.sum().item()
                    num_batches += 1

        if collected_stats['num_experiences'] > 0:
            collected_stats['avg_reward'] = total_reward / collected_stats['num_experiences']
            collected_stats['avg_portfolio_return'] = total_portfolio_return / collected_stats['num_experiences']

        self.predictor.train()
        self.portfolio.train()

        return collected_stats

    def train_ppo_with_experience(self) -> Dict[str, float]:
        """
        使用收集的经验训练PPO

        Returns:
            PPO训练损失字典
        """
        if len(self.ppo_trainer.buffer) < 32:  # 需要至少32条经验才开始训练
            return {
                'ppo_loss': 0.0,
                'value_loss': 0.0,
                'policy_loss': 0.0,
                'entropy': 0.0,
                'num_experiences': len(self.ppo_trainer.buffer)
            }

        # 训练PPO
        stats = self.ppo_trainer.train_step()

        # 如果stats为空，返回默认值
        if not stats:
            return {
                'ppo_loss': 0.0,
                'value_loss': 0.0,
                'policy_loss': 0.0,
                'entropy': 0.0,
                'num_experiences': len(self.ppo_trainer.buffer)
            }

        # 添加经验数量
        stats['num_experiences'] = len(self.ppo_trainer.buffer)

        return stats

    def train_epoch(self, train_loader: DataLoader, val_loader: DataLoader) -> Dict[str, Any]:
        """
        训练一个完整epoch

        Returns:
            训练结果字典
        """
        # 阶段1: 训练预测器
        print("阶段1: 训练预测器...")
        train_losses = self.train_predictor_epoch(train_loader)

        # 阶段2: 验证预测器
        print("阶段2: 验证预测器...")
        val_losses = self.validate_predictor(val_loader)

        # 阶段3: 收集PPO经验
        print("阶段3: 收集PPO经验...")
        collection_stats = self.collect_ppo_experience(train_loader)
        print(f"收集了 {collection_stats['num_experiences']} 条PPO经验")

        # 阶段4: 训练PPO
        print("阶段4: 训练PPO...")
        ppo_losses = self.train_ppo_with_experience()

        # 如果PPO训练了，打印详细信息
        if ppo_losses.get('num_experiences', 0) > 0:
            print(f"PPO训练: 使用 {ppo_losses['num_experiences']} 条经验")
            if 'ppo_loss' in ppo_losses and ppo_losses['ppo_loss'] > 0:
                print(f"PPO损失: {ppo_losses['ppo_loss']:.6f}")

        # 更新学习率
        if self.predictor_scheduler is not None:
            if isinstance(self.predictor_scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                self.predictor_scheduler.step(val_losses['total'])
            else:
                self.predictor_scheduler.step()

        if self.portfolio_scheduler is not None:
            if isinstance(self.portfolio_scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                ppo_loss_value = ppo_losses.get('ppo_loss', 0.0) or ppo_losses.get('total_loss', 0.0)
                self.portfolio_scheduler.step(ppo_loss_value)
            else:
                self.portfolio_scheduler.step()

        # 收集结果
        results = {
            'train_loss': train_losses,
            'val_loss': val_losses,
            'ppo_loss': ppo_losses,
            'collection_stats': collection_stats,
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

            # 记录PPO相关信息
            if ppo_losses:
                wandb.log({
                    'ppo/total_loss': ppo_losses.get('total_loss', 0.0),
                    'ppo/policy_loss': ppo_losses.get('policy_loss', 0.0),
                    'ppo/value_loss': ppo_losses.get('value_loss', 0.0),
                    'ppo/entropy': ppo_losses.get('entropy_loss', 0.0),
                    'ppo/num_experiences': ppo_losses.get('num_experiences', 0)
                })

            # 记录收集统计
            if collection_stats:
                wandb.log({
                    'collection/num_experiences': collection_stats['num_experiences'],
                    'collection/avg_reward': collection_stats['avg_reward'],
                    'collection/avg_portfolio_return': collection_stats['avg_portfolio_return']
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
            'collection_stats': [],
            'learning_rate': []
        }

        # 训练循环
        for epoch in range(num_epochs):
            print(f"\n{'=' * 60}")
            print(f"Epoch {self.current_epoch + 1}/{num_epochs}")
            print(f"{'=' * 60}")

            # 训练一个epoch
            results = self.train_epoch(train_loader, val_loader)

            # 记录历史
            history['train_loss'].append(results['train_loss'])
            history['val_loss'].append(results['val_loss'])
            history['ppo_loss'].append(results['ppo_loss'])
            history['collection_stats'].append(results['collection_stats'])
            history['learning_rate'].append(results['learning_rate'])

            # 打印进度
            print(f"\n训练结果:")
            print(f"  预测器训练损失: {results['train_loss']['total']:.6f}")
            print(f"  预测器验证损失: {results['val_loss']['total']:.6f}")
            print(f"  学习率: {results['learning_rate']:.6f}")

            # 打印PPO信息
            if results['ppo_loss'].get('num_experiences', 0) > 0:
                print(f"\n  PPO训练:")
                print(f"    使用经验数: {results['ppo_loss']['num_experiences']}")
                if 'total_loss' in results['ppo_loss']:
                    print(f"    总损失: {results['ppo_loss']['total_loss']:.6f}")
                if 'policy_loss' in results['ppo_loss']:
                    print(f"    策略损失: {results['ppo_loss']['policy_loss']:.6f}")
                if 'value_loss' in results['ppo_loss']:
                    print(f"    价值损失: {results['ppo_loss']['value_loss']:.6f}")

            # 打印收集统计
            if results['collection_stats']['num_experiences'] > 0:
                print(f"\n  经验收集:")
                print(f"    收集经验数: {results['collection_stats']['num_experiences']}")
                print(f"    平均奖励: {results['collection_stats']['avg_reward']:.6f}")

            # 早停检查
            if self.patience_counter >= self.config.training.early_stopping_patience:
                print(f"\n早停触发于第 {epoch + 1} 轮")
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
            print(f"保存最佳模型到 {best_path}")

        print(f"保存检查点到 {checkpoint_path}")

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

        print(f"从 {checkpoint_path} 加载检查点 (epoch {self.current_epoch})")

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
