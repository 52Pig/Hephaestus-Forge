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

    def load_text_indices(self, path: str):
        """加载 text_indices_all.pkl 供训练时查表。"""
        import pickle
        if os.path.exists(path):
            with open(path, 'rb') as f:
                self.text_indices_lookup = pickle.load(f)
            print(f"Loaded text_indices: {len(self.text_indices_lookup)} samples from {path}")
        else:
            print(f"Text indices file not found: {path}, text features disabled")
            self.text_indices_lookup = None

    def initialize_models(self, num_numerical_features: int, num_sectors: int,
                           num_global_features: int = 0, text_vocab_sizes=None, text_bert_weights=None):
        """初始化模型"""
        feature_names = getattr(self.config.data, 'numerical_features', None)
        # 初始化预测器
        self.predictor = MultiTargetPredictor(
            config=self.config.model,
            num_numerical_features=num_numerical_features,
            num_sectors=num_sectors,
            num_global_features=num_global_features,
            feature_names=feature_names,
            text_vocab_sizes=text_vocab_sizes,
            text_bert_weights=text_bert_weights,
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
            weight_decay=self.config.training.weight_decay,
            eps=1e-8  # 添加eps防止除零
        )

        self.portfolio_optimizer = optim.AdamW(  # 改用AdamW
            self.portfolio.parameters(),
            lr=float(self.config.ppo.learning_rate),  # 使用PPO配置中的学习率
            weight_decay=1e-5,
            eps=1e-8
        )

        # 初始化PPO训练器（使用更保守的参数）
        ppo_config = {
            'learning_rate': float(self.config.ppo.learning_rate),
            'gamma': self.config.ppo.gamma,
            'gae_lambda': self.config.ppo.gae_lambda,
            'ppo_epochs': self.config.ppo.ppo_epochs,  # 使用配置中的值
            'clip_epsilon': self.config.ppo.clip_epsilon,  # 使用配置中的值
            'entropy_coef': self.config.ppo.entropy_coef,
            'value_coef': self.config.ppo.value_coef,
            'value_clip': self.config.ppo.value_clip,
            'batch_size': self.config.ppo.batch_size,
            'mini_batch_size': self.config.ppo.mini_batch_size,
            'max_grad_norm': self.config.ppo.max_grad_norm,  # 使用配置中的值
            'buffer_size': self.config.ppo.buffer_size,
            'buffer_keep_size': self.config.ppo.buffer_keep_size,
            'use_adaptive_clip': self.config.ppo.use_adaptive_clip,
            'reward_weights': self.config.ppo.reward_weights
        }

        self.ppo_trainer = PPOTrainer(self.portfolio, ppo_config)
        print(f"PPO训练器初始化完成")
        print(f"  学习率: {self.config.ppo.learning_rate}")
        print(f"  梯度裁剪阈值: {self.config.ppo.max_grad_norm}")
        print(f"  裁剪范围: {self.config.ppo.clip_epsilon}")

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
        from src.recall.models.multi_target.multi_target_predictor import collate_text_indices
        self.predictor.train()

        total_loss = 0.0
        epoch_losses = {}
        text_lookup = getattr(self, 'text_indices_lookup', None)

        progress_bar = tqdm(train_loader, desc="Training Predictor", leave=False)

        for batch_idx, batch in enumerate(progress_bar):
            # 准备数据
            features = batch['features'].to(self.device)
            sectors = batch['sectors'].to(self.device)

            # 准备目标
            targets = {}
            for i, target_name in enumerate(self.config.data.target_columns):
                targets[target_name] = batch['targets'][:, i].to(self.device)

            # 文本索引
            batch_text_indices = None
            if text_lookup is not None:
                dates = batch.get('date', [''] * len(features))
                codes = batch.get('stock_code', [''] * len(features))
                ti_list = [text_lookup.get((str(d), str(c)), {}) for d, c in zip(dates, codes)]
                batch_text_indices = collate_text_indices(ti_list)
                if batch_text_indices:
                    batch_text_indices = {k: v.to(self.device) for k, v in batch_text_indices.items()}

            # 前向传播
            predictions = self.predictor(features, sectors, text_indices=batch_text_indices)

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
        构建PPO状态（基于实际预测输出）

        Args:
            predictions: 预测值字典，每个值的形状为 [batch_size, 1]
            features: 原始特征 [batch_size, 12]
            top_n: 选择股票数量

        Returns:
            状态张量 [1, state_dim] 其中 state_dim = 7*top_n + 5
        """
        batch_size = features.shape[0]

        # 1. 计算每个样本的综合评分
        scores = self._compute_composite_score_for_batch(predictions)  # [batch_size]

        # 2. 选择top_n个股票
        if batch_size >= top_n:
            top_indices = torch.topk(scores, top_n).indices  # [top_n]
        else:
            # 如果样本数不足，重复使用已有的
            top_indices = torch.arange(batch_size).repeat(top_n // batch_size + 1)[:top_n]

        # 3. 构建状态向量
        state_features = []

        # 3.1 添加top_n个股票的7个预测指标
        for i in range(top_n):
            idx = top_indices[i % len(top_indices)]  # 确保索引有效

            # 收集这个股票的7个预测值（每个都是标量）
            for target_name in self._get_target_columns():
                if target_name in predictions:
                    # predictions[target_name] 的形状是 [batch_size, 1]
                    pred_value = predictions[target_name][idx, 0]  # 取标量值
                    state_features.append(pred_value.unsqueeze(0))  # 转为 [1] 形状

        # 3.2 添加市场状态（使用第一个股票的特征前5个）
        if len(top_indices) > 0:
            first_idx = top_indices[0]
            market_state = features[first_idx, :5]  # [5]
            # 将5个市场特征逐个添加
            for j in range(5):
                state_features.append(market_state[j].unsqueeze(0))
        else:
            # 如果没有选中股票，添加5个零
            for j in range(5):
                state_features.append(torch.tensor(0.0, device=features.device).unsqueeze(0))

        # 4. 拼接所有特征
        # 确保所有特征都是1维的 [1] 形状
        processed_features = [f if f.dim() == 1 and f.shape[0] == 1 else f.unsqueeze(0)
                              for f in state_features]

        state_vector = torch.cat(processed_features, dim=0)  # [state_dim]

        # 5. 检查维度并添加batch维度
        expected_dim = 7 * top_n + 5
        if state_vector.shape[0] != expected_dim:
            # 维度不匹配，创建正确维度的状态
            print(f"警告: 状态维度 {state_vector.shape[0]} != 预期 {expected_dim}")
            # 使用随机状态避免错误
            state_vector = torch.randn(expected_dim, device=features.device)

        # 添加batch维度: [1, state_dim]
        state = state_vector.unsqueeze(0)

        return state

    def _compute_composite_score_for_batch(self, predictions: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        计算批量综合评分（正确处理 [batch_size, 1] 形状）

        Args:
            predictions: 预测值字典，每个值的形状为 [batch_size, 1]

        Returns:
            综合评分张量 [batch_size]
        """
        batch_size = next(iter(predictions.values())).shape[0]
        scores = torch.zeros(batch_size, device=self.device)

        # 获取权重
        weights = self._get_market_weights()

        # 计算每个股票的评分
        for i in range(batch_size):
            score = 0.0

            for target_name, pred_tensor in predictions.items():
                # pred_tensor 形状为 [batch_size, 1]，取 [i, 0] 得到标量
                pred_value = pred_tensor[i, 0]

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

    def collect_ppo_experience_improved(self, train_loader: DataLoader) -> Dict[str, Any]:
        """
        改进的经验收集函数
        """
        self.predictor.eval()
        self.portfolio.eval()

        collected_stats = {
            'num_experiences': 0,
            'avg_reward': 0.0,
            'avg_portfolio_return': 0.0,
            'avg_sharpe': 0.0,
            'avg_drawdown': 0.0
        }

        total_reward = 0.0
        total_portfolio_return = 0.0
        total_sharpe = 0.0
        total_drawdown = 0.0

        # 收集多个批次构建轨迹
        trajectory_length = self.config.ppo.episode_length
        max_batches_to_collect = 50
        top_n = self.config.ppo.top_n

        # 存储轨迹数据
        portfolio_returns_list = []
        market_returns_list = []
        positions_list = []

        batch_count = 0
        for batch_idx, batch in enumerate(train_loader):
            if batch_idx >= max_batches_to_collect:
                break

            features = batch['features'].to(self.device)
            sectors = batch['sectors'].to(self.device)

            with torch.no_grad():
                # 获取预测
                predictions = self.predictor(features, sectors)

                # 构建状态
                state = self._build_ppo_state(predictions, features, top_n)

                # 使用PPO策略选择动作
                try:
                    actions, log_probs, values = self.portfolio.act(state)

                    # 计算当前批次的组合收益
                    scores = self._compute_composite_score_for_batch(predictions)

                    if len(scores) >= top_n:
                        top_indices = torch.topk(scores, top_n).indices

                        # 获取选中股票的收益预测
                        if 'next_day_log_return' in predictions:
                            selected_returns = predictions['next_day_log_return'][top_indices, 0]

                            # 计算组合收益（使用动作作为权重）
                            portfolio_return = torch.sum(actions[0] * selected_returns).item()

                            # 收集轨迹数据
                            portfolio_returns_list.append(portfolio_return)

                            # 计算市场收益（使用所有股票平均）
                            market_return = predictions['next_day_log_return'].mean().item()
                            market_returns_list.append(market_return)

                            # 存储仓位
                            positions_list.append(actions[0].detach().cpu())

                            batch_count += 1

                            # 当收集到足够数据时计算奖励
                            if batch_count >= trajectory_length:
                                # 转换为张量
                                portfolio_returns_tensor = torch.tensor(
                                    portfolio_returns_list[-trajectory_length:],
                                    device=self.device
                                ).unsqueeze(0)  # [1, T]

                                market_returns_tensor = torch.tensor(
                                    market_returns_list[-trajectory_length:],
                                    device=self.device
                                ).unsqueeze(0)

                                positions_tensor = torch.stack(
                                    positions_list[-trajectory_length:]
                                ).unsqueeze(0).to(self.device)  # [1, T, action_dim]

                                # 计算奖励
                                reward_components = self.compute_reward_improved(
                                    portfolio_returns_tensor,
                                    market_returns_tensor,
                                    positions_tensor,
                                    trajectory_length
                                )

                                reward = reward_components['total_reward'].item()

                                # 存储经验
                                state_to_store = state.squeeze(0).detach().cpu()
                                action_to_store = actions.squeeze(0).detach().cpu()

                                self.ppo_trainer.store_experience(
                                    state=state_to_store,
                                    action=action_to_store,
                                    reward=float(reward),
                                    next_state=None,
                                    done=False,
                                    log_prob=log_probs.detach().cpu()[0],
                                    value=values.detach().cpu()[0]
                                )

                                collected_stats['num_experiences'] += 1
                                total_reward += reward
                                total_portfolio_return += portfolio_return
                                total_sharpe += reward_components['sharpe_ratio'].item()
                                total_drawdown += reward_components['max_drawdown'].item()

                                print(f"收集经验: reward={reward:.4f}, "
                                      f"portfolio_return={portfolio_return:.4f}, "
                                      f"sharpe={reward_components['sharpe_ratio'].item():.4f}")

                except Exception as e:
                    print(f"收集经验失败: {e}")
                    continue

        # 计算统计
        if collected_stats['num_experiences'] > 0:
            collected_stats['avg_reward'] = total_reward / collected_stats['num_experiences']
            collected_stats['avg_portfolio_return'] = total_portfolio_return / collected_stats['num_experiences']
            collected_stats['avg_sharpe'] = total_sharpe / collected_stats['num_experiences']
            collected_stats['avg_drawdown'] = total_drawdown / collected_stats['num_experiences']

        self.predictor.train()
        self.portfolio.train()

        return collected_stats

    def compute_reward_improved(self, portfolio_returns: torch.Tensor, market_returns: torch.Tensor,
                                positions: torch.Tensor, episode_length: int = 20) -> Dict[str, torch.Tensor]:
        """
        改进的奖励计算函数

        Args:
            portfolio_returns: 投资组合收益率 [B, T]
            market_returns: 市场收益率 [B, T]
            positions: 仓位权重 [B, T, action_dim]
            episode_length: 轨迹长度

        Returns:
            包含各种奖励的字典
        """
        batch_size, time_steps = portfolio_returns.shape

        # 1. 超额收益（相对于市场）
        excess_returns = portfolio_returns - market_returns

        # 2. 计算夏普比率（在整个轨迹上）
        # 使用滑动窗口计算夏普
        sharpe_ratios = []
        for t in range(episode_length, time_steps):
            window_returns = portfolio_returns[:, t - episode_length:t]
            window_mean = window_returns.mean(dim=1)
            window_std = window_returns.std(dim=1) + 1e-8
            sharpe = window_mean / window_std * np.sqrt(252)  # 年化夏普
            sharpe_ratios.append(sharpe)

        if sharpe_ratios:
            sharpe_reward = torch.stack(sharpe_ratios, dim=1).mean(dim=1)
        else:
            sharpe_reward = torch.zeros(batch_size, device=portfolio_returns.device)

        # 3. 计算最大回撤（在整个轨迹上）
        max_drawdowns = []
        for b in range(batch_size):
            cumulative_returns = torch.cumprod(1 + portfolio_returns[b], dim=0)
            running_max = torch.cummax(cumulative_returns, dim=0)[0]
            drawdown = (running_max - cumulative_returns) / running_max
            max_drawdowns.append(drawdown.max())

        max_drawdown = torch.stack(max_drawdowns)

        # 4. 计算卡玛比率（Calmar Ratio）
        calmar_ratio = sharpe_reward / (max_drawdown + 1e-8)

        # 5. 计算分散度（赫芬达尔指数）
        herfindahl = torch.sum(positions ** 2, dim=-1)  # [B, T]
        diversity = 1.0 / (herfindahl.mean(dim=1) + 1e-8)  # [B]

        # 6. 计算换手率
        if not hasattr(self, 'prev_positions'):
            self.prev_positions = torch.zeros_like(positions[:, 0])

        turnover = []
        for t in range(time_steps):
            current_pos = positions[:, t]
            turn = torch.sum(torch.abs(current_pos - self.prev_positions), dim=-1)
            turnover.append(turn)
            self.prev_positions = current_pos.detach().clone()

        avg_turnover = torch.stack(turnover, dim=1).mean(dim=1)

        # 7. 计算信息比率
        tracking_error = torch.std(excess_returns, dim=1) + 1e-8
        information_ratio = excess_returns.mean(dim=1) / tracking_error

        # 8. 计算下行风险调整收益（Sortino Ratio）
        negative_returns = torch.where(portfolio_returns < 0, portfolio_returns, 0)
        downside_std = torch.std(negative_returns, dim=1) + 1e-8
        sortino_ratio = portfolio_returns.mean(dim=1) / downside_std * np.sqrt(252)

        # 9. 计算滚动收益（momentum）
        momentum_window = 5
        if time_steps > momentum_window:
            recent_returns = portfolio_returns[:, -momentum_window:].mean(dim=1)
            past_returns = portfolio_returns[:, :-momentum_window].mean(dim=1)
            momentum = recent_returns - past_returns
        else:
            momentum = torch.zeros(batch_size, device=portfolio_returns.device)

        # 10. 计算一致性奖励（收益的稳定性）
        return_consistency = 1.0 / (torch.std(portfolio_returns, dim=1) + 1e-8)

        # 使用配置中的权重
        try:
            # 尝试从 PPO 配置中获取奖励权重
            reward_weights = self.config.ppo.reward_weights
        except AttributeError:
            # 如果不存在，使用默认值
            reward_weights = {
                'excess_return': 3.0,  # 超额收益
                'sharpe': 2.0,  # 夏普比率
                'drawdown': -1.5,  # 最大回撤惩罚
                'diversity': 0.1,  # 分散度奖励
                'turnover': -0.05,  # 换手率惩罚（降低）
                'information_ratio': 1.5,  # 信息比率
                'sortino': 1.0,  # 索提诺比率
                'momentum': 0.5,  # 动量
                'consistency': 0.3  # 稳定性
            }
            print(f"警告: 使用默认奖励权重")

        # 计算总奖励
        total_reward = (
                reward_weights.get('excess_return', 1.0) * excess_returns.mean(dim=1) +
                reward_weights.get('sharpe', 0.5) * sharpe_reward +
                reward_weights.get('drawdown', -2.0) * max_drawdown +
                reward_weights.get('diversity', 0.1) * diversity +
                reward_weights.get('turnover', -0.1) * avg_turnover +
                reward_weights.get('information_ratio', 1.0) * information_ratio +
                reward_weights.get('sortino', 0.5) * sortino_ratio +
                reward_weights.get('momentum', 0.3) * momentum +
                reward_weights.get('consistency', 0.2) * return_consistency
        )

        # 添加奖励裁剪（防止极端值）
        total_reward = torch.clamp(total_reward, -3.0, 5.0)

        # 返回详细的奖励分解
        reward_components = {
            'total_reward': total_reward,
            'excess_return': excess_returns.mean(dim=1),
            'sharpe_ratio': sharpe_reward,
            'max_drawdown': max_drawdown,
            'diversity': diversity,
            'turnover': avg_turnover,
            'information_ratio': information_ratio,
            'sortino_ratio': sortino_ratio,
            'momentum': momentum,
            'consistency': return_consistency
        }

        return reward_components

    def collect_ppo_experience(self, train_loader: DataLoader) -> Dict[str, Any]:
        """
        收集PPO训练经验（改进的奖励计算）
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

        # 只收集几个批次
        max_batches_to_collect = 50
        top_n = self.config.ppo.top_n

        for batch_idx, batch in enumerate(train_loader):
            if batch_idx >= max_batches_to_collect:
                break

            features = batch['features'].to(self.device)
            sectors = batch['sectors'].to(self.device)

            with torch.no_grad():
                # 获取预测
                predictions = self.predictor(features, sectors)

                # 构建状态
                state = self._build_ppo_state(predictions, features, top_n)

                # 检查状态维度
                expected_dim = 7 * top_n + 5
                if state.shape[1] != expected_dim:
                    print(f"  警告: 状态维度 {state.shape[1]} != 预期 {expected_dim}")
                    continue

                # 使用PPO策略选择动作
                try:
                    actions, log_probs, values = self.portfolio.act(state)

                    # 计算奖励（改进版）
                    scores = self._compute_composite_score_for_batch(predictions)

                    if len(scores) >= top_n:
                        top_indices = torch.topk(scores, top_n).indices

                        # 获取选中股票的预测收益
                        if 'next_day_log_return' in predictions:
                            selected_returns = predictions['next_day_log_return'][top_indices, 0]

                            # 计算组合收益
                            portfolio_return = torch.sum(actions[0] * selected_returns).item()

                            # 添加风险调整
                            if 'max_drawdown' in predictions:
                                avg_drawdown = predictions['max_drawdown'][top_indices, 0].mean().item()
                                # 回撤越大，惩罚越大
                                risk_penalty = -2.0 * avg_drawdown
                            else:
                                risk_penalty = 0.0

                            # 添加多样化奖励
                            # 计算仓位分布的熵（多样化）
                            position_entropy = -torch.sum(actions[0] * torch.log(actions[0] + 1e-8))
                            diversity_bonus = 0.1 * position_entropy.item()

                            # 计算换手率惩罚（如果有之前仓位）
                            if not hasattr(self, 'prev_actions'):
                                turnover_penalty = 0.0
                                self.prev_actions = actions.detach()
                            else:
                                turnover = torch.sum(torch.abs(actions - self.prev_actions)).item()
                                turnover_penalty = -0.05 * turnover
                                self.prev_actions = actions.detach()

                            # 综合奖励计算
                            base_reward = portfolio_return * 2.0  # 降低缩放因子
                            reward = base_reward + risk_penalty + diversity_bonus + turnover_penalty

                            # 添加基线调整（确保有负奖励）
                            baseline_adjustment = -0.2  # 鼓励超越基线
                            reward = reward + baseline_adjustment

                            total_portfolio_return += portfolio_return
                        else:
                            reward = -0.1  # 中性偏负的奖励
                    else:
                        reward = -0.1  # 样本不足的惩罚

                    # 存储经验
                    state_to_store = state.squeeze(0).detach().cpu()
                    action_to_store = actions.squeeze(0).detach().cpu()

                    # 处理log_prob和value
                    log_prob_to_store = log_probs.detach().cpu()
                    if log_prob_to_store.dim() > 0:
                        log_prob_to_store = log_prob_to_store[0]

                    value_to_store = values.detach().cpu()
                    if value_to_store.dim() > 0:
                        value_to_store = value_to_store[0]

                    # 存储经验
                    self.ppo_trainer.store_experience(
                        state=state_to_store,
                        action=action_to_store,
                        reward=float(reward),
                        next_state=None,
                        done=False,
                        log_prob=log_prob_to_store,
                        value=value_to_store
                    )

                    collected_stats['num_experiences'] += 1
                    total_reward += reward

                except Exception as e:
                    print(f"  收集经验失败: {e}")
                    continue

        # 计算统计
        if collected_stats['num_experiences'] > 0:
            collected_stats['avg_reward'] = total_reward / collected_stats['num_experiences']
            collected_stats['avg_portfolio_return'] = total_portfolio_return / collected_stats['num_experiences']

        self.predictor.train()
        self.portfolio.train()

        print(f"\n总共收集了 {collected_stats['num_experiences']} 条PPO经验")
        return collected_stats

    def train_ppo_with_experience(self) -> Dict[str, float]:
        """
        使用收集的经验训练PPO

        Returns:
            PPO训练损失字典
        """
        # 检查缓冲区大小
        buffer_size = len(self.ppo_trainer.buffer)
        # 降低最小缓冲区要求，让PPO能更快开始训练
        min_buffer_size = 32  # 降低到10，这样第2个epoch就可以开始训练
        # min_buffer_size = max(32, self.config.ppo.batch_size if hasattr(self.config.ppo, 'batch_size') else 64)

        if buffer_size < min_buffer_size:
            print(f"  PPO训练跳过，缓冲区不足: {buffer_size} < {min_buffer_size}")
            return {
                'ppo_loss': 0.0,
                'value_loss': 0.0,
                'policy_loss': 0.0,
                'entropy': 0.0,
                'num_experiences': buffer_size,
                'buffer_size': buffer_size,
                'skipped': True
            }
        print(f"  开始PPO训练，缓冲区大小: {buffer_size}")

        # 训练前检查梯度统计
        print(f"  当前学习率: {self.portfolio_optimizer.param_groups[0]['lr']:.6f}")

        # 训练PPO
        stats = self.ppo_trainer.train_step()

        # 如果stats为空，返回默认值
        if not stats:
            print(f"  PPO训练未返回统计信息")
            return {
                'ppo_loss': 0.0,
                'value_loss': 0.0,
                'policy_loss': 0.0,
                'entropy': 0.0,
                'num_experiences': buffer_size,
                'buffer_size': buffer_size,
                'skipped': False,
                'trained': False
            }

        # 添加额外信息
        # 计算平均动作熵（衡量探索性）
        if 'entropy' in stats:
            avg_entropy = stats['entropy']
            print(f"  PPO训练完成，平均熵: {avg_entropy:.4f}")

            # 如果熵太低，调整熵系数
            if avg_entropy < 0.1 and self.config.ppo.entropy_coef < 0.05:
                print(f"  警告: 策略熵过低({avg_entropy:.4f})，考虑增加熵系数")

        # 详细监控
        if stats and not stats.get('skipped', True):
            print(f"  PPO训练完成")

            # 检查KL散度
            if 'approx_kl' in stats:
                kl_divergence = stats['approx_kl']
                print(f"  近似KL散度: {kl_divergence:.4f}")

                # 基于KL散度调整学习率
                if kl_divergence > 0.03:
                    print(f"  警告: KL散度过高({kl_divergence:.4f})，降低学习率")
                    for param_group in self.portfolio_optimizer.param_groups:
                        param_group['lr'] *= 0.8
                elif kl_divergence < 0.001:
                    print(f"  KL散度过低({kl_divergence:.4f})，考虑增加探索")
                    # 可以调整熵系数
            # 检查梯度统计
            if 'grad_norm_before' in stats:
                print(f"  梯度范数 - 前: {stats['grad_norm_before']:.4f}, 后: {stats['grad_norm_after']:.4f}")
                print(f"  是否裁剪: {stats.get('grad_clipped', False)}")

            # 检查损失
            if 'total_loss' in stats:
                print(f"  总损失: {stats['total_loss']:.6f}")

            # 检查优势统计
            if 'advantages_mean' in stats:
                print(f"  优势均值: {stats['advantages_mean']:.4f}, 标准差: {stats['advantages_std']:.4f}")

        stats['num_experiences'] = buffer_size
        stats['buffer_size'] = buffer_size
        stats['skipped'] = False
        stats['trained'] = True

        # 重命名键以保持一致性
        if 'total_loss' in stats and 'ppo_loss' not in stats:
            stats['ppo_loss'] = stats['total_loss']

        print(f"  PPO训练完成，损失: {stats.get('ppo_loss', 0.0):.6f}")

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
        # collection_stats = self.collect_ppo_experience(train_loader)
        collection_stats = self.collect_ppo_experience_improved(train_loader)

        print(f"收集了 {collection_stats['num_experiences']} 条PPO经验")

        # 阶段4: 训练PPO
        print("阶段4: 训练PPO...")
        ppo_losses = self.train_ppo_with_experience()

        # 打印PPO训练详情
        if ppo_losses.get('trained', False):
            print(f"PPO训练成功，总损失: {ppo_losses.get('ppo_loss', 0.0):.6f}")
        elif ppo_losses.get('skipped', True):
            print(f"PPO训练跳过，缓冲区大小: {ppo_losses.get('buffer_size', 0)}")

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
                    'ppo/num_experiences': ppo_losses.get('num_experiences', 0),
                    'ppo/buffer_size': ppo_losses.get('buffer_size', 0)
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
        # 先测试维度匹配
        self.test_ppo_dimensionality()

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
                # 检查avg_reward是否存在
                if 'avg_reward' in results['collection_stats']:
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
            'config': self.config,
            'num_numerical_features': self.predictor.num_numerical_features,
            'num_sectors': self.predictor.num_sectors,
            'num_global_features': self.predictor.num_global_features,
            'feature_names': self.predictor.feature_names,
            'group_indices': self.predictor.group_indices,
            'model_format_version': 2,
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

    def test_ppo_dimensionality(self):
        """测试PPO维度匹配"""
        print("\n=== 测试PPO维度 ===")

        # 创建测试数据
        top_n = self.config.ppo.top_n
        expected_state_dim = 7 * top_n + 5

        print(f"top_n: {top_n}")
        print(f"预期状态维度: {expected_state_dim}")
        print(f"PPO模型实际状态维度: {self.portfolio.state_dim}")
        print(f"PPO模型动作维度: {self.portfolio.action_dim}")

        # 测试状态构建
        test_batch_size = 32
        test_features = torch.randn(test_batch_size, 12, device=self.device)
        test_sectors = torch.randint(0, 821, (test_batch_size, 12), device=self.device)

        with torch.no_grad():
            test_predictions = self.predictor(test_features, test_sectors)
            test_state = self._build_ppo_state(test_predictions, test_features, top_n)

            print(f"构建的状态维度: {test_state.shape}")
            print(f"状态是否匹配: {test_state.shape[1] == expected_state_dim}")

            if test_state.shape[1] == expected_state_dim:
                # 测试PPO前向传播
                try:
                    actions, log_probs, values = self.portfolio.act(test_state)
                    print(f"PPO前向传播成功!")
                    print(f"  动作形状: {actions.shape}")
                    print(f"  对数概率形状: {log_probs.shape}")
                    print(f"  价值形状: {values.shape}")
                except Exception as e:
                    print(f"PPO前向传播失败: {e}")
