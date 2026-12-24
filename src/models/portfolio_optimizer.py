# coding=utf8

"""
仓位组合优化模型 - 使用PPO算法优化股票选择和仓位分配
D:\tool\pycharm_workspace\Hephaestus-Forge\models\portfolio_optimizer.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, Categorical, Beta
from typing import Dict, List, Tuple, Optional, Any
import numpy as np

from config.config import ModelConfig, PPOConfig


class ActorNetwork(nn.Module):
    """Actor网络 - 策略网络（改进的权重初始化）"""

    def __init__(self, state_dim: int, action_dim: int, hidden_dims: List[int],
                 dropout_rate: float = 0.2, use_layer_norm: bool = True):
        super().__init__()

        self.use_layer_norm = use_layer_norm

        # 构建网络层
        layers = []
        prev_dim = state_dim

        for i, hidden_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, hidden_dim))

            if use_layer_norm:
                layers.append(nn.LayerNorm(hidden_dim))

            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim

        # 共享特征提取
        self.shared_layers = nn.Sequential(*layers)

        # 均值网络
        self.mean_head = nn.Sequential(
            nn.Linear(prev_dim, action_dim),
            nn.Tanh()  # 输出在[-1, 1]之间
        )

        # 标准差网络（状态依赖）
        self.log_std_head = nn.Sequential(
            nn.Linear(prev_dim, action_dim),
            nn.Softplus()  # 确保正数
        )

        # 改进的权重初始化
        self._init_weights()

    def _init_weights(self):
        """改进的权重初始化"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                # 使用更小的初始化
                nn.init.xavier_uniform_(module.weight, gain=0.01)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播

        Returns:
            mean: 动作均值
            log_std: 对数标准差
        """
        features = self.shared_layers(state)

        mean = self.mean_head(features)
        log_std = self.log_std_head(features)

        # 限制标准差范围
        log_std = torch.clamp(log_std, min=-20, max=2)

        return mean, log_std


class CriticNetwork(nn.Module):
    """Critic网络 - 价值网络（改进的权重初始化）"""

    def __init__(self, state_dim: int, hidden_dims: List[int], dropout_rate: float = 0.2):
        super().__init__()

        layers = []
        prev_dim = state_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, 1))

        self.network = nn.Sequential(*layers)

        # 改进的权重初始化
        self._init_weights()

    def _init_weights(self):
        """改进的权重初始化"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                # 使用更小的初始化
                nn.init.xavier_uniform_(module.weight, gain=0.1)
                nn.init.zeros_(module.bias)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        return self.network(state)


class MarketEncoder(nn.Module):
    """市场环境编码器"""

    def __init__(self, input_dim: int = 10, hidden_dims: List[int] = [32, 16], output_dim: int = 5):
        super().__init__()

        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, output_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, market_features: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        return self.network(market_features)


class PPOPortfolioOptimizer(nn.Module):
    """PPO仓位组合优化器"""

    def __init__(self, state_dim: int, action_dim: int, config: ModelConfig, ppo_config: PPOConfig):
        """
        初始化

        Args:
            state_dim: 状态维度
            action_dim: 动作维度（股票数量）
            config: 模型配置
            ppo_config: PPO配置
        """
        super().__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config
        self.ppo_config = ppo_config

        # Actor网络
        self.actor = ActorNetwork(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dims=config.portfolio_hidden_dims,
            dropout_rate=config.portfolio_dropout_rate,
            use_layer_norm=config.portfolio_use_layer_norm
        )

        # Critic网络
        self.critic = CriticNetwork(
            state_dim=state_dim,
            hidden_dims=config.portfolio_hidden_dims,
            dropout_rate=config.portfolio_dropout_rate
        )

        # 市场编码器
        self.market_encoder = MarketEncoder()

        # 动作约束参数
        self.min_position = ppo_config.min_position
        self.max_position = ppo_config.max_position

        # 初始化旧网络（用于PPO）
        self.actor_old = ActorNetwork(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dims=config.portfolio_hidden_dims,
            dropout_rate=config.portfolio_dropout_rate,
            use_layer_norm=config.portfolio_use_layer_norm
        )
        self.actor_old.load_state_dict(self.actor.state_dict())

        self.critic_old = CriticNetwork(
            state_dim=state_dim,
            hidden_dims=config.portfolio_hidden_dims,
            dropout_rate=config.portfolio_dropout_rate
        )
        self.critic_old.load_state_dict(self.critic.state_dict())

        # 用于计算梯度的旧参数
        self.old_log_probs = None
        self.old_values = None
        self.old_states = None
        self.old_actions = None

    def forward(self, state: torch.Tensor, deterministic: bool = False) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            state: 状态
            deterministic: 是否确定性动作

        Returns:
            action: 动作
            log_prob: 对数概率
            value: 状态价值
        """
        # 获取动作分布参数
        # 获取动作分布参数
        mean, log_std = self.actor(state)
        std = torch.exp(log_std)

        # 限制标准差范围避免数值问题
        std = torch.clamp(std, min=1e-4, max=1.0)

        # 创建分布
        dist = Normal(mean, std)

        # 采样动作
        if deterministic:
            raw_action = mean
        else:
            raw_action = dist.rsample()  # 使用重参数化技巧

        # 计算对数概率（增加稳定性）
        log_prob = dist.log_prob(raw_action)

        # 检查并修复NaN值
        if torch.isnan(log_prob).any():
            print(f"    [PPOPortfolioOptimizer.forward] 警告: log_prob包含NaN")
            log_prob = torch.where(torch.isnan(log_prob),
                                   torch.zeros_like(log_prob) - 10.0,
                                   log_prob)

        log_prob = log_prob.sum(dim=-1, keepdim=True)

        # 应用动作约束
        action = self._constrain_action(raw_action)

        # 计算状态价值
        value = self.critic(state)

        # 检查并修复NaN值
        if torch.isnan(value).any():
            print(f"    [PPOPortfolioOptimizer.forward] 警告: value包含NaN")
            value = torch.where(torch.isnan(value),
                                torch.zeros_like(value),
                                value)

        return action, log_prob, value

    def act(self, state: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        根据状态选择动作（用于经验收集）

        Args:
            state: 状态 [batch_size, state_dim]
            deterministic: 是否确定性动作

        Returns:
            actions: 动作 [batch_size, action_dim]
            log_probs: 对数概率 [batch_size]
            values: 状态价值 [batch_size]
        """
        # 使用actor网络选择动作
        mean, log_std = self.actor(state)
        std = torch.exp(log_std)

        # 创建分布
        dist = Normal(mean, std)

        # 采样动作
        if deterministic:
            raw_action = mean
        else:
            raw_action = dist.rsample()  # 使用重参数化技巧

        # 计算对数概率
        log_prob = dist.log_prob(raw_action).sum(dim=-1)

        # 约束动作并归一化
        action = self._constrain_action(raw_action)

        # 获取状态价值
        value = self.critic(state).squeeze(-1)

        return action, log_prob, value

    def get_action(self, state: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        """
        获取动作（不计算梯度，用于推理）

        Args:
            state: 状态
            deterministic: 是否确定性动作

        Returns:
            动作
        """
        with torch.no_grad():
            action, _, _ = self.forward(state, deterministic)
        return action

    def evaluate_actions(self, states: torch.Tensor, actions: torch.Tensor) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        评估动作（用于PPO更新）

        Args:
            states: 状态 [batch_size, state_dim]
            actions: 动作 [batch_size, action_dim]

        Returns:
            log_probs: 对数概率 [batch_size]
            entropy: 熵 [batch_size]
            values: 价值 [batch_size]
        """
        try:
            # 确保模型在训练模式
            self.train()

            # 获取动作分布参数
            mean, log_std = self.actor(states)
            std = torch.exp(log_std)

            # 限制std的范围避免数值问题
            std = torch.clamp(std, min=1e-6, max=10.0)

            # 创建分布
            dist = Normal(mean, std)

            # 计算对数概率
            log_probs = dist.log_prob(actions).sum(dim=-1)

            # 检查NaN值
            if torch.isnan(log_probs).any():
                print(f"    [PPOPortfolioOptimizer.evaluate_actions] 警告: log_probs包含NaN")
                log_probs = torch.where(torch.isnan(log_probs),
                                        torch.zeros_like(log_probs) - 10.0,
                                        log_probs)

            # 计算熵
            entropy = dist.entropy().sum(dim=-1)

            if torch.isnan(entropy).any():
                print(f"    [PPOPortfolioOptimizer.evaluate_actions] 警告: entropy包含NaN")
                entropy = torch.where(torch.isnan(entropy),
                                      torch.ones_like(entropy) * 0.1,
                                      entropy)

            # 计算价值
            values = self.critic(states)

            # 确保values是正确形状 [batch_size]
            if values.dim() > 1:
                values = values.squeeze(-1)

            if torch.isnan(values).any():
                print(f"    [PPOPortfolioOptimizer.evaluate_actions] 警告: values包含NaN")
                values = torch.where(torch.isnan(values),
                                     torch.zeros_like(values),
                                     values)

            # 确保返回正确的形状
            if log_probs.dim() > 1:
                log_probs = log_probs.squeeze(-1)
            if entropy.dim() > 1:
                entropy = entropy.squeeze(-1)

            return log_probs, entropy, values

        except Exception as e:
            print(f"    [PPOPortfolioOptimizer.evaluate_actions] 错误: {e}")
            import traceback
            traceback.print_exc()

            # 返回默认值以避免崩溃
            batch_size = states.shape[0]
            device = states.device

            log_probs = torch.ones(batch_size, device=device) * -10.0
            entropy = torch.ones(batch_size, device=device) * 0.1
            values = torch.zeros(batch_size, device=device)

            return log_probs, entropy, values

    def _constrain_action(self, raw_action: torch.Tensor) -> torch.Tensor:
        """
        约束动作，转换为有效的仓位权重

        Args:
            raw_action: 原始动作

        Returns:
            约束后的动作（仓位权重）
        """
        # 1. 应用sigmoid确保在[0, 1]范围内
        positive_action = torch.sigmoid(raw_action)  # 使用sigmoid而不是tanh

        # 2. 应用最小/最大仓位限制
        constrained_action = torch.clamp(positive_action, self.min_position, self.max_position)

        # 3. 归一化确保和为1（仓位权重）
        normalized_action = constrained_action / (constrained_action.sum(dim=-1, keepdim=True) + 1e-8)

        return normalized_action

    def compute_reward(self, actions: torch.Tensor, stock_returns: torch.Tensor,
                       market_return: float, max_drawdown: float) -> torch.Tensor:
        """
        计算奖励

        Args:
            actions: 动作（仓位权重）
            stock_returns: 股票收益率
            market_return: 市场收益率
            max_drawdown: 最大回撤

        Returns:
            奖励
        """
        # 计算组合收益率
        portfolio_return = torch.sum(actions * stock_returns, dim=-1)

        # 超额收益
        excess_return = portfolio_return - market_return

        # 计算夏普比率（简化的，假设无风险利率为0）
        portfolio_std = torch.std(stock_returns, dim=-1) + 1e-8
        sharpe_ratio = portfolio_return / portfolio_std * np.sqrt(252)

        # 计算分散度（赫芬达尔指数）
        herfindahl_index = torch.sum(actions ** 2, dim=-1)
        diversity = 1.0 / (herfindahl_index + 1e-8)

        # 计算换手率惩罚（如果有旧动作）
        if hasattr(self, 'prev_actions'):
            turnover = torch.sum(torch.abs(actions - self.prev_actions), dim=-1)
        else:
            turnover = torch.zeros_like(portfolio_return)

        # 保存当前动作用于下次计算
        self.prev_actions = actions.detach()

        # 加权奖励
        reward = (
                self.ppo_config.reward_weights['return'] * excess_return +
                self.ppo_config.reward_weights['sharpe'] * sharpe_ratio +
                self.ppo_config.reward_weights['drawdown'] * max_drawdown +
                self.ppo_config.reward_weights['diversity'] * diversity +
                self.ppo_config.reward_weights['turnover'] * turnover
        )

        return reward

    def construct_state(self, predictions: Dict[str, torch.Tensor],
                        top_indices: List[int], market_state: torch.Tensor) -> torch.Tensor:
        """
        构建状态向量

        Args:
            predictions: 预测值字典
            top_indices: 选中的股票索引
            market_state: 市场状态

        Returns:
            状态向量
        """
        state_features = []

        # 添加topN股票的预测特征
        for idx in top_indices:
            stock_features = []
            for target_name in ['intraday_buy_timing', 'next_day_log_return',
                                'mid_long_log_return', 'max_drawdown',
                                'sector_strength', 'excess_log_return_over_sectors',
                                'market_positive_log_return_ratio_2d']:
                if target_name in predictions:
                    stock_features.append(predictions[target_name][idx].item())

            state_features.extend(stock_features)

        # 添加市场状态
        market_encoded = self.market_encoder(market_state)
        state_features.extend(market_encoded.tolist())

        # 转换为tensor
        state_tensor = torch.FloatTensor(state_features).unsqueeze(0).to(self.config.device)

        return state_tensor

    def update_old_networks(self):
        """更新旧网络参数"""
        self.actor_old.load_state_dict(self.actor.state_dict())
        self.critic_old.load_state_dict(self.critic.state_dict())

    # def save(self, path: str):
    #     """保存模型"""
    #     torch.save({
    #         'actor_state_dict': self.actor.state_dict(),
    #         'critic_state_dict': self.critic.state_dict(),
    #         'market_encoder_state_dict': self.market_encoder.state_dict(),
    #         'state_dim': self.state_dim,
    #         'action_dim': self.action_dim,
    #         'config': self.config,
    #         'ppo_config': self.ppo_config
    #     }, path)
    #     print(f"PPO模型保存到: {path}")

    def save(self, path: str):
        """保存模型"""
        torch.save({
            'model_state_dict': self.state_dict(),
            'state_dim': self.state_dim,
            'action_dim': self.action_dim,
            'config': self.config,
            'ppo_config': self.ppo_config
        }, path)
        print(f"PPO模型保存到: {path}")

    @classmethod
    def load(cls, path: str, device: str = 'cpu'):
        """加载模型"""
        checkpoint = torch.load(path, map_location=device)

        model = cls(
            state_dim=checkpoint['state_dim'],
            action_dim=checkpoint['action_dim'],
            config=checkpoint['config'],
            ppo_config=checkpoint['ppo_config']
        )

        model.actor.load_state_dict(checkpoint['actor_state_dict'])
        model.critic.load_state_dict(checkpoint['critic_state_dict'])
        model.market_encoder.load_state_dict(checkpoint['market_encoder_state_dict'])

        # 更新旧网络
        model.actor_old.load_state_dict(model.actor.state_dict())
        model.critic_old.load_state_dict(model.critic.state_dict())

        model.to(device)

        return model