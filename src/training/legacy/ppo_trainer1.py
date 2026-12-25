"""
PPO训练器 - 专门用于PPO强化学习训练
"""
import torch
import torch.nn.functional as F
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from collections import deque
import random

from src.position_manage.models.portfolio.portfolio_optimizer import PPOPortfolioOptimizer


class PPOTrainer:
    """PPO训练器"""

    def __init__(self, model: PPOPortfolioOptimizer, config: Dict[str, Any]):
        self.model = model
        self.config = config
        self.device = next(model.parameters()).device

        # 优化器
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=config.get('learning_rate', 3e-4),
            eps=1e-5
        )

        # 经验回放缓冲区
        self.buffer = deque(maxlen=config.get('buffer_size', 2048))

        # 训练统计
        self.stats = {
            'policy_loss': [],
            'value_loss': [],
            'entropy_loss': [],
            'total_loss': [],
            'clip_fraction': [],
            'approx_kl': []
        }

    def compute_gae(self, rewards: torch.Tensor, values: torch.Tensor,
                    dones: torch.Tensor, next_value: torch.Tensor,
                    gamma: float = 0.99, gae_lambda: float = 0.95) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算广义优势估计

        Args:
            rewards: 奖励 [T]
            values: 价值 [T]
            dones: 是否结束 [T]
            next_value: 下一个状态价值
            gamma: 折扣因子
            gae_lambda: GAE lambda

        Returns:
            advantages: 优势函数 [T]
            returns: 回报 [T]
        """
        advantages = torch.zeros_like(rewards)
        returns = torch.zeros_like(rewards)

        gae = 0
        next_value = next_value.detach()

        # 确保输入是一维的
        if rewards.dim() > 1:
            rewards = rewards.squeeze(-1)
        if values.dim() > 1:
            values = values.squeeze(-1)
        if dones.dim() > 1:
            dones = dones.squeeze(-1)

        # 反向计算
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_non_terminal = 1.0 - dones[t]
                next_values = next_value
            else:
                next_non_terminal = 1.0 - dones[t]
                next_values = values[t + 1]

            # 计算TD误差
            delta = rewards[t] + gamma * next_values * next_non_terminal - values[t]

            # 计算GAE
            gae = delta + gamma * gae_lambda * next_non_terminal * gae

            # 限制GAE的范围
            gae = torch.clamp(gae, -10.0, 10.0)  # 添加范围限制

            advantages[t] = gae

        returns = advantages + values

        return advantages, returns

    def update(self, states: torch.Tensor, actions: torch.Tensor,
               old_log_probs: torch.Tensor, old_values: torch.Tensor,
               advantages: torch.Tensor, returns: torch.Tensor):
        """
        更新模型

        Args:
            states: 状态 [B, state_dim]
            actions: 动作 [B, action_dim]
            old_log_probs: 旧对数概率 [B]
            old_values: 旧价值 [B]
            advantages: 优势 [B]
            returns: 回报 [B]
        """
        # 确保模型在训练模式
        self.model.train()
        batch_size = states.shape[0]
        print(f"    [PPOTrainer.update] 更新参数: batch_size={batch_size}")
        print(f"    [PPOTrainer.update] advantages范围: [{advantages.min().item():.4f}, {advantages.max().item():.4f}]")
        print(f"    [PPOTrainer.update] rewards范围: [{returns.min().item():.4f}, {returns.max().item():.4f}]")
        # 标准化优势
        # advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        advantages_mean = advantages.mean()
        advantages_std = advantages.std()
        # 检查标准差是否太小
        if advantages_std < 1e-8:
            advantages = advantages - advantages_mean
        else:
            advantages = (advantages - advantages_mean) / (advantages_std + 1e-8)
        # 限制优势范围
        advantages = torch.clamp(advantages, -5.0, 5.0)
        # 监控优势统计
        print(
            f"    [PPOTrainer.update] 优势标准化后范围: [{advantages.min().item():.4f}, {advantages.max().item():.4f}]")
        print(f"    [PPOTrainer.update] 优势均值: {advantages_mean.item():.4f}, 标准差: {advantages_std.item():.4f}")
        # PPO多次更新
        for epoch in range(self.config.get('ppo_epochs', 3)):
            print(f"    [PPOTrainer.update] PPO epoch {epoch + 1}/{self.config.get('ppo_epochs', 3)}")

            # 随机打乱数据
            indices = torch.randperm(batch_size)

            # 小批量训练
            for start in range(0, batch_size, self.config.get('mini_batch_size', 16)):
                end = min(start + self.config.get('mini_batch_size', 16), batch_size)
                batch_indices = indices[start:end]

                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_old_values = old_values[batch_indices]

                # 评估当前策略
                log_probs, entropy, values = self.model.evaluate_actions(batch_states, batch_actions)

                # 计算比率
                ratio = torch.exp(log_probs - batch_old_log_probs)
                # 自适应裁剪
                base_clip_epsilon = self.config.get('clip_epsilon', 0.2)
                current_epoch = self.config.get('current_epoch', 0)

                # 随着训练进行逐渐减小裁剪范围
                if current_epoch < 10:
                    clip_epsilon = base_clip_epsilon
                elif current_epoch < 20:
                    clip_epsilon = base_clip_epsilon * 0.8
                else:
                    clip_epsilon = base_clip_epsilon * 0.5

                print(f"    [PPOTrainer.update] 使用裁剪范围: {clip_epsilon:.4f}")
                # 替代损失
                # 在损失计算中使用自适应裁剪
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - clip_epsilon, 1 + clip_epsilon) * batch_advantages

                # 策略损失
                policy_loss = -torch.min(surr1, surr2).mean()

                # 价值损失（clip value loss）
                values_clipped = batch_old_values + torch.clamp(
                    values - batch_old_values,
                    -self.config.get('value_clip', 0.2),
                    self.config.get('value_clip', 0.2)
                )

                value_loss1 = F.mse_loss(values, batch_returns)
                value_loss2 = F.mse_loss(values_clipped, batch_returns)
                value_loss = torch.max(value_loss1, value_loss2)

                # 熵奖励
                entropy_loss = -entropy.mean() * self.config.get('entropy_coef', 0.01)

                # 总损失
                total_loss = policy_loss + value_loss * self.config.get('value_coef', 0.5) + entropy_loss
                # 检查损失是否为nan
                if torch.isnan(total_loss) or torch.isinf(total_loss):
                    print(f"    [PPOTrainer.update] 警告: 损失为nan或inf，跳过更新")

                    continue
                # 如果损失太大，缩放梯度
                if total_loss > 1000:
                    print(f"    [PPOTrainer.update] 警告: 损失过大({total_loss.item():.2f})，使用梯度缩放")
                    total_loss = total_loss / 10.0  # 缩放损失
                # 反向传播
                self.optimizer.zero_grad()
                total_loss.backward()

                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.get('max_grad_norm', 0.5)
                )

                self.optimizer.step()

                # 记录统计
                self.stats['policy_loss'].append(policy_loss.item())
                self.stats['value_loss'].append(value_loss.item())
                self.stats['entropy_loss'].append(entropy_loss.item())
                self.stats['total_loss'].append(total_loss.item())
                print(
                    f"      [PPOTrainer.update] 损失 - 策略: {policy_loss.item():.6f}, 价值: {value_loss.item():.6f}, 总: {total_loss.item():.6f}")

                # 计算clip比例
                clip_fraction = torch.mean((torch.abs(ratio - 1) > self.config['clip_epsilon']).float()).item()
                self.stats['clip_fraction'].append(clip_fraction)

                # 计算近似KL散度
                approx_kl = ((ratio - 1) - torch.log(ratio)).mean().item()
                self.stats['approx_kl'].append(approx_kl)

        # 更新旧网络
        self.model.update_old_networks()

        # 返回平均损失
        avg_stats = {}
        for key in self.stats:
            if self.stats[key]:
                avg_stats[key] = np.mean(self.stats[key][-self.config.get('ppo_epochs', 3):])

        return avg_stats

    def store_experience(self, state: torch.Tensor, action: torch.Tensor,
                         reward: float, next_state: torch.Tensor,
                         done: bool, log_prob: torch.Tensor, value: torch.Tensor):
        """
        存储经验

        Args:
            state: 状态
            action: 动作
            reward: 奖励
            next_state: 下一个状态
            done: 是否结束
            log_prob: 对数概率
            value: 价值
        """
        experience = {
            'state': state.cpu() if torch.is_tensor(state) else torch.tensor(state),
            'action': action.cpu() if torch.is_tensor(action) else torch.tensor(action),
            'reward': float(reward),
            'next_state': next_state.cpu() if next_state is not None and torch.is_tensor(next_state) else None,
            'done': bool(done),
            'log_prob': log_prob.cpu() if torch.is_tensor(log_prob) else torch.tensor(log_prob, dtype=torch.float32),
            'value': value.cpu() if torch.is_tensor(value) else torch.tensor(value, dtype=torch.float32)
        }

        # 添加到缓冲区
        self.buffer.append(experience)

        # 调试信息
        print(f"    [PPOTrainer] 存储经验成功，缓冲区大小: {len(self.buffer)}")
        print(f"    [PPOTrainer] 状态形状: {experience['state'].shape}")
        print(f"    [PPOTrainer] 动作形状: {experience['action'].shape}")
        print(f"    [PPOTrainer] 奖励: {experience['reward']}")
        print(f"    [PPOTrainer] log_prob: {experience['log_prob'].item()}")
        print(f"    [PPOTrainer] value: {experience['value'].item()}")

    def train_step(self, final_value: Optional[torch.Tensor] = None) -> Dict[str, float]:
        """训练步骤（从缓冲区采样并更新）"""
        # 调试：打印缓冲区信息
        buffer_size = len(self.buffer)
        print(f"  [PPOTrainer] train_step开始，缓冲区大小: {buffer_size}")

        # 如果缓冲区太小，仍然尝试训练
        if buffer_size < 4:  # 至少需要4条经验才能形成小批次
            print(f"  [PPOTrainer] 缓冲区过小 ({buffer_size})，跳过训练")
            return {
                'policy_loss': 0.0,
                'value_loss': 0.0,
                'entropy_loss': 0.0,
                'total_loss': 0.0,
                'approx_kl': 0.0,
                'clip_fraction': 0.0
            }

        # 使用整个缓冲区进行训练
        sampled_experiences = list(self.buffer)

        # 准备批量数据
        batch = {
            'states': [],
            'actions': [],
            'rewards': [],
            'dones': [],
            'log_probs': [],
            'values': []
        }

        for experience in sampled_experiences:
            batch['states'].append(experience['state'])
            batch['actions'].append(experience['action'])
            batch['rewards'].append(experience['reward'])
            batch['dones'].append(experience['done'])
            batch['log_probs'].append(experience['log_prob'])
            batch['values'].append(experience['value'])

        # 转换为张量
        states = torch.stack(batch['states']).to(self.device)
        actions = torch.stack(batch['actions']).to(self.device)
        rewards = torch.tensor(batch['rewards'], dtype=torch.float32).to(self.device)
        dones = torch.tensor(batch['dones'], dtype=torch.float32).to(self.device)
        old_log_probs = torch.stack(batch['log_probs']).to(self.device)
        old_values = torch.stack(batch['values']).to(self.device)

        # 计算GAE和returns
        if final_value is None:
            final_value = torch.zeros(1).to(self.device)

        advantages, returns = self.compute_gae(
            rewards, old_values, dones, final_value,
            gamma=self.config.get('gamma', 0.99),
            gae_lambda=self.config.get('gae_lambda', 0.95)
        )

        # 更新模型
        stats = self.update(states, actions, old_log_probs, old_values, advantages, returns)

        # 清空缓冲区（可选）
        # self.buffer.clear()

        return stats

    def compute_reward(self, portfolio_returns: torch.Tensor, market_return: float,
                       max_drawdown: float, positions: torch.Tensor) -> torch.Tensor:
        """
        计算奖励

        Args:
            portfolio_returns: 投资组合收益率 [B]
            market_return: 市场收益率
            max_drawdown: 最大回撤
            positions: 仓位权重 [B, action_dim]

        Returns:
            奖励 [B]
        """
        # 超额收益
        excess_returns = portfolio_returns - market_return

        # 计算夏普比率（简化）
        portfolio_std = torch.std(portfolio_returns) + 1e-8
        sharpe_ratio = excess_returns.mean() / portfolio_std * np.sqrt(252)

        # 计算分散度
        herfindahl = torch.sum(positions ** 2, dim=-1)
        diversity = 1.0 / (herfindahl + 1e-8)

        # 计算换手率（如果有旧仓位）
        if not hasattr(self, 'prev_positions'):
            self.prev_positions = torch.zeros_like(positions)

        turnover = torch.sum(torch.abs(positions - self.prev_positions), dim=-1)

        # 保存当前仓位
        self.prev_positions = positions.detach().clone()

        # 计算奖励（使用配置文件中的权重，如果不存在则使用默认值）
        reward_weights = self.config.get('reward_weights', {
            'return': 1.0,
            'sharpe': 0.5,
            'drawdown': -2.0,
            'diversity': 0.1,
            'turnover': -0.1
        })

        reward = (
                reward_weights.get('return', 1.0) * excess_returns +
                reward_weights.get('sharpe', 0.5) * sharpe_ratio +
                reward_weights.get('drawdown', -2.0) * max_drawdown +
                reward_weights.get('diversity', 0.1) * diversity +
                reward_weights.get('turnover', -0.1) * turnover
        )

        return reward

    def get_training_stats(self) -> Dict[str, List]:
        """获取训练统计"""
        return self.stats

    def reset_stats(self):
        """重置统计"""
        for key in self.stats:
            self.stats[key] = []

    def save_checkpoint(self, filepath: str):
        """保存检查点"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'stats': self.stats
        }

        torch.save(checkpoint, filepath)
        print(f"PPO trainer checkpoint saved to {filepath}")

    def load_checkpoint(self, filepath: str):
        """加载检查点"""
        checkpoint = torch.load(filepath, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.stats = checkpoint.get('stats', self.stats)

        print(f"PPO trainer checkpoint loaded from {filepath}")
