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
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config.get('learning_rate', 5e-5),
            eps=1e-8,
            weight_decay=1e-5
        )

        # 经验回放缓冲区
        self.buffer = deque(maxlen=config.get('buffer_size', 500))

        # 训练统计
        self.stats = {
            'policy_loss': [],
            'value_loss': [],
            'entropy_loss': [],
            'total_loss': [],
            'clip_fraction': [],
            'approx_kl': [],
            'grad_norm_before': [],  # 梯度裁剪前的梯度范数
            'grad_norm_after': [],  # 梯度裁剪后的梯度范数
            'grad_clipped': [],  # 是否进行了梯度裁剪
            'advantages_mean': [],  # 优势函数均值
            'advantages_std': []  # 优势函数标准差
        }

        # 添加训练步数计数器
        self.training_step_count = 0

        # 添加奖励归一化统计
        self.reward_mean = 0.0
        self.reward_std = 1.0
        self.reward_count = 0

    def normalize_rewards(self, rewards: torch.Tensor) -> torch.Tensor:
        """归一化奖励"""
        # 更新奖励统计（在线更新）
        if self.reward_count == 0:
            self.reward_mean = rewards.mean().item()
            self.reward_std = rewards.std().item() + 1e-8
            self.reward_count = len(rewards)
        else:
            # 在线更新均值和方差
            n = self.reward_count
            m = len(rewards)

            old_mean = self.reward_mean
            old_std = self.reward_std

            new_mean = (n * old_mean + m * rewards.mean().item()) / (n + m)

            # 使用Welford算法在线更新方差
            delta = rewards - old_mean
            delta2 = delta ** 2
            new_std = np.sqrt((n * old_std ** 2 + m * rewards.std().item() ** 2 +
                               n * (old_mean - new_mean) ** 2 +
                               m * (rewards.mean().item() - new_mean) ** 2) / (n + m))

            self.reward_mean = new_mean
            self.reward_std = new_std + 1e-8
            self.reward_count = n + m

        # 归一化奖励
        normalized_rewards = (rewards - self.reward_mean) / self.reward_std

        # 限制奖励范围
        normalized_rewards = torch.clamp(normalized_rewards, -10.0, 10.0)

        return normalized_rewards

    def compute_gae(self, rewards: torch.Tensor, values: torch.Tensor,
                    dones: torch.Tensor, next_value: torch.Tensor,
                    gamma: float = 0.99, gae_lambda: float = 0.95) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算广义优势估计（修复版本）
        """
        # 确保输入是一维的
        rewards = rewards.view(-1)
        values = values.view(-1)
        dones = dones.view(-1)

        advantages = torch.zeros_like(rewards)
        returns = torch.zeros_like(rewards)

        gae = 0
        next_value = next_value.detach().view(-1)

        # 反向计算GAE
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
            gae = torch.clamp(gae, -5.0, 5.0)  # 减小范围

            advantages[t] = gae

        returns = advantages + values

        return advantages, returns

    def compute_gradient_norm(self) -> float:
        """计算当前模型的梯度范数"""
        total_norm = 0.0
        for p in self.model.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5
        return total_norm

    def get_adaptive_clip_epsilon(self) -> float:
        """获取自适应裁剪范围"""
        base_epsilon = self.config.get('clip_epsilon', 0.05)

        # 基于训练步数和KL散度自适应调整
        if 'approx_kl' in self.stats and self.stats['approx_kl']:
            recent_kl = np.mean(self.stats['approx_kl'][-10:]) if len(self.stats['approx_kl']) >= 10 else \
            self.stats['approx_kl'][-1]

            if recent_kl > 0.03:  # KL散度较高时，减小clip范围
                return base_epsilon * 0.5
            elif recent_kl < 0.001:  # KL散度较低时，增大clip范围
                return base_epsilon * 1.5
            else:
                return base_epsilon
        else:
            return base_epsilon

    def add_kl_penalty(self, ratio: torch.Tensor, log_probs: torch.Tensor,
                       old_log_probs: torch.Tensor, kl_coef: float = 0.01) -> torch.Tensor:
        """添加KL散度惩罚项"""
        # 计算近似KL散度
        kl_div = (ratio - 1) - torch.log(ratio)

        # 限制KL散度范围
        kl_div = torch.clamp(kl_div, -0.1, 0.1)

        # 计算KL惩罚
        kl_penalty = kl_coef * kl_div.mean()

        return kl_penalty

    def update(self, states: torch.Tensor, actions: torch.Tensor,
               old_log_probs: torch.Tensor, old_values: torch.Tensor,
               advantages: torch.Tensor, returns: torch.Tensor):
        """更新模型（改进版本）"""
        self.model.train()
        batch_size = states.shape[0]

        print(f"    [PPOTrainer.update] 更新参数: batch_size={batch_size}")

        # 1. 归一化优势函数（更保守）
        advantages_mean = advantages.mean()
        advantages_std = advantages.std() + 1e-8

        # 记录优势统计
        self.stats['advantages_mean'].append(advantages_mean.item())
        self.stats['advantages_std'].append(advantages_std.item())

        # 标准化优势
        advantages = (advantages - advantages_mean) / advantages_std

        # 严格限制优势范围
        advantages = torch.clamp(advantages, -3.0, 3.0)

        print(
            f"    [PPOTrainer.update] 优势标准化后范围: [{advantages.min().item():.4f}, {advantages.max().item():.4f}]")
        print(f"    [PPOTrainer.update] 优势均值: {advantages_mean.item():.4f}, 标准差: {advantages_std.item():.4f}")

        # 2. 获取自适应裁剪范围
        clip_epsilon = self.get_adaptive_clip_epsilon()
        print(f"    [PPOTrainer.update] 使用自适应裁剪范围: {clip_epsilon:.4f}")

        # 3. 小批量训练计数器
        mini_batch_counter = 0

        # 4. PPO多次更新（减少次数）
        for epoch in range(self.config.get('ppo_epochs', 5)):
            print(f"    [PPOTrainer.update] PPO epoch {epoch + 1}/{self.config.get('ppo_epochs', 5)}")

            # 随机打乱数据
            indices = torch.randperm(batch_size)

            # 小批量训练
            for start in range(0, batch_size, self.config.get('mini_batch_size', 8)):
                end = min(start + self.config.get('mini_batch_size', 8), batch_size)
                batch_indices = indices[start:end]

                # 提取小批量数据
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_old_values = old_values[batch_indices]

                # 评估当前策略
                log_probs, entropy, values = self.model.evaluate_actions(batch_states, batch_actions)

                # 检查数值稳定性
                if torch.isnan(log_probs).any() or torch.isnan(values).any():
                    print(f"    [PPOTrainer.update] 警告: 出现NaN值，跳过小批量")
                    continue

                # 计算比率
                ratio = torch.exp(log_probs - batch_old_log_probs)

                # 限制比率范围
                ratio = torch.clamp(ratio, 0.1, 10.0)

                # 计算裁剪损失
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon) * batch_advantages

                # 策略损失（带KL惩罚）
                policy_loss = -torch.min(surr1, surr2).mean()

                # 添加KL惩罚
                kl_penalty = self.add_kl_penalty(ratio, log_probs, batch_old_log_probs, kl_coef=0.02)
                policy_loss = policy_loss + kl_penalty

                # 价值损失（使用Huber损失更稳定）
                value_loss = F.smooth_l1_loss(values, batch_returns, beta=0.1)

                # 熵奖励
                entropy_loss = -entropy.mean() * self.config.get('entropy_coef', 0.1)

                # 总损失
                total_loss = policy_loss + value_loss * self.config.get('value_coef', 0.5) + entropy_loss

                # 检查损失
                if torch.isnan(total_loss) or torch.isinf(total_loss):
                    print(f"    [PPOTrainer.update] 警告: 损失异常，跳过更新")
                    continue

                # 反向传播
                self.optimizer.zero_grad()
                total_loss.backward()

                # 梯度检查和处理
                grad_norm_before = self.compute_gradient_norm()
                grad_clipped = False

                # 严格的梯度裁剪
                max_grad_norm = self.config.get('max_grad_norm', 0.1)
                if grad_norm_before > max_grad_norm:
                    # 梯度归一化而非硬裁剪
                    scale_factor = max_grad_norm / (grad_norm_before + 1e-8)
                    for p in self.model.parameters():
                        if p.grad is not None:
                            p.grad.data.mul_(scale_factor)
                    grad_clipped = True
                    grad_norm_after = self.compute_gradient_norm()
                    print(f"    [PPOTrainer.update] 应用梯度归一化，从{grad_norm_before:.4f}调整到{grad_norm_after:.4f}")
                else:
                    grad_norm_after = grad_norm_before

                # 执行优化步骤
                self.optimizer.step()

                # 记录统计
                self.stats['policy_loss'].append(policy_loss.item())
                self.stats['value_loss'].append(value_loss.item())
                self.stats['entropy_loss'].append(entropy_loss.item())
                self.stats['total_loss'].append(total_loss.item())
                self.stats['grad_norm_before'].append(grad_norm_before)
                self.stats['grad_norm_after'].append(grad_norm_after)
                self.stats['grad_clipped'].append(float(grad_clipped))

                # 计算clip比例
                clip_fraction = torch.mean((torch.abs(ratio - 1) > clip_epsilon).float()).item()
                self.stats['clip_fraction'].append(clip_fraction)

                # 计算近似KL散度
                approx_kl = ((ratio - 1) - torch.log(ratio)).mean().item()
                self.stats['approx_kl'].append(approx_kl)

                print(
                    f"      [PPOTrainer.update] 损失 - 策略: {policy_loss.item():.6f}, 价值: {value_loss.item():.6f}, 总: {total_loss.item():.6f}")
                print(
                    f"      [PPOTrainer.update] 梯度 - 裁剪前: {grad_norm_before:.4f}, 裁剪后: {grad_norm_after:.4f}, 是否裁剪: {grad_clipped}")

                mini_batch_counter += 1

        # 更新旧网络
        self.model.update_old_networks()

        # 更新训练步数
        self.training_step_count += 1

        # 返回平均统计
        avg_stats = {}
        for key in self.stats:
            if self.stats[key]:
                recent_data = self.stats[key][-mini_batch_counter:] if mini_batch_counter > 0 else self.stats[key]
                if recent_data:
                    avg_stats[key] = np.mean(recent_data)
                else:
                    avg_stats[key] = 0.0

        # 添加梯度统计
        if 'grad_norm_before' in avg_stats and 'grad_norm_after' in avg_stats:
            avg_stats['grad_reduction'] = avg_stats['grad_norm_before'] - avg_stats['grad_norm_after']
            avg_stats['grad_reduction_ratio'] = avg_stats['grad_reduction'] / max(avg_stats['grad_norm_before'], 1e-8)

        return avg_stats

    def store_experience(self, state: torch.Tensor, action: torch.Tensor,
                         reward: float, next_state: torch.Tensor,
                         done: bool, log_prob: torch.Tensor, value: torch.Tensor):
        """存储经验（添加奖励归一化）"""
        # 归一化奖励
        normalized_reward = (reward - self.reward_mean) / (self.reward_std + 1e-8)

        # 限制奖励范围
        normalized_reward = np.clip(normalized_reward, -3.0, 3.0)

        experience = {
            'state': state.cpu() if torch.is_tensor(state) else torch.tensor(state),
            'action': action.cpu() if torch.is_tensor(action) else torch.tensor(action),
            'reward': float(normalized_reward),  # 存储归一化的奖励
            'next_state': next_state.cpu() if next_state is not None and torch.is_tensor(next_state) else None,
            'done': bool(done),
            'log_prob': log_prob.cpu() if torch.is_tensor(log_prob) else torch.tensor(log_prob, dtype=torch.float32),
            'value': value.cpu() if torch.is_tensor(value) else torch.tensor(value, dtype=torch.float32)
        }

        # 添加到缓冲区
        self.buffer.append(experience)

        # 更新奖励统计
        self.reward_count += 1
        if self.reward_count == 1:
            self.reward_mean = reward
            self.reward_std = 1.0
        else:
            # 在线更新均值和方差
            old_mean = self.reward_mean
            old_std = self.reward_std

            new_mean = old_mean + (reward - old_mean) / self.reward_count
            new_std = np.sqrt(((self.reward_count - 1) * old_std ** 2 + (reward - old_mean) * (
                        reward - new_mean)) / self.reward_count)

            self.reward_mean = new_mean
            self.reward_std = new_std + 1e-8

    def train_step(self, final_value: Optional[torch.Tensor] = None) -> Dict[str, float]:
        """训练步骤（改进版本）"""
        buffer_size = len(self.buffer)

        # 增加最小缓冲区要求
        min_buffer_size = max(32, self.config.get('mini_batch_size', 8) * 4)

        if buffer_size < min_buffer_size:
            print(f"  [PPOTrainer] 缓冲区过小 ({buffer_size} < {min_buffer_size})，跳过训练")
            return {
                'policy_loss': 0.0,
                'value_loss': 0.0,
                'entropy_loss': 0.0,
                'total_loss': 0.0,
                'approx_kl': 0.0,
                'clip_fraction': 0.0,
                'grad_norm_before': 0.0,
                'grad_norm_after': 0.0,
                'grad_clipped': 0.0,
                'grad_reduction': 0.0,
                'grad_reduction_ratio': 0.0,
                'skipped': True
            }

        print(f"  [PPOTrainer] train_step开始，缓冲区大小: {buffer_size}")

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

        # 进一步归一化奖励
        rewards = self.normalize_rewards(rewards)

        # 计算GAE和returns
        if final_value is None:
            final_value = torch.zeros(1).to(self.device)

        advantages, returns = self.compute_gae(
            rewards, old_values, dones, final_value,
            gamma=self.config.get('gamma', 0.95),
            gae_lambda=self.config.get('gae_lambda', 0.9)
        )

        # 更新模型
        stats = self.update(states, actions, old_log_probs, old_values, advantages, returns)

        # 部分清空缓冲区（保留最近的经验）
        buffer_keep_size = self.config.get('buffer_keep_size', 200)
        if len(self.buffer) > buffer_keep_size:
            self.buffer = deque(list(self.buffer)[-buffer_keep_size:], maxlen=self.config.get('buffer_size', 500))

        stats['skipped'] = False
        stats['buffer_size'] = buffer_size

        # 检查KL散度
        if 'approx_kl' in stats and stats['approx_kl'] > 0.05:
            print(f"  警告: KL散度过高({stats['approx_kl']:.4f})，考虑降低学习率")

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
        reward_weights = self.config.get('reward_weights', {
            'excess_return': 3.0,  # 超额收益
            'sharpe': 2.0,  # 夏普比率
            'drawdown': -1.5,  # 最大回撤惩罚
            'diversity': 0.1,  # 分散度奖励
            'turnover': -0.05,  # 换手率惩罚（降低）
            'information_ratio': 1.5,  # 信息比率
            'sortino': 1.0,  # 索提诺比率
            'momentum': 0.5,  # 动量
            'consistency': 0.3  # 稳定性
        })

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
            'stats': self.stats,
            'training_step_count': self.training_step_count
        }

        torch.save(checkpoint, filepath)
        print(f"PPO trainer checkpoint saved to {filepath}")

    def load_checkpoint(self, filepath: str):
        """加载检查点"""
        checkpoint = torch.load(filepath, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.stats = checkpoint.get('stats', self.stats)
        self.training_step_count = checkpoint.get('training_step_count', 0)

        print(f"PPO trainer checkpoint loaded from {filepath}")
