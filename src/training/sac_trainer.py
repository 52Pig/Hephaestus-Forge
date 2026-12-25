# coding=utf8
"""
SAC训练器 - 使用流式数据加载和动态组合采样
D:\tool\pycharm_workspace\Hephaestus-Forge\training\sac_trainer.py
"""
import os
import sys
import torch
import numpy as np
from tqdm import tqdm
from collections import deque
import random

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.position_manage.models.portfolio.sac_portfolio import SACPortfolio
from src.environment.trading_env import TradingEnv, DataLoaderForEnv
from utils.replay_buffer import ReplayBuffer  # 需实现一个高效的回放缓冲区


class SACTrainer:
    def __init__(self, config, data_dir: str, stock_pool: list, device='cuda'):
        self.config = config
        self.data_dir = data_dir
        self.stock_pool = stock_pool
        self.device = torch.device(device)

        # 数据加载器
        self.data_loader = DataLoaderForEnv(data_dir)

        # 环境参数
        self.N = config.ppo.top_n  # 复用top_n作为组合股票数
        self.episode_length = config.ppo.episode_length if hasattr(config.ppo, 'episode_length') else 20
        self.transaction_cost = config.ppo.transaction_cost

        # 初始化环境
        self.env = None  # 在训练时创建

        # 状态维度（需根据实际特征计算）
        # 简化：假设每只股票特征数 = 50，市场特征数 = 10
        self.stock_feat_dim = 50
        self.market_feat_dim = 10
        self.state_dim = self.N * self.stock_feat_dim + self.market_feat_dim
        self.action_dim = self.N

        # 初始化SAC
        self.agent = SACPortfolio(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            hidden_dim=config.model.portfolio_hidden_dims[0],
            lr=float(config.training.learning_rate),
            gamma=config.ppo.gamma,
            tau=0.005,
            alpha=0.2,
            auto_alpha=True,
            device=self.device
        )

        # 经验回放缓冲区（使用高效存储，如deque + numpy）
        self.replay_buffer = ReplayBuffer(
            capacity=int(config.ppo.buffer_size),  # 例如1e6
            state_dim=self.state_dim,
            action_dim=self.action_dim
        )

        # 获取所有交易日列表
        self.all_dates = self._get_all_dates()

    def _get_all_dates(self):
        """获取所有交易日并排序"""
        dates = set()
        for f in os.listdir(self.data_dir):
            if f.startswith('portfolio_features_') and f.endswith('.jsonl'):
                date = f.replace('portfolio_features_', '').replace('.jsonl', '')
                dates.add(date)
        return sorted(dates)

    def _sample_episode_dates(self):
        """随机抽取连续的一段时间作为episode"""
        if len(self.all_dates) <= self.episode_length:
            return self.all_dates
        start_idx = np.random.randint(0, len(self.all_dates) - self.episode_length + 1)
        return self.all_dates[start_idx:start_idx + self.episode_length]

    def collect_episode(self):
        """收集一个episode的经验"""
        dates = self._sample_episode_dates()
        # 随机选择初始股票
        init_stocks = np.random.choice(self.stock_pool, size=self.N, replace=False).tolist()

        # 创建环境实例（每次episode新建，避免状态干扰）
        env = TradingEnv(
            data_loader=self.data_loader,
            stock_pool=self.stock_pool,
            N=self.N,
            episode_length=self.episode_length,
            transaction_cost=self.transaction_cost,
            reward_weights=self.config.ppo.reward_weights
        )

        state = env.reset(dates, init_stocks)
        episode_reward = 0

        for t in range(self.episode_length - 1):  # 最后一个日期无动作
            # 选择动作
            action = self.agent.select_action(state, deterministic=False)

            # 执行动作
            next_state, reward, done, info = env.step(action)

            # 存储经验
            self.replay_buffer.push(state, action, reward, next_state, done)

            state = next_state
            episode_reward += reward

            if done:
                break

        return episode_reward

    def train_step(self, batch_size: int):
        """执行一步训练更新"""
        if len(self.replay_buffer) < batch_size:
            return
        self.agent.update(self.replay_buffer, batch_size)

    def train(self, num_episodes: int, batch_size: int = 64, update_after: int = 1000,
              update_every: int = 50, save_every: int = 1000):
        """
        训练主循环
        """
        total_steps = 0
        best_reward = -np.inf

        for episode in tqdm(range(1, num_episodes + 1)):
            # 收集一个episode
            ep_reward = self.collect_episode()
            total_steps += self.episode_length

            # 更新网络
            if len(self.replay_buffer) > update_after:
                for _ in range(update_every):
                    self.train_step(batch_size)

            # 记录
            if episode % 100 == 0:
                avg_reward = ep_reward  # 简单记录
                print(f"Episode {episode}, Steps {total_steps}, Reward {avg_reward:.4f}")

            # 保存模型
            if episode % save_every == 0:
                save_path = os.path.join(self.config.training.checkpoint_dir, f"sac_episode_{episode}.pth")
                self.agent.save(save_path)
                print(f"Model saved to {save_path}")

        # 保存最终模型
        self.agent.save(os.path.join(self.config.training.checkpoint_dir, "sac_final.pth"))
