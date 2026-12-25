#coding=utf8

"""
组合优化模型训练器
位置：Hephaestus-Forge/training/portfolio_trainer.py
"""
import os,sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.recall.models.multi_target.multi_target_predictor import MultiTargetPredictor
from src.position_manage.models.portfolio.portfolio_optimizer import PPOPortfolioOptimizer
from src.training.ppo_trainer import PPOTrainer

class PortfolioTrainer:
    """组合优化模型训练器"""

    def __init__(self, config, predictor_model, device='cuda'):
        self.config = config
        self.device = torch.device(device)
        self.predictor = predictor_model.to(self.device)
        self.predictor.eval()  # 固定预测模型

        self.portfolio = None
        self.ppo_trainer = None
        self.optimizer = None

    def initialize_portfolio(self):
        """初始化组合优化模型"""
        state_dim = 7 * self.config.ppo.top_n + 5

        self.portfolio = PPOPortfolioOptimizer(
            state_dim=state_dim,
            action_dim=self.config.ppo.top_n,
            config=self.config.model,
            ppo_config=self.config.ppo
        ).to(self.device)

        self.optimizer = optim.AdamW(
            self.portfolio.parameters(),
            lr=float(self.config.ppo.learning_rate),
            weight_decay=1e-5
        )

        # 初始化PPO训练器
        ppo_config = {
            'learning_rate': float(self.config.ppo.learning_rate),
            'gamma': self.config.ppo.gamma,
            'gae_lambda': self.config.ppo.gae_lambda,
            'ppo_epochs': self.config.ppo.ppo_epochs,
            'clip_epsilon': self.config.ppo.clip_epsilon,
            'entropy_coef': self.config.ppo.entropy_coef,
            'value_coef': self.config.ppo.value_coef,
            'value_clip': self.config.ppo.value_clip,
            'batch_size': self.config.ppo.batch_size,
            'mini_batch_size': self.config.ppo.mini_batch_size,
            'max_grad_norm': self.config.ppo.max_grad_norm,
            'buffer_size': self.config.ppo.buffer_size,
            'buffer_keep_size': self.config.ppo.buffer_keep_size,
            'use_adaptive_clip': self.config.ppo.use_adaptive_clip,
            'reward_weights': self.config.ppo.reward_weights
        }

        self.ppo_trainer = PPOTrainer(self.portfolio, ppo_config)

        print(f"组合优化模型初始化完成")
        print(f"状态维度: {state_dim}")
        print(f"动作维度: {self.config.ppo.top_n}")

    def _build_ppo_state(self, predictions, features, top_n=10):
        """构建PPO状态"""
        batch_size = features.shape[0]

        # 计算综合评分
        scores = self._compute_composite_score(predictions)

        # 选择top_n个股票
        if batch_size >= top_n:
            top_indices = torch.topk(scores, top_n).indices
        else:
            top_indices = torch.arange(batch_size).repeat(top_n // batch_size + 1)[:top_n]

        # 构建状态向量
        state_features = []

        # 添加top_n个股票的7个预测指标
        for i in range(top_n):
            idx = top_indices[i % len(top_indices)]

            for target_name in self._get_target_columns():
                if target_name in predictions:
                    pred_value = predictions[target_name][idx, 0]
                    state_features.append(pred_value.unsqueeze(0))

        # 添加市场状态
        if len(top_indices) > 0:
            first_idx = top_indices[0]
            market_state = features[first_idx, :5]
            for j in range(5):
                state_features.append(market_state[j].unsqueeze(0))
        else:
            for j in range(5):
                state_features.append(torch.tensor(0.0, device=self.device).unsqueeze(0))

        # 拼接特征
        state_vector = torch.cat(state_features, dim=0)
        state = state_vector.unsqueeze(0)

        return state

    def _compute_composite_score(self, predictions):
        """计算综合评分"""
        batch_size = next(iter(predictions.values())).shape[0]
        scores = torch.zeros(batch_size, device=self.device)

        weights = {
            'intraday': 0.15,
            'short_term': 0.15,
            'mid_term': 0.15,
            'risk': 0.15,
            'sector': 0.15,
            'excess': 0.15,
            'market_positive': 0.10
        }

        for i in range(batch_size):
            score = 0.0
            for target_name, pred_tensor in predictions.items():
                pred_value = pred_tensor[i, 0]

                if target_name == 'intraday_buy_timing':
                    score += weights['intraday'] * pred_value
                elif target_name == 'next_day_log_return':
                    score += weights['short_term'] * pred_value
                elif target_name == 'mid_long_log_return':
                    score += weights['mid_term'] * pred_value
                elif target_name == 'max_drawdown':
                    score += weights['risk'] * (1 - pred_value)
                elif target_name == 'sector_strength':
                    score += weights['sector'] * pred_value
                elif target_name == 'excess_log_return_over_sectors':
                    score += weights['excess'] * pred_value
                elif target_name == 'market_positive_log_return_ratio_2d':
                    score += weights['market_positive'] * pred_value

            scores[i] = score

        return scores

    def _get_target_columns(self):
        """获取目标列"""
        return [
            'intraday_buy_timing',
            'next_day_log_return',
            'mid_long_log_return',
            'max_drawdown',
            'sector_strength',
            'excess_log_return_over_sectors',
            'market_positive_log_return_ratio_2d'
        ]

    def collect_experience(self, train_loader, num_batches=50):
        """收集PPO经验"""
        collected_stats = {
            'num_experiences': 0,
            'avg_reward': 0.0
        }

        total_reward = 0.0
        batch_count = 0

        for batch_idx, batch in enumerate(train_loader):
            if batch_idx >= num_batches:
                break

            features = batch['features'].to(self.device)
            sectors = batch['sectors'].to(self.device)

            with torch.no_grad():
                # 获取预测
                predictions = self.predictor(features, sectors)

                # 构建状态
                state = self._build_ppo_state(predictions, features, self.config.ppo.top_n)

                # 选择动作
                try:
                    actions, log_probs, values = self.portfolio.act(state)

                    # 计算奖励
                    scores = self._compute_composite_score(predictions)

                    if len(scores) >= self.config.ppo.top_n:
                        top_indices = torch.topk(scores, self.config.ppo.top_n).indices

                        if 'next_day_log_return' in predictions:
                            selected_returns = predictions['next_day_log_return'][top_indices, 0]
                            portfolio_return = torch.sum(actions[0] * selected_returns).item()

                            # 简单奖励计算
                            reward = portfolio_return * 2.0
                            total_reward += reward

                            # 存储经验
                            self.ppo_trainer.store_experience(
                                state=state.squeeze(0).detach().cpu(),
                                action=actions.squeeze(0).detach().cpu(),
                                reward=float(reward),
                                next_state=None,
                                done=False,
                                log_prob=log_probs.detach().cpu()[0],
                                value=values.detach().cpu()[0]
                            )

                            collected_stats['num_experiences'] += 1
                            batch_count += 1
                except Exception as e:
                    continue

        if collected_stats['num_experiences'] > 0:
            collected_stats['avg_reward'] = total_reward / collected_stats['num_experiences']

        return collected_stats

    def train_epoch(self, train_loader):
        """训练一个epoch"""
        # 收集经验
        collection_stats = self.collect_experience(train_loader)

        # 训练PPO
        if self.ppo_trainer.buffer:
            ppo_stats = self.ppo_trainer.train_step()
        else:
            ppo_stats = {'skipped': True}

        return collection_stats, ppo_stats

    def train(self, train_loader, num_epochs=100):
        """训练组合优化模型"""
        history = {
            'collection_stats': [],
            'ppo_stats': []
        }

        for epoch in range(num_epochs):
            print(f"\n{'=' * 60}")
            print(f"PPO Epoch {epoch + 1}/{num_epochs}")
            print(f"{'=' * 60}")

            # 训练一个epoch
            collection_stats, ppo_stats = self.train_epoch(train_loader)

            # 记录历史
            history['collection_stats'].append(collection_stats)
            history['ppo_stats'].append(ppo_stats)

            # 打印结果
            print(f"收集经验: {collection_stats['num_experiences']}条")
            if 'avg_reward' in collection_stats:
                print(f"平均奖励: {collection_stats['avg_reward']:.6f}")

            if not ppo_stats.get('skipped', True):
                print(f"PPO训练完成")
                if 'ppo_loss' in ppo_stats:
                    print(f"PPO损失: {ppo_stats['ppo_loss']:.6f}")

            # 定期保存模型
            if (epoch + 1) % 20 == 0:
                self.save_portfolio(f"portfolio_epoch_{epoch + 1}.pth")

        # 保存最终模型
        self.save_portfolio("final_portfolio_model.pth")

        return history

    def save_portfolio(self, filename):
        """保存组合优化模型"""
        save_dir = self.config.training.checkpoint_dir
        os.makedirs(save_dir, exist_ok=True)

        save_path = os.path.join(save_dir, filename)

        torch.save({
            'portfolio_state_dict': self.portfolio.state_dict(),
            'ppo_trainer_state': {
                'buffer': list(self.ppo_trainer.buffer),
                'stats': self.ppo_trainer.stats
            },
            'config': self.config
        }, save_path)

        print(f"组合优化模型已保存到: {save_path}")
