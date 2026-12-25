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
                'next_2d_log_return': 1.5,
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

    def initialize_model(self, num_numerical_features, num_sectors, num_global_features,
                          text_vocab_sizes=None, text_bert_weights=None):
        """初始化预测模型"""
        feature_names = getattr(self.config.data, 'numerical_features', None)
        self.model = MultiTargetPredictor(
            config=self.config.model,
            num_numerical_features=num_numerical_features,
            num_sectors=num_sectors,
            num_global_features=num_global_features,
            feature_names=feature_names,
            text_vocab_sizes=text_vocab_sizes,
            text_bert_weights=text_bert_weights,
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

    def train_epoch(self, train_loader, text_indices_lookup=None):
        """训练一个epoch。text_indices_lookup: {(date, stock_code): text_indices_dict}"""
        from src.recall.models.multi_target.multi_target_predictor import collate_text_indices
        self.model.train()
        total_loss = 0
        epoch_losses = {}
        individual_losses_history = {k: [] for k in self.config.data.target_columns}
        max_grad_norm = 1.0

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
            stock_codes = batch.get('stock_code', None)
            if dates is None:
                dates = [f"sample_{i}" for i in range(len(batch['features']))]

            # 查文本索引表并 collate
            batch_text_indices = None
            if text_indices_lookup is not None and stock_codes is not None:
                ti_list = []
                for d, sc in zip(dates, stock_codes):
                    key = (str(d), str(sc))
                    ti_list.append(text_indices_lookup.get(key, {}))
                batch_text_indices = collate_text_indices(ti_list)
                if batch_text_indices:
                    batch_text_indices = {k: v.to(self.device) for k, v in batch_text_indices.items()}

            # 前向传播
            predictions , logits_dict= self.model(features, sectors, global_features=global_features, historical_data=historical_features, return_logits=True, dates=dates, text_indices=batch_text_indices)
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
                predictions, targets, current_weights, sample_weights, dates, is_near_limit_up, logits_dict=logits_dict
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
                # 获取并转移 is_near_limit_up 到gpu
                is_near_limit_up = batch.get('is_near_limit_up', None)
                if is_near_limit_up is not None:
                    is_near_limit_up = is_near_limit_up.to(self.device)

                # 准备目标
                targets = {}
                for i, target_name in enumerate(self.config.data.target_columns):
                    targets[target_name] = batch['targets'][:, i].to(self.device)
                dates = batch.get('date', None)

                # 前向传播
                # predictions = self.model(features, sectors, global_features=global_features)
                predictions = self.model(features, sectors, global_features=global_features,
                                         historical_data=historical_features, dates=dates)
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

        best_val_loss = getattr(self, 'best_val_loss', float('inf'))
        best_epoch = -1
        start_epoch = getattr(self, 'start_epoch', 0)

        for epoch in range(start_epoch, start_epoch + num_epochs):
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"\n{'=' * 60}")
            print(f"[{current_time}] Epoch {epoch + 1}/{num_epochs}")
            print(f"{'=' * 60}")

            # 训练
            train_losses, train_individual_losses = self.train_epoch(
                train_loader, text_indices_lookup=getattr(self, 'text_indices_lookup', None)
            )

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


        ## 计算特征重要性
        if val_loader is not None:
            self.logger.info("开始特征重要性分析...")
            # loss_weights 可以从 config.model.loss_weights 获取，或使用当前自适应权重
            current_weights = self.adaptive_weights.get_weights() if self.use_adaptive_weights else self.config.model.loss_weights
            feature_names = self.config.data.numerical_features  # 所有数值特征名称列表
            self.compute_feature_importance(
                val_loader,
                feature_names,
                loss_weights=current_weights,
                n_samples=None
                # n_samples=2000  # 可选，限制样本数以加快速度，设为 None 则使用全量验证集
            )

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
        """保存特征归一化器（兼容内存映射数据集）"""
        if not self.train_dataset:
            print("警告: 没有训练数据集，无法保存归一化器")
            return

        save_dir = self.config.training.checkpoint_dir
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, filename)

        if hasattr(self.train_dataset, 'save_scalers'):
            # 旧数据集方式
            self.train_dataset.save_scalers(save_path)
        else:
            # 内存映射数据集：保存元数据作为标准化信息
            meta = getattr(self.train_dataset, 'meta', {})
            scaler_data = {
                'meta': meta,  # 包含 feature_dim, target_dim, sector_to_idx, date_stats 等
                'numerical_features': self.config.data.numerical_features,
                'target_columns': self.config.data.target_columns,
                'sector_to_idx': meta.get('sector_to_idx', {}),
                'max_sectors_per_stock': meta.get('max_sectors_per_stock', 12),
                'date_stats': meta.get('date_stats', {}),
            }
            with open(save_path, 'wb') as f:
                pickle.dump(scaler_data, f)
            print(f"归一化器元数据已保存到: {save_path}")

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
            'num_sectors': self.model.num_sectors,
            'num_global_features': self.model.num_global_features,
            'feature_names': self.model.feature_names,
            'group_indices': self.model.group_indices,
            'model_format_version': 2,
        }, save_path)

        print(f"模型已保存到: {save_path}")

    def compute_feature_importance(self, val_loader, feature_names, loss_weights, n_samples: int = None):
        """
        使用 Permutation Importance 计算每个特征的重要性（基于验证集加权总损失）。
        返回按重要性降序排列的 dict 并保存为 CSV。
        """
        import csv
        import numpy as np
        import torch

        self.model.eval()
        device = next(self.model.parameters()).device

        # 1. 计算基准损失（不接梯度，可跨整个 val_loader）
        base_loss = 0.0
        num_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                # 只取前 n_samples 个样本，避免验证集过大耗时太久
                if n_samples is not None and num_batches * batch['features'].shape[0] >= n_samples:
                    break

                features = batch['features'].to(device)
                sectors = batch['sectors'].to(device)
                historical = batch.get('historical_features')
                if historical is not None:
                    historical = historical.to(device)
                global_feats = batch.get('global_features')
                if global_feats is not None:
                    global_feats = global_feats.to(device)

                # 构建 targets 字典（同训练）
                targets = {}
                for i, name in enumerate(self.config.data.target_columns):
                    targets[name] = batch['targets'][:, i].to(device)

                preds = self.model(features, sectors,
                                   global_features=global_feats,
                                   historical_data=historical)
                loss, _ = self.model.compute_loss(preds, targets, loss_weights)
                base_loss += loss.item()
                num_batches += 1

        base_loss /= max(num_batches, 1)
        self.logger.info(f"基准损失: {base_loss:.4f}")

        # 2. 逐特征扰动并计算损失增量
        importance = {}
        n_features = len(feature_names)
        for idx in range(n_features):
            pert_loss = 0.0
            nb = 0
            with torch.no_grad():
                for batch in val_loader:
                    if n_samples is not None and nb * batch['features'].shape[0] >= n_samples:
                        break

                    # 拷贝特征并打乱当前列
                    feat = batch['features'].clone().cpu().numpy()
                    col = feat[:, idx].copy()
                    np.random.shuffle(col)
                    feat[:, idx] = col
                    feat = torch.FloatTensor(feat).to(device)

                    sectors = batch['sectors'].to(device)
                    historical = batch.get('historical_features')
                    if historical is not None:
                        historical = historical.to(device)
                    global_feats = batch.get('global_features')
                    if global_feats is not None:
                        global_feats = global_feats.to(device)

                    targets = {}
                    for i, name in enumerate(self.config.data.target_columns):
                        targets[name] = batch['targets'][:, i].to(device)

                    preds = self.model(feat, sectors,
                                       global_features=global_feats,
                                       historical_data=historical)
                    loss, _ = self.model.compute_loss(preds, targets, loss_weights)
                    pert_loss += loss.item()
                    nb += 1

            pert_loss /= max(nb, 1)
            importance_score = pert_loss - base_loss
            importance[feature_names[idx]] = importance_score
            if (idx + 1) % 5 == 0:
                self.logger.info(f"特征重要性计算进度: {idx + 1}/{n_features}")

        # 按分数降序排列
        importance = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))

        # 保存为 CSV 文件
        checkpoint_dir = getattr(self.config.training, 'checkpoint_dir', './')
        csv_path = os.path.join(checkpoint_dir, 'feature_importance.csv')
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['feature', 'importance'])
            for feat, score in importance.items():
                writer.writerow([feat, score])
        self.logger.info(f"特征重要性已保存至: {csv_path}")

        # 打印最重要的前 20 个特征
        self.logger.info("Top 20 重要特征:")
        for i, (feat, score) in enumerate(importance.items()):
            if i >= 20:
                break
            self.logger.info(f"  {feat}: {score:.4f}")

        return importance

    def load_model(self, model_path, num_numerical_features, num_sectors, num_global_features=0):
        """加载模型并恢复训练状态"""
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)

        # 初始化模型
        fn = checkpoint.get('feature_names', None)
        gi = checkpoint.get('group_indices', None)
        tvs = checkpoint.get('text_vocab_sizes', {})
        tbw = checkpoint.get('text_bert_weights', {})
        self.initialize_model(num_numerical_features, num_sectors, num_global_features,
                              text_vocab_sizes=tvs, text_bert_weights=tbw)

        # 加载状态
        self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)

        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if 'scheduler_state_dict' in checkpoint and self.scheduler:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        # 恢复训练进度
        self.start_epoch = checkpoint.get('epoch', 0)
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))

        print(f"模型已从 {model_path} 加载 (epoch={self.start_epoch})")
