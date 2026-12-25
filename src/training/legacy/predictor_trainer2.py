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
from utils.logger import Logger


class PredictorTrainer:
    """多目标预测模型训练器"""

    def __init__(self, config, device='cuda'):
        self.config = config
        self.device = torch.device(device)
        self.logger = Logger(config.training.log_dir)
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.train_dataset = None  # 添加对训练数据集的引用

    def set_train_dataset(self, train_dataset):
        """设置训练数据集以便保存归一化器"""
        self.train_dataset = train_dataset

    def initialize_model(self, num_numerical_features, num_sectors):
        """初始化预测模型"""
        self.model = MultiTargetPredictor(
            config=self.config.model,
            num_numerical_features=num_numerical_features,
            num_sectors=num_sectors
        ).to(self.device)

        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config.training.learning_rate,
            weight_decay=self.config.training.weight_decay
        )

        if self.config.training.use_scheduler:
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.training.num_epochs
            )

        print(f"预测模型初始化完成")
        print(f"设备: {self.device}")
        print(f"参数数量: {sum(p.numel() for p in self.model.parameters()):,}")

    def train_epoch(self, train_loader):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        epoch_losses = {}

        for batch_idx, batch in enumerate(tqdm(train_loader, desc="训练")):
            # 准备数据
            features = batch['features'].to(self.device)
            sectors = batch['sectors'].to(self.device)

            # 准备目标
            targets = {}
            for i, target_name in enumerate(self.config.data.target_columns):
                targets[target_name] = batch['targets'][:, i].to(self.device)

            # 前向传播
            predictions = self.model(features, sectors)

            # 计算损失
            loss, individual_losses = self.model.compute_loss(
                predictions, targets, self.config.model.loss_weights
            )

            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.training.grad_clip)
            self.optimizer.step()

            # 记录损失
            total_loss += loss.item()
            for key, val in individual_losses.items():
                if key not in epoch_losses:
                    epoch_losses[key] = 0.0
                epoch_losses[key] += val

        # 计算平均损失
        num_batches = len(train_loader)
        avg_total_loss = total_loss / num_batches
        avg_losses = {k: v / num_batches for k, v in epoch_losses.items()}
        avg_losses['total'] = avg_total_loss

        return avg_losses

    def validate(self, val_loader):
        """验证模型"""
        self.model.eval()
        total_loss = 0
        val_losses = {}

        with torch.no_grad():
            for batch in tqdm(val_loader, desc="验证"):
                # 准备数据
                features = batch['features'].to(self.device)
                sectors = batch['sectors'].to(self.device)

                # 准备目标
                targets = {}
                for i, target_name in enumerate(self.config.data.target_columns):
                    targets[target_name] = batch['targets'][:, i].to(self.device)

                # 前向传播
                predictions = self.model(features, sectors)

                # 计算损失
                loss, individual_losses = self.model.compute_loss(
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

    def train(self, train_loader, val_loader, num_epochs=50):
        """主训练循环"""
        history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rate': []
        }

        best_val_loss = float('inf')

        for epoch in range(num_epochs):
            print(f"\n{'=' * 60}")
            print(f"Epoch {epoch + 1}/{num_epochs}")
            print(f"{'=' * 60}")

            # 训练
            train_losses = self.train_epoch(train_loader)

            # 验证
            val_losses = self.validate(val_loader)

            # 更新学习率
            if self.scheduler:
                self.scheduler.step()

            # 记录历史
            history['train_loss'].append(train_losses)
            history['val_loss'].append(val_losses)
            history['learning_rate'].append(self.optimizer.param_groups[0]['lr'])

            # 打印结果
            print(f"\n训练结果:")
            print(f"  训练损失: {train_losses['total']:.6f}")
            print(f"  验证损失: {val_losses['total']:.6f}")
            print(f"  学习率: {self.optimizer.param_groups[0]['lr']:.6f}")

            # 保存最佳模型
            if val_losses['total'] < best_val_loss:
                best_val_loss = val_losses['total']
                self.save_model(f"best_predictor_model.pth")
                # 同时保存归一化器
                if self.train_dataset:
                    self.save_scalers("predictor_scalers.pkl")
                print(f"  保存最佳模型 (验证损失: {best_val_loss:.6f})")

            # 定期保存检查点
            if (epoch + 1) % 10 == 0:
                self.save_model(f"predictor_epoch_{epoch + 1}.pth")

        # 保存最终模型
        self.save_model("final_predictor_model.pth")
        # 保存最终归一化器
        if self.train_dataset:
            self.save_scalers("predictor_scalers_final.pkl")
        return history

    def save_scalers(self, filename: str):
        """保存特征归一化器"""
        if not self.train_dataset:
            print("警告: 没有训练数据集，无法保存归一化器")
            return

        save_dir = self.config.training.checkpoint_dir
        os.makedirs(save_dir, exist_ok=True)

        save_path = os.path.join(save_dir, filename)

        # 调用数据集的方法保存归一化器
        if hasattr(self.train_dataset, 'save_scalers'):
            self.train_dataset.save_scalers(save_path)
        else:
            # 手动保存
            scaler_data = {
                'feature_scalers': getattr(self.train_dataset, 'feature_scalers', {}),
                'sector_to_idx': getattr(self.train_dataset, 'sector_to_idx', {}),
                'max_sectors_per_stock': getattr(self.train_dataset, 'max_sectors_per_stock', 0),
                'numerical_features': self.config.data.numerical_features,
                'target_columns': self.config.data.target_columns
            }
            with open(save_path, 'wb') as f:
                pickle.dump(scaler_data, f)

        print(f"归一化器已保存到: {save_path}")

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
            'num_sectors': self.model.num_sectors
        }, save_path)

        print(f"模型已保存到: {save_path}")

    def load_model(self, model_path, num_numerical_features, num_sectors):
        """加载模型"""
        checkpoint = torch.load(model_path, map_location=self.device)

        # 初始化模型
        self.initialize_model(num_numerical_features, num_sectors)

        # 加载状态
        self.model.load_state_dict(checkpoint['model_state_dict'])

        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        print(f"模型已从 {model_path} 加载")
