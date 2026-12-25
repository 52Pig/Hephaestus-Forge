#coding=utf8

"""
模型管理器 - 管理模型的加载、保存和版本控制
"""
import torch
import os
import json
import shutil
import numpy as np
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
import pickle

from config import Config
from src.recall.models.multi_target.multi_target_predictor import MultiTargetPredictor
from src.position_manage.models.portfolio.portfolio_optimizer import PPOPortfolioOptimizer


class ModelManager:
    """模型管理器"""

    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device(config.model.device)

        # 创建模型目录
        self.model_dir = config.training.checkpoint_dir
        os.makedirs(self.model_dir, exist_ok=True)

        # 模型版本管理
        self.versions = []
        self.current_version = None

    def create_model_version(self, version_name: Optional[str] = None) -> str:
        """创建模型版本"""
        if version_name is None:
            version_name = datetime.now().strftime('%Y%m%d_%H%M%S')

        version_dir = os.path.join(self.model_dir, version_name)
        os.makedirs(version_dir, exist_ok=True)

        self.versions.append(version_name)
        self.current_version = version_name

        print(f"Created model version: {version_name}")
        return version_name

    def save_models(self, predictor: MultiTargetPredictor, portfolio: PPOPortfolioOptimizer,
                    predictor_stats: Dict[str, Any], portfolio_stats: Dict[str, Any],
                    version_name: Optional[str] = None) -> str:
        """
        保存模型

        Args:
            predictor: 预测模型
            portfolio: 仓位优化模型
            predictor_stats: 预测模型统计信息
            portfolio_stats: 仓位优化模型统计信息
            version_name: 版本名称

        Returns:
            保存的版本路径
        """
        if version_name is None:
            version_name = self.create_model_version()

        version_dir = os.path.join(self.model_dir, version_name)

        # 保存预测模型
        predictor_path = os.path.join(version_dir, 'predictor.pth')
        torch.save({
            'model_state_dict': predictor.state_dict(),
            'config': self.config.model,
            'stats': predictor_stats,
            'num_numerical_features': predictor.num_numerical_features,
            'num_sectors': predictor.num_sectors,
            'version': version_name,
            'timestamp': datetime.now().isoformat()
        }, predictor_path)

        # 保存仓位优化模型
        portfolio_path = os.path.join(version_dir, 'portfolio.pth')
        torch.save({
            'model_state_dict': portfolio.state_dict(),
            'config': self.config,
            'stats': portfolio_stats,
            'state_dim': portfolio.state_dim,
            'action_dim': portfolio.action_dim,
            'version': version_name,
            'timestamp': datetime.now().isoformat()
        }, portfolio_path)

        # 保存配置
        config_path = os.path.join(version_dir, 'config.json')
        self.config.save(config_path)

        print(f"Models saved to version: {version_name}")
        return version_name

    def load_models(self, version_name: str, load_predictor: bool = True,
                    load_portfolio: bool = True) -> Tuple[
        Optional[MultiTargetPredictor], Optional[PPOPortfolioOptimizer]]:
        """
        加载模型

        Args:
            version_name: 版本名称
            load_predictor: 是否加载预测模型
            load_portfolio: 是否加载仓位优化模型

        Returns:
            (预测模型, 仓位优化模型)
        """
        version_dir = os.path.join(self.model_dir, version_name)

        if not os.path.exists(version_dir):
            raise FileNotFoundError(f"Model version not found: {version_name}")

        predictor = None
        portfolio = None

        if load_predictor:
            predictor_path = os.path.join(version_dir, 'predictor.pth')
            if os.path.exists(predictor_path):
                checkpoint = torch.load(predictor_path, map_location=self.device)

                predictor = MultiTargetPredictor(
                    config=checkpoint['config'],
                    num_numerical_features=checkpoint['num_numerical_features'],
                    num_sectors=checkpoint['num_sectors']
                )
                predictor.load_state_dict(checkpoint['model_state_dict'])
                predictor.to(self.device)
                print(f"Loaded predictor from version: {version_name}")

        if load_portfolio:
            portfolio_path = os.path.join(version_dir, 'portfolio.pth')
            if os.path.exists(portfolio_path):
                checkpoint = torch.load(portfolio_path, map_location=self.device)

                portfolio = PPOPortfolioOptimizer(
                    state_dim=checkpoint['state_dim'],
                    action_dim=checkpoint['action_dim'],
                    config=checkpoint['config'].model,
                    ppo_config=checkpoint['config'].ppo
                )
                portfolio.load_state_dict(checkpoint['model_state_dict'])
                portfolio.to(self.device)
                print(f"Loaded portfolio optimizer from version: {version_name}")

        self.current_version = version_name
        return predictor, portfolio

    def load_latest_models(self) -> Tuple[Optional[MultiTargetPredictor], Optional[PPOPortfolioOptimizer]]:
        """加载最新模型"""
        if not self.versions:
            self._scan_versions()

        if not self.versions:
            return None, None

        latest_version = sorted(self.versions)[-1]
        return self.load_models(latest_version)

    def _scan_versions(self):
        """扫描所有版本"""
        if not os.path.exists(self.model_dir):
            return

        for item in os.listdir(self.model_dir):
            item_path = os.path.join(self.model_dir, item)
            if os.path.isdir(item_path):
                # 检查是否包含模型文件
                has_predictor = os.path.exists(os.path.join(item_path, 'predictor.pth'))
                has_portfolio = os.path.exists(os.path.join(item_path, 'portfolio.pth'))

                if has_predictor or has_portfolio:
                    self.versions.append(item)

        print(f"Found {len(self.versions)} model versions")

    def get_version_info(self, version_name: str) -> Dict[str, Any]:
        """获取版本信息"""
        version_dir = os.path.join(self.model_dir, version_name)

        info = {
            'version': version_name,
            'directory': version_dir,
            'exists': os.path.exists(version_dir),
            'files': [],
            'stats': {}
        }

        if not info['exists']:
            return info

        # 列出文件
        info['files'] = os.listdir(version_dir)

        # 加载统计信息
        predictor_path = os.path.join(version_dir, 'predictor.pth')
        if os.path.exists(predictor_path):
            checkpoint = torch.load(predictor_path, map_location='cpu')
            info['predictor_stats'] = checkpoint.get('stats', {})

        portfolio_path = os.path.join(version_dir, 'portfolio.pth')
        if os.path.exists(portfolio_path):
            checkpoint = torch.load(portfolio_path, map_location='cpu')
            info['portfolio_stats'] = checkpoint.get('stats', {})

        return info

    def list_versions(self) -> List[Dict[str, Any]]:
        """列出所有版本"""
        versions_info = []

        for version in sorted(self.versions, reverse=True):
            info = self.get_version_info(version)
            versions_info.append(info)

        return versions_info

    def delete_version(self, version_name: str):
        """删除版本"""
        version_dir = os.path.join(self.model_dir, version_name)

        if os.path.exists(version_dir):
            shutil.rmtree(version_dir)
            if version_name in self.versions:
                self.versions.remove(version_name)
            print(f"Deleted model version: {version_name}")
        else:
            print(f"Version not found: {version_name}")

    def export_model(self, version_name: str, export_dir: str):
        """导出模型"""
        version_dir = os.path.join(self.model_dir, version_name)

        if not os.path.exists(version_dir):
            raise FileNotFoundError(f"Version not found: {version_name}")

        # 创建导出目录
        os.makedirs(export_dir, exist_ok=True)

        # 复制文件
        for filename in ['predictor.pth', 'portfolio.pth', 'config.json']:
            src = os.path.join(version_dir, filename)
            dst = os.path.join(export_dir, filename)

            if os.path.exists(src):
                shutil.copy2(src, dst)

        # 创建说明文件
        readme_content = f"""
        A股深度强化学习量化交易模型
        版本: {version_name}
        导出时间: {datetime.now().isoformat()}

        包含文件:
        1. predictor.pth - 多目标预测模型
        2. portfolio.pth - PPO仓位优化模型
        3. config.json - 模型配置

        使用方法:
        1. 使用ModelManager加载模型
        2. 或直接使用torch.load加载模型权重
        """

        with open(os.path.join(export_dir, 'README.md'), 'w') as f:
            f.write(readme_content)

        print(f"Model exported to: {export_dir}")

    def create_model_summary(self, version_name: str) -> Dict[str, Any]:
        """创建模型摘要"""
        info = self.get_version_info(version_name)

        summary = {
            'version': version_name,
            'created_at': info.get('predictor_stats', {}).get('timestamp', 'Unknown'),
            'has_predictor': 'predictor.pth' in info['files'],
            'has_portfolio': 'portfolio.pth' in info['files'],
            'predictor_stats': info.get('predictor_stats', {}),
            'portfolio_stats': info.get('portfolio_stats', {})
        }

        return summary

    def save_training_history(self, history: Dict[str, Any], version_name: Optional[str] = None):
        """保存训练历史"""
        if version_name is None:
            version_name = self.current_version

        if version_name is None:
            raise ValueError("No version specified")

        version_dir = os.path.join(self.model_dir, version_name)
        history_path = os.path.join(version_dir, 'training_history.pkl')

        with open(history_path, 'wb') as f:
            pickle.dump(history, f)

        print(f"Training history saved for version: {version_name}")

    def load_training_history(self, version_name: str) -> Dict[str, Any]:
        """加载训练历史"""
        version_dir = os.path.join(self.model_dir, version_name)
        history_path = os.path.join(version_dir, 'training_history.pkl')

        if not os.path.exists(history_path):
            return {}

        with open(history_path, 'rb') as f:
            history = pickle.load(f)

        return history
