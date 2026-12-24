"""Shared training configuration; backtesting is outside project scope."""
from dataclasses import dataclass, field
import os
from typing import Dict, List
import torch

@dataclass
class DataConfig:
    data_dir: str = "./data"
    raw_data_path: str = "./data/raw"
    processed_data_path: str = "./data/processed"
    train_data_path: str = "./data/processed/train"
    val_data_path: str = "./data/processed/val"
    test_data_path: str = "./data/processed/test"
    batch_size: int = 32
    num_workers: int = 2

@dataclass
class ModelConfig:
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42
    predictor_hidden_dims: List[int] = field(default_factory=lambda: [256, 128, 64])
    predictor_dropout_rate: float = 0.3
    predictor_use_batch_norm: bool = True
    target_columns: List[str] = field(default_factory=list)
    sector_embedding_dim: int = 8
    lstm_hidden_size: int = 64
    attention_heads: int = 4
    cross_group_attention_heads: int = 2
    loss_weights: Dict[str, float] = field(default_factory=dict)

@dataclass
class TrainingConfig:
    # Stable artifact identity. Keep architecture code shared; versions belong
    # to configuration and run outputs.
    business_domain: str = "ranking"
    model_family: str = "default"
    model_version: str = "baseline"
    run_id: str = "local"
    learning_rate: float = 1e-4
    num_epochs: int = 100
    batch_size: int = 32
    weight_decay: float = 1e-5
    grad_clip: float = 1.0
    grad_accumulation_steps: int = 1
    early_stopping_patience: int = 20
    early_stopping_min_delta: float = 1e-4
    checkpoint_dir: str = "./output/training/checkpoints"
    log_dir: str = "./output/training/logs"
    use_wandb: bool = False
    wandb_project: str = "hephaestus_forge"

    def artifact_dir(self, phase: str, kind: str) -> str:
        """Return a versioned output path for one training lifecycle phase."""
        allowed_domains = {"recall", "ranking", "position_management"}
        allowed_phases = {"training", "inference", "evaluation"}
        if self.business_domain not in allowed_domains:
            raise ValueError(f"unsupported business_domain: {self.business_domain}")
        if phase not in allowed_phases:
            raise ValueError(f"unsupported output phase: {phase}")
        path = os.path.join(
            "output", self.business_domain, phase, kind,
            self.model_family, self.model_version, self.run_id,
        )
        os.makedirs(path, exist_ok=True)
        return path

@dataclass
class PPOConfig:
    learning_rate: float = 1e-4
    clip_epsilon: float = 0.2
    max_grad_norm: float = 0.5
    batch_size: int = 16
    mini_batch_size: int = 8
    buffer_size: int = 500
    ppo_epochs: int = 10
    entropy_coef: float = 0.1
    value_coef: float = 0.5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    top_n: int = 10
    transaction_cost: float = 0.001
    max_position: float = 0.2
    min_position: float = 0.01
    reward_weights: Dict[str, float] = field(default_factory=dict)

@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)

    def __post_init__(self):
        for path in (self.data.data_dir, self.data.raw_data_path, self.data.processed_data_path,
                     self.training.checkpoint_dir, self.training.log_dir):
            os.makedirs(path, exist_ok=True)

    def save(self, path: str):
        import yaml
        def plain(value):
            if hasattr(value, "__dataclass_fields__"):
                return {k: plain(getattr(value, k)) for k in value.__dataclass_fields__}
            if isinstance(value, dict): return {k: plain(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)): return [plain(v) for v in value]
            return value
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(plain(self), handle, allow_unicode=True, sort_keys=False)

    @classmethod
    def load(cls, path: str) -> "Config":
        import yaml
        config = cls()
        if not os.path.exists(path): return config
        with open(path, "r", encoding="utf-8") as handle: values = yaml.safe_load(handle) or {}
        for section_name, section in values.items():
            target = getattr(config, section_name, None)
            if isinstance(section, dict) and target is not None:
                for key, value in section.items():
                    if hasattr(target, key): setattr(target, key, value)
        return config
