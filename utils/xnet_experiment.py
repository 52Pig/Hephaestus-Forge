# xnet/utils.py
# coding=utf8
"""
XNet 复现实验的公共工具（全新文件，不修改任何已有代码）。

包含：
1. set_seed        —— 统一随机种子，保证实验可复现；
2. get_device      —— 自动选择 cuda / cpu；
3. standardize     —— 只用训练段统计量做 z-score，避免未来信息泄漏；
4. regression_metrics —— 论文所有表格用的 MSE / RMSE / MAE；
5. train_regression  —— 论文函数逼近实验的通用 Adam 全批训练循环，
                        含可选的验证集早停（默认关闭，见函数内说明）；
6. count_params    —— 参数量统计，用于"参数量对齐"的公平比较；
7. format_table    —— 把结果打印成论文风格的对照表。

论文的训练协议（4.1 节 / 附录 B.1）：全部用 Adam，各架构使用相同超参
以隔离"函数逼近器选择"这一单一变量；数据集规模小（8000 训练点量级），
因此这里默认全批梯度下降，与论文一致。
"""
import math
import random
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

def set_seed(seed: int = 42) -> None:
    """统一随机种子。cudnn 的 deterministic 只在 CUDA 可用时设置。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer_cuda: bool = True) -> torch.device:
    """优先 CUDA，不可用则回落 CPU。"""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def count_params(model: nn.Module) -> int:
    """可训练参数量，用于论文"参数量对齐"的公平比较。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def standardize(
    x_fit: torch.Tensor,
    *others: torch.Tensor,
) -> Tuple[torch.Tensor, ...]:
    """
    按 x_fit 的均值/标准差做 z-score 标准化，并用同一组统计量变换 others。

    XNet 的基函数中心默认铺在 μ ~ U(-1, 1)，因此输入必须落在同一量级，
    否则大量基函数落在无数据区域而失效 —— exp4 曾因输入范围为
    [0.02, 1.81]（均值 1.24）导致 XNet 反而输给 KAN。

    统计量只从 x_fit（训练段）计算。时序数据必须如此，否则测试段的
    均值/方差会泄漏进训练，属于未来信息泄漏。

    Returns:
        (x_fit_std, *others_std)
    """
    mu = x_fit.mean(dim=0, keepdim=True)
    sd = x_fit.std(dim=0, keepdim=True).clamp(min=1e-8)
    return ((x_fit - mu) / sd,) + tuple((o - mu) / sd for o in others)


@torch.no_grad()
def regression_metrics(pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    """
    论文所有表格使用的三个指标（Table 3/5/6/7/11）。

    注意 RMSE 一栏：论文表格里 RMSE 与 sqrt(MSE) 并不总是一致
    （例如 Table 3 的 XNet 行 MSE=8.99e-08 而 RMSE=3.00e-04，
    sqrt(8.99e-08)=3.00e-04 吻合；但部分行不吻合，疑为作者笔误）。
    这里严格按定义计算 RMSE = sqrt(MSE)。
    """
    diff = pred - target
    mse = torch.mean(diff ** 2).item()
    mae = torch.mean(diff.abs()).item()
    return {"mse": mse, "rmse": math.sqrt(max(mse, 0.0)), "mae": mae}


def train_regression(
    model: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    epochs: int = 2000,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    x_test: Optional[torch.Tensor] = None,
    y_test: Optional[torch.Tensor] = None,
    log_every: int = 0,
    grad_clip: Optional[float] = None,
    tag: str = "",
    x_val: Optional[torch.Tensor] = None,
    y_val: Optional[torch.Tensor] = None,
    early_stop_patience: int = 0,
    early_stop_every: int = 50,
    early_stop_metric: Optional[Callable[[torch.Tensor, torch.Tensor], float]] = None,
    early_stop_mode: str = "min",
) -> Dict[str, object]:
    """
    论文函数逼近实验的通用 Adam 全批训练循环。

    与论文一致的部分：Adam 优化器、MSE 损失、各架构共用同一套超参。
    返回训练耗时（论文 Table 5/6/7 的 Time(s) 一栏）与最终指标。

    Args:
        model:  待训练模型
        x_train / y_train: 训练数据，形状 [n, in_dim] / [n, out_dim]
        epochs: 迭代轮数（全批，因此 epoch == step）
        lr:     Adam 学习率
        x_test / y_test: 可选测试集，给出则同时返回 test 指标
        log_every: >0 时每隔该轮数打印一次训练损失
        grad_clip: 梯度裁剪阈值，None 表示不裁剪
        tag:    日志前缀，便于多模型对比时区分
        x_val / y_val: 可选**验证集**，仅用于早停。必须与 test 独立 ——
                用 test 早停等于用测试集选模型，属于信息泄漏。
        early_stop_patience: >0 且给出验证集时启用早停。连续该次数的验证
                评估都没有改进则停止，并回滚到验证指标最优的权重。
        early_stop_every: 每隔多少轮评估一次验证指标（默认 50）。
        early_stop_metric: 早停判据，签名 (pred, target) -> float。
                None 表示用验证 MSE。**低信噪比场景必须传入真正关心的指标**，
                见下方说明。
        early_stop_mode: "min" 表示指标越小越好（MSE），"max" 表示越大越好
                （IC / RankIC）。

    早停不是论文协议的一部分（论文未说明是否早停），因此默认关闭，
    以保证 exp1-exp3 的复现保真度。但在低信噪比数据上它是必需的：
    exp4/exp5 实测中训练损失持续下降而测试指标早已回升，
    最终胜负完全由停止时机决定，见两个脚本的文件头。

    重要：**用验证 MSE 早停在极低信噪比下会失效。** exp5 实测（snr=0.1），
    XNet 的验证 MSE 在 ep=0 即达最低点 7.63 而后单调升到 8.97，但测试
    RankIC 同期从 0.51 持续升到 0.59 —— 按 MSE 早停会回滚到几乎未训练的
    模型（RankIC 0.335 vs 不早停的 0.672）。原因是 MSE 被噪声方差主导
    （噪声方差 6.76，信号方差仅 0.75），拟合噪声导致的 MSE 上升掩盖了
    排序质量的改善。而验证 RankIC 与测试 RankIC 同向变化（0.108→0.157）。
    因此量化场景应传 early_stop_metric=RankIC + early_stop_mode="max"。

    Returns:
        dict，含 train/test 指标、耗时、参数量、损失曲线；
        启用早停时另含 stopped_epoch / best_val
    """
    device = next(model.parameters()).device
    x_train = x_train.to(device)
    y_train = y_train.to(device)
    if x_test is not None:
        x_test = x_test.to(device)
        y_test = y_test.to(device)

    use_early_stop = early_stop_patience > 0 and x_val is not None and y_val is not None
    if use_early_stop:
        x_val = x_val.to(device)
        y_val = y_val.to(device)
        if early_stop_mode not in ("min", "max"):
            raise ValueError(f"early_stop_mode 只能是 'min' 或 'max'，收到 {early_stop_mode!r}")
    maximize = early_stop_mode == "max"
    best_val = -float("inf") if maximize else float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None
    bad_evals = 0
    stopped_epoch = epochs

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    history: List[float] = []

    # CUDA 计时需同步，否则测到的是 kernel 下发时间而非真实执行时间
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    model.train()
    for ep in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        pred = model(x_train)
        loss = loss_fn(pred, y_train)
        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        loss_val = loss.item()
        history.append(loss_val)

        if not math.isfinite(loss_val):
            print(f"  [{tag}] 第 {ep} 轮损失为 {loss_val}，训练发散，提前终止")
            break

        if log_every and (ep % log_every == 0 or ep == epochs - 1):
            print(f"  [{tag}] epoch {ep:>6d}  train_mse={loss_val:.6e}")

        # 验证集早停：只看 val，绝不看 test
        if use_early_stop and (ep % early_stop_every == 0 or ep == epochs - 1):
            model.eval()
            with torch.no_grad():
                val_pred = model(x_val)
                if early_stop_metric is None:
                    val_score = float(loss_fn(val_pred, y_val))
                else:
                    val_score = float(early_stop_metric(val_pred, y_val))
            model.train()

            improved = val_score > best_val if maximize else val_score < best_val
            if improved and math.isfinite(val_score):
                best_val = val_score
                bad_evals = 0
                # 回滚需要的最优权重快照（detach + clone，避免共享显存）
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad_evals += 1
                if bad_evals >= early_stop_patience:
                    stopped_epoch = ep + 1
                    if log_every:
                        print(f"  [{tag}] 第 {ep} 轮触发早停，"
                              f"回滚到 val_score={best_val:.6e} 的权重")
                    break

    if use_early_stop and best_state is not None:
        model.load_state_dict(best_state)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    model.eval()
    with torch.no_grad():
        train_metrics = regression_metrics(model(x_train), y_train)
        test_metrics = None
        if x_test is not None:
            test_metrics = regression_metrics(model(x_test), y_test)

    result: Dict[str, object] = {
        "train": train_metrics,
        "test": test_metrics,
        "time_s": elapsed,
        "params": count_params(model),
        "history": history,
    }
    if use_early_stop:
        result["stopped_epoch"] = stopped_epoch
        result["best_val"] = best_val
    return result


def format_table(
    rows: Sequence[Dict[str, object]],
    columns: Sequence[Tuple[str, str]],
) -> str:
    """
    把结果格式化成论文风格的对照表。

    Args:
        rows:    每行一个 dict
        columns: [(dict 的 key, 表头显示名), ...]

    数值列自动用科学计数法（论文表格惯例），字符串列左对齐。
    """
    headers = [disp for _, disp in columns]
    body: List[List[str]] = []
    for row in rows:
        line = []
        for key, _ in columns:
            v = row.get(key, "")
            if isinstance(v, float):
                line.append(f"{v:.4e}" if (v != 0 and abs(v) < 1e-2) else f"{v:.4f}")
            else:
                line.append(str(v))
        body.append(line)

    widths = [
        max(len(headers[i]), max((len(r[i]) for r in body), default=0))
        for i in range(len(headers))
    ]
    sep = "  ".join("-" * w for w in widths)
    out = ["  ".join(h.ljust(widths[i]) for i, h in enumerate(headers)), sep]
    out += ["  ".join(r[i].ljust(widths[i]) for i in range(len(r))) for r in body]
    return "\n".join(out)
