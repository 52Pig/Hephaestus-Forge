#coding=utf8

"""
工具函数模块 - 通用工具函数
"""
import os
import json
import pickle
import random
import numpy as np
import pandas as pd
import torch
from typing import Dict, List, Tuple, Optional, Any, Union
from datetime import datetime, timedelta
import hashlib


def set_seed(seed: int = 42):
    """设置随机种子以保证可重复性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(use_gpu: bool = True) -> torch.device:
    """获取可用的设备"""
    if use_gpu and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Using CPU")
    return device


def save_checkpoint(state: Dict, filename: str):
    """保存模型检查点"""
    torch.save(state, filename)
    print(f"Checkpoint saved to {filename}")


def load_checkpoint(filename: str, device: torch.device) -> Dict:
    """加载模型检查点"""
    checkpoint = torch.load(filename, map_location=device)
    print(f"Checkpoint loaded from {filename}")
    return checkpoint


def save_dict_to_json(data: Dict, filename: str):
    """保存字典到JSON文件"""
    with open(filename, 'w') as f:
        json.dump(data, f, indent=2, default=str)
    print(f"Data saved to {filename}")


def load_dict_from_json(filename: str) -> Dict:
    """从JSON文件加载字典"""
    with open(filename, 'r') as f:
        data = json.load(f)
    print(f"Data loaded from {filename}")
    return data


def save_pickle(data: Any, filename: str):
    """保存数据到pickle文件"""
    with open(filename, 'wb') as f:
        pickle.dump(data, f)
    print(f"Data saved to {filename}")


def load_pickle(filename: str) -> Any:
    """从pickle文件加载数据"""
    with open(filename, 'rb') as f:
        data = pickle.load(f)
    print(f"Data loaded from {filename}")
    return data


def create_directory(dir_path: str):
    """创建目录（如果不存在）"""
    os.makedirs(dir_path, exist_ok=True)
    print(f"Directory created: {dir_path}")


def get_file_hash(filename: str) -> str:
    """计算文件的MD5哈希值"""
    hash_md5 = hashlib.md5()
    with open(filename, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def format_time(seconds: float) -> str:
    """格式化时间（秒转换为易读格式）"""
    if seconds < 60:
        return f"{seconds:.1f} seconds"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f} minutes"
    elif seconds < 86400:
        hours = seconds / 3600
        return f"{hours:.1f} hours"
    else:
        days = seconds / 86400
        return f"{days:.1f} days"


def calculate_elapsed_time(start_time: datetime) -> str:
    """计算经过的时间"""
    elapsed = datetime.now() - start_time
    return format_time(elapsed.total_seconds())


def normalize_array(arr: np.ndarray, method: str = 'minmax') -> np.ndarray:
    """归一化数组"""
    if method == 'minmax':
        min_val = np.min(arr)
        max_val = np.max(arr)
        if max_val - min_val == 0:
            return np.zeros_like(arr)
        return (arr - min_val) / (max_val - min_val)

    elif method == 'zscore':
        mean_val = np.mean(arr)
        std_val = np.std(arr)
        if std_val == 0:
            return np.zeros_like(arr)
        return (arr - mean_val) / std_val

    elif method == 'robust':
        median_val = np.median(arr)
        iqr_val = np.percentile(arr, 75) - np.percentile(arr, 25)
        if iqr_val == 0:
            return np.zeros_like(arr)
        return (arr - median_val) / iqr_val

    else:
        raise ValueError(f"Unknown normalization method: {method}")


def denormalize_array(arr: np.ndarray, original_arr: np.ndarray, method: str = 'minmax') -> np.ndarray:
    """反归一化数组"""
    if method == 'minmax':
        min_val = np.min(original_arr)
        max_val = np.max(original_arr)
        return arr * (max_val - min_val) + min_val

    elif method == 'zscore':
        mean_val = np.mean(original_arr)
        std_val = np.std(original_arr)
        return arr * std_val + mean_val

    elif method == 'robust':
        median_val = np.median(original_arr)
        iqr_val = np.percentile(original_arr, 75) - np.percentile(original_arr, 25)
        return arr * iqr_val + median_val

    else:
        raise ValueError(f"Unknown denormalization method: {method}")


def split_data(data: np.ndarray, ratios: List[float] = [0.7, 0.15, 0.15]) -> List[np.ndarray]:
    """分割数据"""
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("Ratios must sum to 1.0")

    n = len(data)
    indices = np.arange(n)
    np.random.shuffle(indices)

    splits = []
    start_idx = 0

    for ratio in ratios:
        end_idx = start_idx + int(n * ratio)
        splits.append(data[indices[start_idx:end_idx]])
        start_idx = end_idx

    return splits


def create_lagged_features(data: np.ndarray, n_lags: int) -> Tuple[np.ndarray, np.ndarray]:
    """创建滞后特征"""
    X, y = [], []

    for i in range(n_lags, len(data)):
        X.append(data[i - n_lags:i])
        y.append(data[i])

    return np.array(X), np.array(y)


def calculate_ema(data: np.ndarray, window: int) -> np.ndarray:
    """计算指数移动平均"""
    if len(data) < window:
        return np.zeros_like(data)

    alpha = 2 / (window + 1)
    ema = np.zeros_like(data, dtype=float)

    # 初始值为SMA
    ema[window - 1] = np.mean(data[:window])

    for i in range(window, len(data)):
        ema[i] = alpha * data[i] + (1 - alpha) * ema[i - 1]

    return ema


def calculate_rsi(data: np.ndarray, window: int = 14) -> np.ndarray:
    """计算相对强弱指数"""
    if len(data) < window + 1:
        return np.zeros_like(data)

    delta = np.diff(data)
    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)

    avg_gain = np.zeros_like(data)
    avg_loss = np.zeros_like(data)

    avg_gain[window] = np.mean(gain[:window])
    avg_loss[window] = np.mean(loss[:window])

    for i in range(window + 1, len(data)):
        avg_gain[i] = (avg_gain[i - 1] * (window - 1) + gain[i - 1]) / window
        avg_loss[i] = (avg_loss[i - 1] * (window - 1) + loss[i - 1]) / window

    rs = avg_gain / (avg_loss + 1e-10)
    rsi = 100 - 100 / (1 + rs)

    # 填充前面的值
    rsi[:window] = 50

    return rsi


def calculate_macd(data: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray]:
    """计算MACD"""
    if len(data) < slow + signal:
        return np.zeros_like(data), np.zeros_like(data), np.zeros_like(data)

    ema_fast = calculate_ema(data, fast)
    ema_slow = calculate_ema(data, slow)

    macd_line = ema_fast - ema_slow
    signal_line = calculate_ema(macd_line, signal)
    macd_hist = macd_line - signal_line

    return macd_line, signal_line, macd_hist


def calculate_bollinger_bands(data: np.ndarray, window: int = 20, num_std: float = 2) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray]:
    """计算布林带"""
    if len(data) < window:
        return np.zeros_like(data), np.zeros_like(data), np.zeros_like(data)

    sma = np.zeros_like(data)
    upper = np.zeros_like(data)
    lower = np.zeros_like(data)

    for i in range(window - 1, len(data)):
        window_data = data[i - window + 1:i + 1]
        sma[i] = np.mean(window_data)
        std = np.std(window_data)
        upper[i] = sma[i] + num_std * std
        lower[i] = sma[i] - num_std * std

    return upper, sma, lower


def calculate_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, window: int = 14) -> np.ndarray:
    """计算平均真实波幅"""
    if len(high) < window:
        return np.zeros_like(high)

    tr = np.zeros_like(high)
    tr[0] = high[0] - low[0]

    for i in range(1, len(high)):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i - 1])
        lc = abs(low[i] - close[i - 1])
        tr[i] = max(hl, hc, lc)

    atr = np.zeros_like(high)
    atr[window - 1] = np.mean(tr[:window])

    for i in range(window, len(high)):
        atr[i] = (atr[i - 1] * (window - 1) + tr[i]) / window

    return atr


def calculate_obv(close: np.ndarray, volume: np.ndarray) -> np.ndarray:
    """计算能量潮"""
    if len(close) != len(volume):
        raise ValueError("Close and volume must have same length")

    obv = np.zeros_like(close)
    obv[0] = volume[0]

    for i in range(1, len(close)):
        if close[i] > close[i - 1]:
            obv[i] = obv[i - 1] + volume[i]
        elif close[i] < close[i - 1]:
            obv[i] = obv[i - 1] - volume[i]
        else:
            obv[i] = obv[i - 1]

    return obv


def create_technical_indicators(prices: np.ndarray, volumes: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """创建技术指标"""
    indicators = {}

    # 移动平均
    for window in [5, 10, 20, 50, 200]:
        if len(prices) >= window:
            sma = np.convolve(prices, np.ones(window) / window, mode='same')
            indicators[f'SMA_{window}'] = sma

    # RSI
    if len(prices) >= 15:
        indicators['RSI'] = calculate_rsi(prices)

    # MACD
    if len(prices) >= 35:
        macd_line, signal_line, macd_hist = calculate_macd(prices)
        indicators['MACD'] = macd_line
        indicators['MACD_Signal'] = signal_line
        indicators['MACD_Hist'] = macd_hist

    # 布林带
    if len(prices) >= 20:
        upper, middle, lower = calculate_bollinger_bands(prices)
        indicators['BB_Upper'] = upper
        indicators['BB_Middle'] = middle
        indicators['BB_Lower'] = lower
        indicators['BB_Width'] = (upper - lower) / middle

    # 成交量指标
    if volumes is not None:
        if len(volumes) >= 20:
            volume_sma = np.convolve(volumes, np.ones(20) / 20, mode='same')
            indicators['Volume_SMA'] = volume_sma
            indicators['Volume_Ratio'] = volumes / (volume_sma + 1e-10)

    return indicators


def detect_anomalies(data: np.ndarray, method: str = 'zscore', threshold: float = 3.0) -> np.ndarray:
    """检测异常值"""
    if method == 'zscore':
        z_scores = np.abs((data - np.mean(data)) / (np.std(data) + 1e-10))
        anomalies = z_scores > threshold

    elif method == 'iqr':
        q1 = np.percentile(data, 25)
        q3 = np.percentile(data, 75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        anomalies = (data < lower_bound) | (data > upper_bound)

    else:
        raise ValueError(f"Unknown anomaly detection method: {method}")

    return anomalies


def fill_missing_values(data: np.ndarray, method: str = 'linear') -> np.ndarray:
    """填充缺失值"""
    if not np.any(np.isnan(data)):
        return data

    if method == 'linear':
        # 线性插值
        indices = np.arange(len(data))
        mask = ~np.isnan(data)
        return np.interp(indices, indices[mask], data[mask])

    elif method == 'forward':
        # 前向填充
        return pd.Series(data).fillna(method='ffill').values

    elif method == 'backward':
        # 后向填充
        return pd.Series(data).fillna(method='bfill').values

    elif method == 'mean':
        # 均值填充
        mean_val = np.nanmean(data)
        return np.where(np.isnan(data), mean_val, data)

    elif method == 'median':
        # 中位数填充
        median_val = np.nanmedian(data)
        return np.where(np.isnan(data), median_val, data)

    else:
        raise ValueError(f"Unknown fill method: {method}")


def calculate_rolling_statistics(data: np.ndarray, window: int,
                                 statistics: List[str] = ['mean', 'std', 'min', 'max']) -> Dict[str, np.ndarray]:
    """计算滚动统计量"""
    results = {}

    for stat in statistics:
        if stat == 'mean':
            results['rolling_mean'] = np.convolve(data, np.ones(window) / window, mode='same')
        elif stat == 'std':
            # 手动计算滚动标准差
            rolling_std = np.zeros_like(data)
            for i in range(window - 1, len(data)):
                rolling_std[i] = np.std(data[i - window + 1:i + 1])
            results['rolling_std'] = rolling_std
        elif stat == 'min':
            rolling_min = np.zeros_like(data)
            for i in range(window - 1, len(data)):
                rolling_min[i] = np.min(data[i - window + 1:i + 1])
            results['rolling_min'] = rolling_min
        elif stat == 'max':
            rolling_max = np.zeros_like(data)
            for i in range(window - 1, len(data)):
                rolling_max[i] = np.max(data[i - window + 1:i + 1])
            results['rolling_max'] = rolling_max
        elif stat == 'skew':
            from scipy.stats import skew
            rolling_skew = np.zeros_like(data)
            for i in range(window - 1, len(data)):
                rolling_skew[i] = skew(data[i - window + 1:i + 1])
            results['rolling_skew'] = rolling_skew
        elif stat == 'kurtosis':
            from scipy.stats import kurtosis
            rolling_kurt = np.zeros_like(data)
            for i in range(window - 1, len(data)):
                rolling_kurt[i] = kurtosis(data[i - window + 1:i + 1])
            results['rolling_kurtosis'] = rolling_kurt

    return results


def compute_feature_importance(model, feature_names: List[str],
                               X: np.ndarray, y: np.ndarray,
                               method: str = 'permutation',
                               n_repeats: int = 10) -> Dict[str, float]:
    """计算特征重要性"""
    if method == 'permutation':
        from sklearn.metrics import mean_squared_error

        baseline_score = mean_squared_error(y, model.predict(X))
        importances = {}

        for i, feature_name in enumerate(feature_names):
            X_permuted = X.copy()
            np.random.shuffle(X_permuted[:, i])
            permuted_score = mean_squared_error(y, model.predict(X_permuted))
            importances[feature_name] = baseline_score - permuted_score

        return importances

    elif method == 'shap':
        try:
            import shap
            explainer = shap.Explainer(model, X)
            shap_values = explainer(X)

            importances = {}
            for i, feature_name in enumerate(feature_names):
                importances[feature_name] = np.abs(shap_values.values[:, i]).mean()

            return importances
        except ImportError:
            print("SHAP not installed. Using permutation importance instead.")
            return compute_feature_importance(model, feature_names, X, y, 'permutation')

    else:
        raise ValueError(f"Unknown importance method: {method}")


def optimize_hyperparameters(model_class, param_grid: Dict[str, List],
                             X_train: np.ndarray, y_train: np.ndarray,
                             X_val: np.ndarray, y_val: np.ndarray,
                             metric: callable) -> Dict[str, Any]:
    """超参数优化"""
    from itertools import product

    best_score = float('-inf')
    best_params = None
    best_model = None

    # 生成所有参数组合
    param_combinations = list(product(*param_grid.values()))

    for params in param_combinations:
        param_dict = dict(zip(param_grid.keys(), params))

        # 创建并训练模型
        model = model_class(**param_dict)
        model.fit(X_train, y_train)

        # 评估模型
        y_pred = model.predict(X_val)
        score = metric(y_val, y_pred)

        # 更新最佳结果
        if score > best_score:
            best_score = score
            best_params = param_dict
            best_model = model

    return {
        'best_score': best_score,
        'best_params': best_params,
        'best_model': best_model
    }


def create_cross_validation_folds(data: np.ndarray, n_folds: int = 5) -> List[Tuple[np.ndarray, np.ndarray]]:
    """创建交叉验证折叠"""
    fold_size = len(data) // n_folds
    folds = []

    for i in range(n_folds):
        start_idx = i * fold_size
        end_idx = (i + 1) * fold_size if i < n_folds - 1 else len(data)

        val_indices = np.arange(start_idx, end_idx)
        train_indices = np.concatenate([np.arange(0, start_idx), np.arange(end_idx, len(data))])

        folds.append((train_indices, val_indices))

    return folds


def calculate_class_weights(y: np.ndarray) -> Dict[int, float]:
    """计算类别权重（用于不平衡数据集）"""
    unique, counts = np.unique(y, return_counts=True)
    total = len(y)

    weights = {}
    for class_label, count in zip(unique, counts):
        weights[class_label] = total / (len(unique) * count)

    return weights


def create_time_based_split(data: pd.DataFrame, date_column: str,
                            train_ratio: float = 0.7, val_ratio: float = 0.15) -> Tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """创建基于时间的分割"""
    data = data.sort_values(date_column)

    n = len(data)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    train_data = data.iloc[:train_end]
    val_data = data.iloc[train_end:val_end]
    test_data = data.iloc[val_end:]

    return train_data, val_data, test_data


def calculate_confidence_interval(data: np.ndarray, confidence: float = 0.95) -> Tuple[float, float]:
    """计算置信区间"""
    n = len(data)
    mean = np.mean(data)
    std = np.std(data)

    # Z分数（对于大样本使用正态分布）
    from scipy import stats
    if n >= 30:
        z = stats.norm.ppf((1 + confidence) / 2)
    else:
        z = stats.t.ppf((1 + confidence) / 2, n - 1)

    margin = z * std / np.sqrt(n)

    return mean - margin, mean + margin