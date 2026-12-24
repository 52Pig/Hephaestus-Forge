import torch
import time
from torch.functional import F
from train_lstm_v5 import MultiClassStockModel  # 从原文件导入模型定义
import numpy as np

class StockModelPredictor:
    def __init__(self, model_path, device="cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        self.model_info = torch.load(model_path, map_location=device)
        self.model = self._load_model()
        self.model.eval()

    def _load_model(self):
        config = self.model_info['config']
        # 创建模型时传入保存的归一化参数
        model = MultiClassStockModel(
            num_classes=config['num_classes'],
            norm_stats=config.get('norm_stats', None)
        )
        model.load_state_dict(self.model_info['model_state_dict'])
        return model.to(self.device)

    def preprocess_input(self, raw_data):
        """将原始输入转换为模型需要的张量格式"""
        features = {}

        # 整数特征
        int_features = ['code', 'year', 'month', 'day', 'hour', 'minute', 'day_of_week']
        for key in int_features:
            if key in raw_data:
                features[key] = torch.tensor([raw_data[key]], dtype=torch.long).to(self.device)

        # 浮点数特征
        float_features = ['open', 'high', 'low', 'volume',
                          'minute_sin', 'minute_cos', 'hour_sin', 'hour_cos',
                          'day_sin', 'day_cos', 'month_sin', 'month_cos']
        for key in float_features:
            if key in raw_data:
                features[key] = torch.tensor([raw_data[key]], dtype=torch.float32).to(self.device)

        return features

    def predict(self, input_data):
        """执行预测"""
        with torch.no_grad(), torch.amp.autocast(device_type=self.device.split(':')[0], dtype=torch.float16):
            logits = self.model(input_data)
            # 添加数值稳定性措施
            logits = torch.clamp(logits, min=-50, max=50)  # 防止极端值
            probs = F.softmax(logits, dim=1)

            # 检查是否有NaN
            if torch.isnan(probs).any():
                print("警告: 检测到NaN值! 使用安全回退")
                probs = torch.ones_like(probs) / probs.size(1)  # 均匀分布

        return probs.cpu().numpy()[0]


# 使用示例
if __name__ == "__main__":
    # 初始化预测器
    predictor = StockModelPredictor("stock_model.pth")

    # 模拟输入数据（实际应从API获取）
    sample_input = {
        'open': 22.41,
        'high': 22.77,
        'low': 22.0,
        'volume': 298600,
        'code': 600602,
        'year': 2025,
        'month': 8,
        'day': 6,
        'hour': 14,
        'minute': 55,
        'day_of_week': 3,
        'minute_sin': 0.5,
        'minute_cos': 0.866,
        'hour_sin': 0.0,
        'hour_cos': 1.0,
        'day_sin': 0.0,
        'day_cos': 1.0,
        'month_sin': 0.5,
        'month_cos': 0.866
    }

    # 预处理+预测
    processed_input = predictor.preprocess_input(sample_input)

    # 预热GPU
    if "cuda" in predictor.device:
        _ = predictor.predict(processed_input)

    start_time = time.time()
    probabilities = predictor.predict(processed_input)
    inference_time = (time.time() - start_time) * 1000  # 毫秒

    print(f"预测概率: {probabilities}")
    print(f"推理耗时: {inference_time:.2f}ms")
    print(f"最可能类别: {probabilities.argmax()} (概率: {probabilities.max():.4f})")

    # 打印前3个最可能的类别
    top_k = 3
    sorted_indices = np.argsort(probabilities)[::-1]
    print(f"\nTop-{top_k} 预测结果:")
    for i in range(len(sorted_indices)):
        idx = sorted_indices[i]
        prob = probabilities[idx]
        print(f"{i+1}. 类别 {idx}: {prob:.6f}")
