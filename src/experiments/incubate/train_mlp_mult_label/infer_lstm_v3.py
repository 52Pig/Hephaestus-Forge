import torch
import time


class StockModelPredictor:
    def __init__(self, model_path, device="cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        self.model_info = torch.load(model_path, map_location=device)
        self.model = self._load_model()
        self.model.eval()  # 设置为评估模式

    def _load_model(self):
        from train_lstm_v3 import MultiClassStockModel  # 从原文件导入模型定义
        config = self.model_info['config']
        model = MultiClassStockModel(num_classes=config['num_classes'])
        model.load_state_dict(self.model_info['model_state_dict'])
        return model.to(self.device)

    def preprocess_input(self, raw_data):
        """将原始输入转换为模型需要的张量格式"""
        features = {}

        # 整数特征 - 使用 long 类型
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
        """执行预测（确保输入已预处理）"""
        with torch.no_grad(), torch.amp.autocast(device_type=self.device.split(':')[0], dtype=torch.float16):
            logits = self.model(input_data)
            probs = torch.softmax(logits, dim=1)
        return probs.cpu().numpy()[0]  # 返回numpy数组


# 使用示例
if __name__ == "__main__":
    # 初始化预测器
    predictor = StockModelPredictor("stock_model.pth")

    # 模拟输入数据（实际应从API获取）
    sample_input = {
        'open': 150.0,
        'high': 152.3,
        'low': 149.8,
        'volume': 1.2e6,
        'code': 600602,  # 整数
        'year': 2023,  # 整数
        'month': 10,  # 整数
        'day': 15,  # 整数
        'hour': 14,  # 整数
        'minute': 30,  # 整数
        'day_of_week': 3,  # 整数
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
    start_time = time.time()
    processed_input = predictor.preprocess_input(sample_input)

    # 预热GPU（首次推理可能较慢）
    if "cuda" in predictor.device:
        _ = predictor.predict(processed_input)

    probabilities = predictor.predict(processed_input)
    inference_time = (time.time() - start_time) * 1000  # 毫秒

    print(f"预测概率: {probabilities}")
    print(f"推理耗时: {inference_time:.2f}ms")
    print(f"最可能类别: {probabilities.argmax()} (概率: {probabilities.max():.4f})")