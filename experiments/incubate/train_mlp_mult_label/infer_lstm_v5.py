import torch
import time
from torch.functional import F
from train_lstm_v5 import MultiClassStockModel, RollingNormalizer  # 从原文件导入模型定义
import numpy as np


class StockModelPredictor:
    def __init__(self, model_path):
        self.model_path = model_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._load_model()
        self.model.to(self.device)
        self.model.eval()
        # 打印设备信息
        if self.device.type == "cuda":
            print(f"使用GPU进行推理: {torch.cuda.get_device_name(0)}")
        else:
            print("使用CPU进行推理")





    def _load_model(self):
        # 加载模型检查点
        checkpoint = torch.load(self.model_path, map_location=torch.device('cpu'))

        # 关键修复：正确加载滚动归一化器
        rolling_normalizer = None
        if 'rolling_normalizer_path' in checkpoint:
            # 确保RollingNormalizer类已导入
            from train_lstm_v5 import RollingNormalizer
            rolling_normalizer = RollingNormalizer.load(checkpoint['rolling_normalizer_path'])
        else:
            raise ValueError("检查点中缺少rolling_normalizer_path信息")

        # 从检查点获取配置
        config = checkpoint['config']

        # 创建模型实例 - 传递有效的rolling_normalizer
        model = MultiClassStockModel(
            num_classes=config['num_classes'],
            rolling_normalizer=rolling_normalizer  # 传递加载的归一化器
        )

        # 加载模型权重
        model.load_state_dict(checkpoint['model_state_dict'])
        return model

    def preprocess_input(self, raw_data):
        """将原始输入转换为模型需要的张量格式"""
        features = {}

        # 整数特征
        int_features = ['code', 'year', 'month', 'day', 'hour', 'minute', 'day_of_week']
        for key in int_features:
            if key in raw_data:
                features[key] = torch.tensor([raw_data[key]], dtype=torch.long).to(self.device)

        # 浮点数特征
        float_features = ['open', 'close', 'high', 'low', 'volume',
                          'minute_sin', 'minute_cos', 'hour_sin', 'hour_cos',
                          'day_sin', 'day_cos', 'month_sin', 'month_cos']
        for key in float_features:
            if key in raw_data:
                features[key] = torch.tensor([raw_data[key]], dtype=torch.float32).to(self.device)

        return features

    def predict(self, features):
        """使用模型进行预测"""
        # 准备输入数据
        device_features = {k: v.to(self.device) for k, v in features.items()}

        with torch.no_grad():
            logits = self.model(device_features)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

        return preds.cpu().numpy(), probs.cpu().numpy()


# 使用示例
if __name__ == "__main__":
    # 初始化预测器
    predictor = StockModelPredictor("stock_model.pth")

    # 模拟输入数据（实际应从API获取）
    sample_input = {
        'open': 9.09,
        'close': 9.17,
        'high': 9.36,
        'low': 9.07,
        'volume': 13940000,
        'code': 67859,
        'year': 2025,
        'month': 7,
        'day': 24,
        'hour': 14,
        'minute': 55,
        'day_of_week': 4,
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
    # if "cuda" in predictor.device:
    #     _ = predictor.predict(processed_input)

    start_time = time.time()
    # 获取预测结果和概率
    preds, probs = predictor.predict(processed_input)  # 修改这里：解包两个返回值
    inference_time = (time.time() - start_time) * 1000  # 毫秒

    # 提取概率数组（注意probs是二维的，取第一个样本）
    probabilities = probs[0]  # 形状为 (num_classes,)

    print(f"预测概率: {probabilities}")
    print(f"推理耗时: {inference_time:.2f}ms")

    sorted_indices = np.argsort(probabilities)[::-1]  # 从大到小排序
    print(f"\n预测结果:")
    for i in range(len(sorted_indices)):
        idx = sorted_indices[i]
        prob = probabilities[idx]
        print(f"{i + 1}. 类别 {idx}: {prob:.6f}")
