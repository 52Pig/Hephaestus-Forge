#encoding=utf8
import pickle
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def show_scaler_content(scaler_path):
    with open(scaler_path, 'rb') as f:
        scaler_data = pickle.load(f)

    print(scaler_data)
    print("=== predictor_scaler.pkl 内容 ===")
    for key, value in scaler_data.items():
        print(f"\n--- {key} ---")
        if hasattr(value, 'mean_'):
            # 如果是 StandardScaler 对象
            print(f"类型: StandardScaler")
            print(f"均值 shape: {value.mean_.shape if value.mean_ is not None else 'None'}")
            print(f"方差 shape: {value.scale_.shape if value.scale_ is not None else 'None'}")
            if value.mean_ is not None and len(value.mean_) <= 10:
                print(f"均值前10个: {value.mean_[:10]}")
                print(f"方差前10个: {value.scale_[:10]}")
        elif isinstance(value, dict):
            print(f"类型: dict, 键数量: {len(value)}")
            # 如果键数量不多，打印前几个键值
            for k, v in list(value.items())[:5]:
                print(f"  {k}: {type(v)} (示例: {v if isinstance(v, (int, str, float)) else str(v)[:100]})")
        elif isinstance(value, list):
            print(f"类型: list, 长度: {len(value)}")
            if len(value) <= 20:
                print(f"内容: {value}")
            else:
                print(f"前10个: {value[:10]}")
        else:
            print(f"类型: {type(value)}")
            print(f"内容: {str(value)[:200]}")


if __name__ == "__main__":
    show_scaler_content("./artifacts/checkpoints/predictor_scalers.pkl")