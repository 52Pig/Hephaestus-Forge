#coding=utf8
# cli_inference.py
import argparse
import json
import pandas as pd
from inference import TradingSystemInference


def main():
    parser = argparse.ArgumentParser(description='量化交易系统推理工具')
    parser.add_argument('--model_dir', type=str, default='./output_efficient',
                        help='模型目录')
    parser.add_argument('--data_file', type=str, required=True,
                        help='CSV数据文件路径')
    parser.add_argument('--output_file', type=str, default='predictions.csv',
                        help='输出文件路径')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='批量处理大小')

    args = parser.parse_args()

    # 初始化推理系统
    inference = TradingSystemInference(args.model_dir)

    # 加载数据
    df = pd.read_csv(args.data_file)
    print(f"加载数据: {len(df)} 条记录")

    # 进行预测
    all_predictions = []

    for i in range(0, len(df), args.batch_size):
        batch_df = df.iloc[i:i + args.batch_size]

        # 转换为模型输入格式
        batch_stocks = []
        batch_sectors = []

        for _, row in batch_df.iterrows():
            # 提取特征
            features = {}
            for feature_name in inference.model_config['numerical_features']:
                if feature_name in row:
                    features[feature_name] = row[feature_name]

            # 提取行业标签（假设列名为'sector_tags'，逗号分隔）
            if 'sector_tags' in row:
                sector_tags = str(row['sector_tags']).split(',')
            else:
                sector_tags = []

            batch_stocks.append(features)
            batch_sectors.append(sector_tags)

        # 批量预测
        predictions = inference.predict_batch_stocks(batch_stocks, batch_sectors)

        # 添加到结果
        for j, pred in enumerate(predictions):
            stock_id = batch_df.iloc[j]['stock_id'] if 'stock_id' in batch_df.columns else i + j
            pred['stock_id'] = stock_id
            all_predictions.append(pred)

        print(f"处理进度: {min(i + args.batch_size, len(df))}/{len(df)}")

    # 保存结果
    results_df = pd.DataFrame(all_predictions)
    results_df.to_csv(args.output_file, index=False, encoding='utf-8-sig')

    print(f"预测完成，结果保存到: {args.output_file}")

    # 可选：投资组合优化
    if len(all_predictions) > 0:
        portfolio = inference.optimize_portfolio(all_predictions)
        print(f"\n投资组合优化建议:")
        print(f"选中股票数量: {portfolio['total_selected']}")
        print(f"仓位权重: {portfolio['portfolio_weights']}")


if __name__ == "__main__":
    main()