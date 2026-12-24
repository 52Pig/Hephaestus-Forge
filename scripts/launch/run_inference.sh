#!/bin/bash
# 推理流程执行脚本
# 用法: ./run_inference.sh

echo "=== 量化交易推理流程 ==="
echo ""

# 设置路径
PREDICTOR_MODEL="./checkpoints/best_predictor_model.pth"
CONFIG="conf/config.yaml"
INPUT_DATA="./data/test_data.csv"
PREDICTIONS_OUTPUT="./output/predictions.json"
PORTFOLIO_OUTPUT="./output/portfolio.json"
TOP_N=10

# 创建输出目录
mkdir -p ./output

echo "1. 执行预测模型推理..."
python inference/predictor_inference.py \
    --model "$PREDICTOR_MODEL" \
    --config "$CONFIG" \
    --input "$INPUT_DATA" \
    --output "$PREDICTIONS_OUTPUT"

echo ""
echo "2. 执行投资组合优化..."
python inference/portfolio_inference.py \
    --input "$PREDICTIONS_OUTPUT" \
    --config "$CONFIG" \
    --output "$PORTFOLIO_OUTPUT" \
    --top_n "$TOP_N" \
    --strategy "sector_diversified"

echo ""
echo "=== 推理流程完成 ==="
echo "预测结果: $PREDICTIONS_OUTPUT"
echo "投资组合: $PORTFOLIO_OUTPUT"