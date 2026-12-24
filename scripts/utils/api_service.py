#coding=utf8


# api_service.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Optional
import uvicorn
import numpy as np

from inference import TradingSystemInference

app = FastAPI(title="量化交易系统API", version="1.0.0")

# 全局推理系统
inference_system = None


# 请求/响应模型
class StockData(BaseModel):
    features: Dict[str, float]
    sector_tags: List[str]


class BatchStockData(BaseModel):
    stocks: List[StockData]


class PredictionResponse(BaseModel):
    predictions: Dict[str, float]
    success: bool


class PortfolioResponse(BaseModel):
    selected_indices: List[int]
    weights: List[float]
    success: bool


@app.on_event("startup")
async def startup_event():
    """启动时加载模型"""
    global inference_system
    try:
        inference_system = TradingSystemInference(
            model_dir="./output_efficient",
            config_path="config/business/recall/config.yaml"
        )
        print("模型加载成功")
    except Exception as e:
        print(f"模型加载失败: {e}")
        raise


@app.get("/")
async def root():
    return {"message": "量化交易系统API服务"}


@app.post("/predict/single", response_model=PredictionResponse)
async def predict_single(stock_data: StockData):
    """预测单只股票"""
    try:
        predictions = inference_system.predict_single_stock(
            stock_data.features,
            stock_data.sector_tags
        )
        return PredictionResponse(
            predictions=predictions,
            success=True
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch")
async def predict_batch(batch_data: BatchStockData):
    """批量预测"""
    try:
        # 提取批量数据
        batch_stocks = []
        batch_sectors = []

        for stock in batch_data.stocks:
            batch_stocks.append(stock.features)
            batch_sectors.append(stock.sector_tags)

        # 批量预测
        predictions = inference_system.predict_batch_stocks(
            batch_stocks,
            batch_sectors
        )

        return {
            "predictions": predictions,
            "count": len(predictions),
            "success": True
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/portfolio/optimize")
async def portfolio_optimize(batch_data: BatchStockData):
    """投资组合优化"""
    try:
        # 先批量预测
        batch_stocks = []
        batch_sectors = []

        for stock in batch_data.stocks:
            batch_stocks.append(stock.features)
            batch_sectors.append(stock.sector_tags)

        predictions = inference_system.predict_batch_stocks(
            batch_stocks,
            batch_sectors
        )

        # 投资组合优化
        portfolio = inference_system.optimize_portfolio(predictions)

        return PortfolioResponse(
            selected_indices=portfolio['selected_stock_indices'],
            weights=portfolio['portfolio_weights'],
            success=True
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health_check():
    """健康检查"""
    return {
        "status": "healthy",
        "model_loaded": inference_system is not None
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)