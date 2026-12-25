# coding=utf8

# D:\tool\pycharm_workspace\Hephaestus-Forge\data_source\2.get_train_feature_json.py
import os, sys
# 确保项目根目录在 sys.path 中
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import json
import glob
import configparser
import numpy as np
from datetime import datetime, timedelta
from collections import defaultdict, deque
import logging
from typing import Dict, List, Optional, Any, Tuple, Iterator
import itertools
import math
import random

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('../artifacts/logs/get_train_feature_json.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class LowMemoryFeatureProcessor:
    def __init__(self):
        config = configparser.ConfigParser()
        config.read('../conf/config.ini', encoding="utf8")

        # 配置路径
        self.quant_dir = config.get("get_train_feature_json", "quant_dir",
                                    fallback="D:/tool/dataset/source_data/quant_data")
        self.feature_dir = config.get("get_train_feature_json", "feature_dir",
                                      fallback="D:/tool/dataset/source_data/train_data")

        # 归一化配置
        self.normalization_method = config.get("get_train_feature_json", "normalization_method",
                                               fallback="zscore")  # zscore, minmax, or none
        self.apply_normalization = config.getboolean("get_train_feature_json", "apply_normalization",
                                                     fallback=True)
        self.scaler_save_path = config.get("get_train_feature_json", "scaler_save_path",
                                           fallback="feature_scalers.json")

        # 确保输出目录存在
        os.makedirs(self.feature_dir, exist_ok=True)

        # 加载查找表（使用内存映射的方式）
        self.stock_info = self._load_stock_info(config)
        # 加载开盘啦题材数据 (KPL sector mapping)
        self.kpl_stock_themes = self._load_kpl_themes()
        # 加载KPL每日板块数据 (sector strength/flow for each date)
        self.kpl_sector_data = {}  # {date_str: [{name, strength, change_pct, flow}]}

        # 文本嵌入器（BERT → 16-dim semantic embeddings for all text features）
        self.text_embedder = None
        self._init_text_embedder()

        # 初始化统计
        self.stats = defaultdict(int)
        self.current_date = None

        # 缓存交易日历（用于快速查找下一个交易日）
        self.trading_dates_cache = set()
        self._cache_trading_dates()

        # 缓存历史价格用于计算连续涨停
        self.price_history_cache = defaultdict(list)  # stock_code -> [(date, close, high, low, volume)]

        # 特征归一化器
        self.feature_scalers = defaultdict(
            dict)  # feature_name -> {'mean': ..., 'std': ...} or {'min': ..., 'max': ...}
        self.feature_stats = defaultdict(lambda: {'values': [], 'mean': 0, 'std': 1, 'min': 0, 'max': 1, 'count': 0 })

        # 是否已加载scaler
        self.scalers_loaded = False

        # 归一化阶段标记
        self.collecting_stats = True  # 第一阶段：收集统计信息
        self.applying_normalization = False  # 第二阶段：应用归一化

        logger.info("初始化完成，归一化方法: %s, 应用归一化: %s", self.normalization_method, self.apply_normalization)

    def _cache_trading_dates(self):
        """缓存所有可用的交易日"""
        logger.info("开始缓存交易日历...")

        # 遍历所有年份目录 + 扁平目录，收集所有数据文件的日期
        for year in ['2017', '2018', '2019', '2020', '2021', '2022', '2023', '2024', '2025', '2026']:
            year_dir = os.path.join(self.quant_dir, year)
            if os.path.isdir(year_dir):
                year_files = glob.glob(os.path.join(year_dir, "hs_quant_base_*.json"))
                for file_path in year_files:
                    filename = os.path.basename(file_path)
                    date_str = filename.split('_')[-1].split('.')[0]
                    self.trading_dates_cache.add(date_str)
            # 也扫描扁平目录
            flat_files = glob.glob(os.path.join(self.quant_dir, f"hs_quant_base_{year}*.json"))
            for file_path in flat_files:
                filename = os.path.basename(file_path)
                date_str = filename.split('_')[-1].split('.')[0]
                self.trading_dates_cache.add(date_str)

        self.sorted_trading_dates = sorted(self.trading_dates_cache)
        logger.info(f"已缓存 {len(self.trading_dates_cache)} 个交易日")

    def _get_stocks_from_file(self, file_path):
        """从数据文件中提取所有股票代码"""
        stocks = set()
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        data = json.loads(line.strip())
                        stocks.update(data.keys())
                    except:
                        continue
        except Exception as e:
            logger.warning(f"读取股票代码失败 {file_path}: {e}")
        return stocks

    def _build_history_cache_for_target(self, target_date, target_stocks, lookback_days=60):
        """为目标日期构建历史价格缓存"""
        logger.info(f"为目标日期 {target_date} 构建历史缓存，回溯 {lookback_days} 天...")

        if target_date not in self.sorted_trading_dates:
            logger.warning(f"目标日期 {target_date} 不在交易日列表中")
            return

        idx = self.sorted_trading_dates.index(target_date)
        start_idx = max(0, idx - lookback_days)
        history_dates = self.sorted_trading_dates[start_idx:idx]

        if not history_dates:
            logger.warning(f"目标日期 {target_date} 之前没有交易日")
            return

        logger.info(f"需要加载 {len(history_dates)} 个历史交易日的数据")
        self.price_history_cache.clear()

        for hist_date in history_dates:
            # Try flat file first, then year subdirectory
            file_path = os.path.join(self.quant_dir, f"hs_quant_base_{hist_date}.json")
            if not os.path.exists(file_path):
                file_path = os.path.join(self.quant_dir, hist_date[:4], f"hs_quant_base_{hist_date}.json")
            if not os.path.exists(file_path):
                continue

            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        try:
                            data = json.loads(line.strip())
                            for stock_code, stock_data in data.items():
                                if stock_code not in target_stocks:
                                    continue
                                price_data = stock_data.get('d', [])
                                if not price_data:
                                    continue
                                closes = []
                                for record in price_data:
                                    try:
                                        minute = self.parse_minute_data(record) if hasattr(self, 'parse_minute_data') else None
                                        if minute:
                                            closes.append(minute['close'])
                                    except:
                                        continue
                                if closes:
                                    current_price = closes[-1]
                                    current_high = max(minute['high'] for minute in
                                        [self.parse_minute_data(r) for r in price_data if self.parse_minute_data(r)])
                                    current_low = min(minute['low'] for minute in
                                        [self.parse_minute_data(r) for r in price_data if self.parse_minute_data(r)])
                                    current_volume = sum(minute['volume'] for minute in
                                        [self.parse_minute_data(r) for r in price_data if self.parse_minute_data(r)])
                                    self.price_history_cache[stock_code].append(
                                        (hist_date, current_price, current_high, current_low, current_volume))
                        except:
                            continue
            except Exception as e:
                logger.debug(f"加载历史文件失败 {file_path}: {e}")
                continue

    def _load_stock_info(self, config):
        """加载股票基本信息"""
        stock_info = {}
        stock_info_path = config.get("get_train_feature_json", "stock_info", fallback="")

        if stock_info_path and os.path.exists(stock_info_path):
            try:
                with open(stock_info_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)  # 单个 JSON 对象，非 JSONL
                for stock_code, stock_data in data.items():
                    # 去掉后缀 (.SH, .SZ, .BJ 等)
                    clean_code = stock_code.split('.')[0] if '.' in stock_code else stock_code
                    stock_info[clean_code] = stock_data
            except Exception as e:
                logger.warning(f"加载 stock_info 失败: {e}")

        logger.info(f"加载股票信息: {len(stock_info)} 条")
        return stock_info

    def _load_kpl_themes(self) -> dict:
        """加载开盘啦题材数据, 构建 stock_code -> [theme_names] 映射.
        同时构建 top-N 热门题材词汇表, 用于多热编码特征.
        """
        kpl = {}
        self.kpl_stock_level1 = {}  # 安全默认值
        csv_path = "D:/tool/dataset/kpl_all_sector_stocks_details.csv"
        if not os.path.exists(csv_path):
            logger.warning(f"KPL CSV not found: {csv_path}")
            return kpl
        try:
            import csv as csv_module
            from collections import Counter as _Counter
            theme_counter = _Counter()
            stock_raw_themes = defaultdict(list)
            stock_level1 = defaultdict(set)
            with open(csv_path, 'r', encoding='utf-8-sig') as f:
                reader = csv_module.DictReader(f)
                for row in reader:
                    code = row.get('股票代码', '').strip()
                    theme = row.get('题材名称', '').strip()
                    level1 = row.get('第一层级', '').strip()
                    if not code:
                        continue
                    if theme:
                        stock_raw_themes[code].append(theme)
                        theme_counter[theme] += 1
                    if level1:
                        stock_level1[code].add(level1)
            # 合并为去重列表
            for code in stock_raw_themes:
                kpl[code] = list(set(stock_raw_themes[code]))
            # 构建题材频率排名映射 (排名越小=越主流)
            self._theme_rank = {t: i + 1 for i, (t, _) in enumerate(theme_counter.most_common())}
            # 存储股票的第一层级分类
            self.kpl_stock_level1 = {code: list(levels) for code, levels in stock_level1.items()}
            self._kpl_theme_coverage = len(kpl)
            logger.info(f"Loaded KPL themes: {len(kpl)} stocks, "
                        f"avg {sum(len(v) for v in kpl.values())/max(len(kpl),1):.1f} themes/stock")
        except Exception as e:
            logger.warning(f"Failed to load KPL themes: {e}")
        return kpl

    def _load_kpl_sector_for_date(self, date_str: str) -> list:
        """加载某天的KPL板块数据, 返回 [{name, strength, change_pct, flow}, ...]"""
        if date_str in self.kpl_sector_data:
            return self.kpl_sector_data[date_str]
        kpl_dir = "D:/tool/dataset/kpl_data"
        sector_file = os.path.join(kpl_dir, date_str, "sector_list.json")
        result = []
        try:
            if os.path.exists(sector_file):
                with open(sector_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                for item in data.get('list', []):
                    if len(item) >= 7:
                        result.append({
                            'name': str(item[1]).strip(),
                            'strength': float(item[2]) if len(item) > 2 else 0,
                            'change_pct': float(item[3]) if len(item) > 3 else 0,
                            'flow': float(item[6]) if len(item) > 6 else 0,
                        })
        except Exception:
            pass
        self.kpl_sector_data[date_str] = result
        return result

    def _compute_kpl_sector_features(self, stock_code: str, date_str: str) -> dict:
        """计算某只股票在某天的KPL板块特征 + 题材聚合特征.

        返回板块级数值特征（strength/change/flow）+ 题材热度对齐 + 频率排名。
        注意: 题材文本语义由 text_indices → BERT lookup → Adapter 处理，不在此处。
        """
        # 去掉后缀，与 KPL 字典匹配
        stock_code = stock_code.split('.')[0] if '.' in stock_code else stock_code
        features = {}
        # ---- 基础板块数值特征 ----
        features.update({
            'kpl_max_sector_strength': 0, 'kpl_avg_sector_strength': 0,
            'kpl_max_sector_change': 0, 'kpl_avg_sector_change': 0,
            'kpl_max_sector_flow': 0, 'kpl_avg_sector_flow': 0,
            'kpl_top_sector_count': 0, 'kpl_sector_momentum': 0,
        })
        # ---- 热门板块对齐度 + 题材聚合 ----
        features.update({
            'kpl_hot_sector_overlap': 0,
            'kpl_hot_sector_max_strength': 0,
            'kpl_level1_category_count': 0,
            'kpl_theme_avg_rank': 0,
            'kpl_theme_max_rank': 0,
        })

        stock_themes = self.kpl_stock_themes.get(stock_code, [])

        # ---- 第一层级分类数量 ----
        level1 = self.kpl_stock_level1.get(stock_code, [])
        features['kpl_level1_category_count'] = float(len(level1))

        # ---- 题材频率排名特征 ----
        if stock_themes:
            ranks = [self._theme_rank.get(t, len(self._theme_rank)) for t in stock_themes]
            features['kpl_theme_avg_rank'] = float(sum(ranks)) / len(ranks)
            features['kpl_theme_max_rank'] = float(min(ranks))

        # ---- 与当日热门板块匹配 ----
        sectors = self._load_kpl_sector_for_date(date_str)
        if not sectors or not stock_themes:
            return features

        # 精确匹配 + 子串匹配
        matched = []
        sector_names_lower = {s['name'].lower(): s for s in sectors}
        for theme in stock_themes:
            theme_low = theme.lower()
            # 先尝试精确匹配
            if theme_low in sector_names_lower:
                matched.append(sector_names_lower[theme_low])
            else:
                # 子串匹配
                for sname_low, s in sector_names_lower.items():
                    if theme_low in sname_low or sname_low in theme_low:
                        matched.append(s)
                        break

        if matched:
            strengths = [s['strength'] for s in matched]
            changes = [s['change_pct'] for s in matched]
            flows = [s['flow'] for s in matched]
            features['kpl_max_sector_strength'] = max(strengths)
            features['kpl_avg_sector_strength'] = sum(strengths) / len(strengths)
            features['kpl_max_sector_change'] = max(changes)
            features['kpl_avg_sector_change'] = sum(changes) / len(changes)
            features['kpl_max_sector_flow'] = max(flows)
            features['kpl_avg_sector_flow'] = sum(flows) / len(flows)
            # 顶级板块阈值
            all_strengths = sorted([s['strength'] for s in sectors], reverse=True)
            top_threshold = all_strengths[min(5, len(all_strengths) - 1)] if len(all_strengths) >= 5 else 5000
            features['kpl_top_sector_count'] = sum(1 for s in matched if s['strength'] >= top_threshold)
            features['kpl_sector_momentum'] = features['kpl_avg_sector_change']
            # 热门板块对齐
            features['kpl_hot_sector_overlap'] = float(len(matched))
            features['kpl_hot_sector_max_strength'] = max(strengths)

        return features

    # ======================== 文本语义嵌入 ========================
    def _compute_kpl_theme_features_from_klines(self, date_str: str, prices_dict: dict) -> dict:
        """从K线数据计算KPL题材级别特征（无需外部API，无未来函数）。

        对当日所有股票，按KPL题材分组聚合，计算每个题材的:
          - avg_return: 题材内股票平均收益率
          - limit_up_count: 题材内涨停家数
          - stock_count: 题材内股票总数
          - avg_volume_ratio: 题材内股票平均量比
          - theme_rank: 题材强度排名（按平均收益率）

        返回 {stock_code: {theme_feature_dict}}，每个股票拿到自己所属题材的聚合特征。
        """
        result = {}
        if not prices_dict:
            return result

        # --- 第一步：计算每只股票的日度基础指标 ---
        stock_metrics = {}  # {code_no_suffix: {return, is_limit_up, volume}}
        for code, px in prices_dict.items():
            code_no_suffix = code.split('.')[0] if '.' in code else code
            close = px.get('close', 0)
            open_px = px.get('open', 0)
            volume = px.get('volume', 0)
            if close > 0 and open_px > 0:
                daily_return = (close / open_px - 1.0)
            else:
                daily_return = 0.0
            # 涨停判定
            if code.startswith('688') or code.startswith('689'):
                limit_threshold = 0.198
            elif code.startswith('300') or code.startswith('301'):
                limit_threshold = 0.198
            else:
                limit_threshold = 0.098
            is_limit_up = 1.0 if daily_return >= limit_threshold else 0.0
            stock_metrics[code_no_suffix] = {
                'return': daily_return,
                'is_limit_up': is_limit_up,
                'volume': volume,
                'full_code': code,  # 保留完整代码用于最终输出
            }

        # --- 第二步：按KPL题材分组聚合 ---
        # theme -> [stock_codes]
        theme_stocks = defaultdict(list)
        for code in stock_metrics:
            themes = self.kpl_stock_themes.get(code, [])
            for t in themes:
                theme_stocks[t].append(code)

        # 计算每个题材的聚合指标
        theme_agg = {}  # {theme_name: {avg_return, limit_up_count, stock_count, avg_volume_ratio}}
        all_volumes = [m['volume'] for m in stock_metrics.values() if m['volume'] > 0]
        avg_market_volume = sum(all_volumes) / len(all_volumes) if all_volumes else 1.0

        for theme, codes in theme_stocks.items():
            if len(codes) < 2:
                continue
            returns = []
            limit_ups = 0
            volumes = []
            for c in codes:
                m = stock_metrics.get(c)
                if m:
                    returns.append(m['return'])
                    if m['is_limit_up']:
                        limit_ups += 1
                    if m['volume'] > 0:
                        volumes.append(m['volume'])
            if not returns:
                continue
            theme_agg[theme] = {
                'avg_return': sum(returns) / len(returns),
                'limit_up_count': float(limit_ups),
                'stock_count': float(len(returns)),
                'avg_volume_ratio': (sum(volumes) / len(volumes)) / avg_market_volume if volumes else 1.0,
                'limit_up_ratio': limit_ups / len(returns) if returns else 0.0,
            }

        # --- 第三步：计算题材排名 ---
        ranked = sorted(theme_agg.items(), key=lambda x: x[1]['avg_return'], reverse=True)
        total_themes = max(len(ranked), 1)
        theme_rank = {}
        for rank_idx, (theme, _) in enumerate(ranked):
            theme_rank[theme] = rank_idx + 1  # 1-based rank

        # --- 第四步：为每只股票生成题材聚合特征 ---
        for code_no_suffix, metrics in stock_metrics.items():
            themes = self.kpl_stock_themes.get(code_no_suffix, [])
            full_code = metrics['full_code']
            if not themes:
                result[full_code] = {
                    'kpl_theme_avg_return': 0.0,
                    'kpl_theme_best_return': 0.0,
                    'kpl_theme_best_rank': 0.0,
                    'kpl_theme_limit_up_total': 0.0,
                    'kpl_theme_limit_up_ratio': 0.0,
                    'kpl_theme_count_klines': 0.0,
                    'kpl_theme_return_spread': 0.0,
                }
                continue

            theme_returns = []
            theme_limit_ups = 0
            theme_limit_up_ratios = []
            theme_ranks = []
            theme_stock_counts = []
            for t in themes:
                agg = theme_agg.get(t)
                if agg:
                    theme_returns.append(agg['avg_return'])
                    theme_limit_ups += agg['limit_up_count']
                    theme_limit_up_ratios.append(agg['limit_up_ratio'])
                    theme_stock_counts.append(agg['stock_count'])
                    if t in theme_rank:
                        theme_ranks.append(theme_rank[t])

            if not theme_returns:
                result[full_code] = {
                    'kpl_theme_avg_return': 0.0, 'kpl_theme_best_return': 0.0,
                    'kpl_theme_best_rank': 0.0, 'kpl_theme_limit_up_total': 0.0,
                    'kpl_theme_limit_up_ratio': 0.0, 'kpl_theme_count_klines': 0.0,
                    'kpl_theme_return_spread': 0.0,
                }
                continue

            my_return = metrics['return']
            avg_ret = sum(theme_returns) / len(theme_returns)
            best_ret = max(theme_returns)
            best_rank = float(min(theme_ranks)) if theme_ranks else 0.0

            result[full_code] = {
                'kpl_theme_avg_return': round(avg_ret, 6),
                'kpl_theme_best_return': round(best_ret, 6),
                'kpl_theme_best_rank': round(best_rank, 1),
                'kpl_theme_limit_up_total': round(theme_limit_ups, 1),
                'kpl_theme_limit_up_ratio': round(sum(theme_limit_up_ratios) / len(theme_limit_up_ratios), 6) if theme_limit_up_ratios else 0.0,
                'kpl_theme_count_klines': round(float(len(theme_returns)), 1),
                'kpl_theme_return_spread': round(my_return - avg_ret, 6),
            }

        return result

    def _init_text_embedder(self):
        """初始化 BERT 文本嵌入器，构建各文本类型的词汇表并预计算 BERT 初始化权重。"""
        try:
            from src.recall.models.text_embedding.text_embedder import TextEmbedder
            # BERT 模型在 data_source/model_cache 下
            model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model_cache',
                                     'bert-base-multilingual-cased')
            self.text_embedder = TextEmbedder(model_path=model_dir)
            cache_dir = os.path.join(os.path.dirname(self.feature_dir), 'embedding_cache')
            os.makedirs(cache_dir, exist_ok=True)
            cache_path = os.path.join(cache_dir, 'text_embeddings.json')
            self.text_embedder.load_cache(cache_path)
            self._text_emb_cache_path = cache_path

            # 构建各文本类型词汇表
            self._build_text_vocabularies()
            logger.info(f"TextEmbedder initialized, vocabularies: "
                        f"stock_name={len(self._text_vocab['stock_name'])}, "
                        f"qmt_sector={len(self._text_vocab['qmt_sector'])}, "
                        f"sw_sector={len(self._text_vocab['sw_sector'])}, "
                        f"csrc_sector={len(self._text_vocab['csrc_sector'])}, "
                        f"kpl_theme={len(self._text_vocab['kpl_theme'])}, "
                        f"level1={len(self._text_vocab['level1'])}")
        except Exception as e:
            logger.warning(f"TextEmbedder init failed: {e}, text indices will be empty")
            self.text_embedder = None
            self._text_vocab = {'stock_name': {}, 'qmt_sector': {}, 'sw_sector': {},
                               'csrc_sector': {}, 'kpl_theme': {}, 'level1': {}}
            self._text_bert_weights = {}

    def _build_text_vocabularies(self):
        """构建所有文本类型的词汇表 {text: index} 并预计算 BERT 初始化权重矩阵。"""
        vocabs = {'stock_name': {}, 'qmt_sector': {}, 'sw_sector': {},
                  'csrc_sector': {}, 'kpl_theme': {}, 'level1': {}}
        all_texts = {'stock_name': set(), 'qmt_sector': set(), 'sw_sector': set(),
                     'csrc_sector': set(), 'kpl_theme': set(), 'level1': set()}

        # 收集所有唯一文本
        for code, info in self.stock_info.items():
            name = info.get('name', '') if isinstance(info, dict) else ''
            if name:
                all_texts['stock_name'].add(name)

        # 从 stock_info 的 xt_bk / sectors 字段收集各行业分类名
        for code, info in self.stock_info.items():
            if isinstance(info, dict):
                bk_list = info.get('xt_bk', info.get('sectors', []))
                for s in bk_list:
                    if s.startswith('SW'):
                        all_texts['sw_sector'].add(s)
                    elif s.startswith('CSRC'):
                        all_texts['csrc_sector'].add(s)
                    else:
                        all_texts['qmt_sector'].add(s)

        # KPL 题材
        for themes in self.kpl_stock_themes.values():
            for t in themes:
                all_texts['kpl_theme'].add(t)

        # 一级分类
        for cats in self.kpl_stock_level1.values():
            for c in cats:
                all_texts['level1'].add(c)

        # 构建词汇表 (预留 index 0 给缺失值)
        for key in vocabs:
            sorted_texts = sorted(all_texts[key])
            for i, text in enumerate(sorted_texts):
                vocabs[key][text] = i + 1  # index 从 1 开始，0 留给 padding/缺失
        self._text_vocab = vocabs

        # 预计算原始 BERT 768-dim 向量（冻结查表用）
        self._text_bert_weights = {}
        if self.text_embedder:
            for key in vocabs:
                if len(vocabs[key]) > 0:
                    texts = sorted(vocabs[key], key=lambda t: vocabs[key][t])
                    vecs = self.text_embedder.embed_raw_batch(texts)
                    import numpy as np
                    # index 0 用零向量
                    dim = 768
                    matrix = np.zeros((len(texts) + 1, dim), dtype=np.float32)
                    for i, vec in enumerate(vecs):
                        matrix[i + 1] = np.array(vec, dtype=np.float32)
                    self._text_bert_weights[key] = matrix

    def _get_text_indices(self, stock_code: str, qmt_sectors: list) -> dict:
        """为一只股票生成文本索引 dict（供模型 Embedding 层使用）。

        返回:
            {'stock_name': int, 'qmt_sector': [int,...], 'sw_sector': [int,...],
             'csrc_sector': [int,...], 'kpl_theme': [int,...], 'level1': [int,...]}
        """
        # 去掉后缀（quant 数据用 000001.SZ，KPL/stock_info 用 000001）
        code_no_suffix = stock_code.split('.')[0] if '.' in stock_code else stock_code

        indices = {
            'stock_name': 0,
            'qmt_sector': [0],
            'sw_sector': [0],
            'csrc_sector': [0],
            'kpl_theme': [0],
            'level1': [0],
        }
        # 1. 股票名称
        if code_no_suffix in self.stock_info:
            info = self.stock_info[code_no_suffix]
            name = info.get('name', '') if isinstance(info, dict) else ''
            if name:
                indices['stock_name'] = self._text_vocab['stock_name'].get(name, 0)

        if qmt_sectors:
            # 2. 申万行业 (SW1/SW2/SW3)
            sw = [s for s in qmt_sectors if s.startswith('SW')]
            if sw:
                indices['sw_sector'] = [self._text_vocab['sw_sector'].get(s, 0) for s in sw]
            # 3. 证监会行业 (CSRC1/CSRC2)
            csrc = [s for s in qmt_sectors if s.startswith('CSRC')]
            if csrc:
                indices['csrc_sector'] = [self._text_vocab['csrc_sector'].get(s, 0) for s in csrc]
            # 4. QMT 通用板块（无特殊前缀）
            qmt = [s for s in qmt_sectors if not s.startswith('SW') and not s.startswith('CSRC')]
            if qmt:
                indices['qmt_sector'] = [self._text_vocab['qmt_sector'].get(s, 0) for s in qmt]

        # 5. KPL 题材（用无后缀码查）
        themes = self.kpl_stock_themes.get(code_no_suffix, [])
        if themes:
            indices['kpl_theme'] = [self._text_vocab['kpl_theme'].get(t, 0) for t in themes]

        # 6. 一级分类（用无后缀码查）
        level1 = self.kpl_stock_level1.get(code_no_suffix, [])
        if level1:
            indices['level1'] = [self._text_vocab['level1'].get(c, 0) for c in level1]

        return indices

    def get_text_meta(self) -> dict:
        """返回文本嵌入元数据，供模型初始化和推理使用。"""
        return {
            'text_vocab_sizes': {k: len(v) + 1 for k, v in self._text_vocab.items()},
            'text_bert_weights': {k: v.tolist() if hasattr(v, 'tolist') else v
                                  for k, v in self._text_bert_weights.items()},
            'text_vocab': self._text_vocab,
        }

    def save_text_embedding_cache(self):
        """保存文本嵌入缓存到磁盘。"""
        if self.text_embedder and hasattr(self, '_text_emb_cache_path'):
            self.text_embedder.save_cache(self._text_emb_cache_path)

    def load_feature_scalers(self):
        """加载特征归一化器"""
        if os.path.exists(self.scaler_save_path):
            try:
                with open(self.scaler_save_path, 'r', encoding='utf-8') as f:
                    self.feature_scalers = json.load(f)
                logger.info(f"加载特征归一化器，共 {len(self.feature_scalers)} 个特征")
                self.scalers_loaded = True
                self.collecting_stats = False  # 已经加载了scaler，不需要再收集统计信息
                self.applying_normalization = True  # 可以应用归一化了
                return True
            except Exception as e:
                logger.error(f"加载归一化器失败: {e}")
                return False
        else:
            logger.info("未找到归一化器文件，将在处理数据时计算")
            return False

    def save_feature_scalers(self):
        """保存特征归一化器"""
        try:
            with open(self.scaler_save_path, 'w', encoding='utf-8') as f:
                json.dump(dict(self.feature_scalers), f, ensure_ascii=False, indent=2)
            logger.info(f"保存特征归一化器到: {self.scaler_save_path}")
        except Exception as e:
            logger.error(f"保存归一化器失败: {e}")

    def update_feature_stats(self, feature_name, value):
        """更新特征统计信息"""
        if isinstance(value, (int, float)) and not (np.isnan(value) or np.isinf(value)):
            stats = self.feature_stats[feature_name]
            stats['values'].append(value)
            stats['count'] += 1

            # 限制存储的值数量，避免内存溢出
            if len(stats['values']) > 100000:
                stats['values'] = stats['values'][-100000:]

    def calculate_feature_scalers(self):
        """计算特征归一化参数"""
        logger.info("计算特征归一化参数...")

        for feature_name, stats in self.feature_stats.items():
            if stats['count'] == 0:
                continue

            values = np.array(stats['values'])

            if self.normalization_method == 'zscore':
                # Z-score标准化
                mean_val = np.mean(values)
                std_val = np.std(values)

                # 防止除零
                if std_val < 1e-8:
                    std_val = 1.0

                self.feature_scalers[feature_name] = {
                    'method': 'zscore',
                    'mean': float(mean_val),
                    'std': float(std_val),
                    'min': float(np.min(values)),
                    'max': float(np.max(values)),
                    'count': stats['count']
                }

            elif self.normalization_method == 'minmax':
                # Min-Max归一化
                min_val = np.min(values)
                max_val = np.max(values)

                # 防止除零
                if max_val - min_val < 1e-8:
                    min_val = max_val - 1.0 if max_val > 1.0 else max_val - 1e-8

                self.feature_scalers[feature_name] = {
                    'method': 'minmax',
                    'min': float(min_val),
                    'max': float(max_val),
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'count': stats['count']
                }

        logger.info(f"计算了 {len(self.feature_scalers)} 个特征的归一化参数")
        self.save_feature_scalers()

        # 标记归一化阶段
        self.scalers_loaded = True
        self.collecting_stats = False
        self.applying_normalization = True

    def normalize_feature(self, feature_name, value):
        """归一化特征值"""
        if self.normalization_method == 'none' or not self.apply_normalization:
            return value

        if feature_name not in self.feature_scalers:
            # 如果没有该特征的归一化器，返回原始值
            return value

        scaler = self.feature_scalers[feature_name]

        try:
            if np.isnan(value) or np.isinf(value):
                return 0.0

            if scaler['method'] == 'zscore':
                # Z-score标准化: (x - mean) / std
                normalized = (value - scaler['mean']) / scaler['std']
                # 限制在合理范围内（通常±5个标准差）
                normalized = np.clip(normalized, -5.0, 5.0)
                return float(normalized)

            elif scaler['method'] == 'minmax':
                # Min-Max归一化: (x - min) / (max - min)
                normalized = (value - scaler['min']) / (scaler['max'] - scaler['min'])
                # 限制在[0, 1]范围内
                normalized = np.clip(normalized, 0.0, 1.0)
                return float(normalized)

        except Exception as e:
            logger.debug(f"归一化特征 {feature_name} 时出错: {e}")
            return 0.0

        return value

    def normalize_features_dict(self, features):
        """归一化整个特征字典"""
        normalized_features = {}

        for feature_name, value in features.items():
            if isinstance(value, (int, float)):
                # 第二阶段：应用归一化
                if self.applying_normalization and self.apply_normalization:
                    normalized_value = self.normalize_feature(feature_name, value)
                    normalized_features[feature_name] = normalized_value
                else:
                    # 如果还没有应用归一化，返回原始值
                    normalized_features[feature_name] = value
            else:
                # 非数值特征保持不变
                normalized_features[feature_name] = value

        return normalized_features

    def sigmoid(self, x):
        """优化的sigmoid函数，避免溢出"""
        if x >= 0:
            return 1.0 / (1.0 + np.exp(-x))
        else:
            return np.exp(x) / (1.0 + np.exp(x))

    def log_return(self, future_price, current_price):
        """计算对数收益率，增加稳定性处理"""
        if current_price <= 0 or future_price <= 0:
            return 0.0

        ratio = future_price / current_price
        # 添加微小值避免log(0)或负值
        ratio = max(ratio, 1e-8)
        return math.log(ratio)

    def simple_return(self, future_price, current_price):
        """计算简单收益率，保持向后兼容"""
        if current_price <= 0:
            return 0.0
        return (future_price - current_price) / current_price

    def get_file_date(self, file_path):
        """从文件路径提取日期"""
        filename = os.path.basename(file_path)
        date_str = filename.split('_')[-1].split('.')[0]
        return date_str

    def get_next_trading_day(self, current_date, offset=1, max_lookahead=20):
        """
        获取下一个交易日（跳过非交易日）
        Args:
            current_date: 当前日期，格式为'YYYYMMDD'
            offset: 偏移的交易天数（1表示下一个交易日）
            max_lookahead: 最大向前查找天数

        Returns:
            下一个交易日的日期字符串，如果找不到则返回None
        """
        try:
            current_dt = datetime.strptime(current_date, '%Y%m%d')

            # 转换为列表并排序，方便查找
            sorted_dates = sorted(self.trading_dates_cache)

            # 找到当前日期在列表中的位置
            if current_date in sorted_dates:
                idx = sorted_dates.index(current_date)
                next_idx = idx + offset

                if 0 <= next_idx < len(sorted_dates):
                    next_trading_date = sorted_dates[next_idx]
                    logger.debug(f"找到未来第{offset}个交易日: {current_date} -> {next_trading_date}")
                    return next_trading_date

            # 如果缓存中没有当前日期，或者索引超出范围，使用逐天查找
            logger.warning(f"在缓存中找不到日期 {current_date} 或超出范围，使用逐天查找")
            for i in range(1, max_lookahead + 1):
                test_dt = current_dt + timedelta(days=i)
                test_date = test_dt.strftime('%Y%m%d')

                if test_date in self.trading_dates_cache:
                    if offset == 1:
                        logger.debug(f"找到下一个交易日: {current_date} -> {test_date}")
                        return test_date
                    else:
                        # 对于更大的offset，递归查找
                        return self.get_next_trading_day(test_date, offset - 1, max_lookahead)

            logger.warning(f"在 {max_lookahead} 天内未找到未来第{offset}个交易日")
            return None

        except Exception as e:
            logger.error(f"获取下一个交易日时出错: {e}")
            return None

    def get_future_trading_day_file_path(self, current_date, trading_days_offset):
        """
        获取未来第N个交易日的文件路径
        Args:
            current_date: 当前日期，格式为'YYYYMMDD'
            trading_days_offset: 交易日偏移量（1表示下一个交易日）

        Returns:
            文件路径，如果找不到则返回None
        """
        try:
            # 获取下一个交易日日期
            future_date = self.get_next_trading_day(current_date, trading_days_offset)

            if not future_date:
                logger.warning(f"无法找到未来第{trading_days_offset}个交易日")
                return None

            year = future_date[:4]
            # 先查年份子目录，再查扁平目录
            file_path = os.path.join(self.quant_dir, year, f"hs_quant_base_{future_date}.json")
            if not os.path.exists(file_path):
                file_path = os.path.join(self.quant_dir, f"hs_quant_base_{future_date}.json")

            if os.path.exists(file_path):
                logger.debug(f"找到未来第{trading_days_offset}个交易日数据文件: {file_path}")
                return file_path
            else:
                logger.warning(f"未来第{trading_days_offset}个交易日数据文件不存在: {file_path}")
                return None

        except Exception as e:
            logger.error(f"获取未来交易日文件路径时出错: {e}")
            return None

    def parse_minute_data(self, minute_record):
        """解析分钟数据记录"""
        # 样例: ["20200108094200",5.3855,5.3771,5.3855,5.3771,6700,42639.0,0.0085,0.0,0.0,0.0016]
        if not minute_record or len(minute_record) < 7:
            return None

        try:
            timestamp = minute_record[0]  # 格式: YYYYMMDDHHMMSS
            open_price = float(minute_record[1])
            close_price = float(minute_record[2])
            high_price = float(minute_record[3])
            low_price = float(minute_record[4])
            volume = float(minute_record[5])
            amount = float(minute_record[6])  # 成交额

            # 提取时间信息
            hour = int(timestamp[8:10])
            minute = int(timestamp[10:12])
            second = int(timestamp[12:14])

            return {
                'timestamp': timestamp,
                'open': open_price,
                'close': close_price,
                'high': high_price,
                'low': low_price,
                'volume': volume,
                'amount': amount,
                'hour': hour,
                'minute': minute,
                'second': second,
                'time_of_day': hour * 60 + minute  # 转换为分钟数，便于计算
            }
        except Exception as e:
            logger.debug(f"解析分钟数据出错: {e}")
            return None

    def load_single_day_prices(self, file_path, stock_codes=None):
        """加载单日价格数据"""
        day_prices = {}

        if not os.path.exists(file_path):
            logger.warning(f"文件不存在: {file_path}")
            return day_prices

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        try:
                            data = json.loads(line.strip())

                            for stock_code, stock_data in data.items():
                                # 如果指定了股票代码过滤，只处理指定股票
                                if stock_codes is None or stock_code in stock_codes:
                                    if 'd' in stock_data and stock_data['d']:
                                        price_data = stock_data['d']
                                        if price_data and len(price_data) > 0:
                                            try:
                                                # 解析所有分钟数据
                                                minute_records = []
                                                closes = []
                                                opens = []
                                                highs = []
                                                lows = []
                                                volumes = []
                                                amounts = []

                                                for record in price_data:
                                                    minute_data = self.parse_minute_data(record)
                                                    if minute_data:
                                                        minute_records.append(minute_data)
                                                        closes.append(minute_data['close'])
                                                        opens.append(minute_data['open'])
                                                        highs.append(minute_data['high'])
                                                        lows.append(minute_data['low'])
                                                        volumes.append(minute_data['volume'])
                                                        amounts.append(minute_data['amount'])

                                                if closes:
                                                    day_prices[stock_code] = {
                                                        'open': opens[0] if opens else closes[0],  # 修正为第一个开盘价
                                                        'close': closes[-1],
                                                        'volume': sum(volumes),
                                                        'amount': sum(amounts),
                                                        'high': max(highs) if highs else closes[-1],
                                                        'low': min(lows) if lows else closes[-1],
                                                        'prev_close': closes[0] if len(closes) > 1 else closes[0],
                                                        'minute_records': minute_records  # 保存分钟数据用于特征计算
                                                    }
                                            except Exception as e:
                                                logger.debug(f"解析股票 {stock_code} 数据时出错: {e}")
                                                continue
                        except Exception as e:
                            continue

            return day_prices

        except Exception as e:
            logger.error(f"加载文件 {file_path} 时出错: {e}")
            return day_prices

    def calculate_sector_returns_single_day(self, date_str, current_prices_dict, future_prices_dict,
                                            stock_data_dict, target_day_offset, base_prices=None):
        """
        计算指定未来天数的板块对数收益率

        Args:
            target_day_offset: 目标日偏移量（1=T+1, 2=T+2, ...）
            base_prices: 可选，股票代码 -> 买入基准价（如 T+1 日收盘价）。若不提供，则使用 current_prices_dict 中的收盘价。
        """
        if target_day_offset not in future_prices_dict:
            return {}, {}, {}, {}  # 修复为返回4个空字典

        # 建立板块到股票的映射（多对多）
        sector_to_stocks = defaultdict(list)  # 板块 -> 股票列表
        stock_to_sectors = {}  # 股票 -> 板块列表

        # 收集每个股票的板块信息
        for stock_code, stock_data in stock_data_dict.items():
            sectors = self.extract_sector_info_from_stock_data(stock_data)
            stock_to_sectors[stock_code] = sectors

            for sector in sectors:
                sector_to_stocks[sector].append(stock_code)

        # 计算每个板块在指定天数的平均对数收益率
        sector_returns = {}

        future_prices_for_day = future_prices_dict[target_day_offset]

        for sector, stocks in sector_to_stocks.items():
            if len(stocks) < 3:  # 板块内股票太少，跳过
                continue

            log_returns = []

            for stock_code in stocks:
                if (stock_code in current_prices_dict and
                        stock_code in future_prices_for_day):

                    # ===== 修改点1：获取基准价 =====
                    if base_prices is not None and stock_code in base_prices:
                        base_price = base_prices[stock_code]
                    else:
                        # 回退到原逻辑：使用当前日收盘价
                        base_price = current_prices_dict[stock_code]['close']

                    future_price = future_prices_for_day[stock_code]['close']

                    if base_price > 0 and future_price > 0:
                        log_return = self.log_return(future_price, base_price)
                        log_returns.append(log_return)

            if log_returns:
                # 计算平均对数收益率
                sector_returns[sector] = np.mean(log_returns)
            else:
                sector_returns[sector] = 0.0

        # 计算每个股票所属多板块的最高对数收益率（只考虑正收益率的板块）
        stock_best_sector_returns = {}
        stock_avg_sector_returns = {}  # 新增：计算平均板块收益率

        for stock_code, sectors in stock_to_sectors.items():
            # 只考虑正收益率的板块
            positive_sector_returns = []
            all_sector_returns = []

            for sector in sectors:
                if sector in sector_returns:
                    all_sector_returns.append(sector_returns[sector])
                    if sector_returns[sector] > 0:
                        positive_sector_returns.append(sector_returns[sector])

            if positive_sector_returns:
                stock_best_sector_returns[stock_code] = max(positive_sector_returns)
            else:
                stock_best_sector_returns[stock_code] = 0.0

            if all_sector_returns:
                stock_avg_sector_returns[stock_code] = np.mean(all_sector_returns)
            else:
                stock_avg_sector_returns[stock_code] = 0.0

        # 计算板块强度分数（转换为0-1范围）
        sector_strengths = {}
        for sector, return_value in sector_returns.items():
            sector_strengths[sector] = float(self.sigmoid(return_value * 100))

        # 计算股票的多板块平均强度
        stock_sector_strengths = {}
        for stock_code, sectors in stock_to_sectors.items():
            sector_scores = []
            for sector in sectors:
                if sector in sector_strengths:
                    sector_scores.append(sector_strengths[sector])

            if sector_scores:
                stock_sector_strengths[stock_code] = float(np.mean(sector_scores))
            else:
                stock_sector_strengths[stock_code] = 0.5

        return stock_best_sector_returns, stock_avg_sector_returns, stock_to_sectors, sector_strengths

    def extract_sector_info_from_stock_data(self, stock_data):
        """从股票数据中提取板块信息"""
        sectors = []
        if 'i' in stock_data and stock_data['i'] and 'xt_bk' in stock_data['i']:
            raw_sectors = stock_data['i']['xt_bk']
            if raw_sectors and isinstance(raw_sectors, list):
                sectors = [sector for sector in raw_sectors if sector and sector.strip()]
        return sectors if sectors else ['其他']

    def calculate_sector_strengths_single_day(self, date_str, current_prices_dict, future_prices_dict,
                                              stock_data_dict, target_day_offset, base_prices=None):
        """计算指定未来天数的板块强度"""
        if target_day_offset not in future_prices_dict:
            return {}, {}, {}

        # 建立板块到股票的映射（多对多）
        sector_to_stocks = defaultdict(list)  # 板块 -> 股票列表
        stock_to_sectors = {}  # 股票 -> 板块列表

        for stock_code, stock_data in stock_data_dict.items():
            sectors = self.extract_sector_info_from_stock_data(stock_data)
            stock_to_sectors[stock_code] = sectors
            for sector in sectors:
                sector_to_stocks[sector].append(stock_code)

        # 计算每个板块在指定天数的未来强度
        sector_strengths = {}
        future_prices_for_day = future_prices_dict[target_day_offset]

        for sector, stocks in sector_to_stocks.items():
            if len(stocks) < 3:
                continue

            try:
                log_returns = []
                for stock_code in stocks:
                    if (stock_code in current_prices_dict and
                            stock_code in future_prices_for_day):

                        # ===== 修改点1：获取基准价 =====
                        if base_prices is not None and stock_code in base_prices:
                            base_price = base_prices[stock_code]
                        else:
                            base_price = current_prices_dict[stock_code]['close']

                        future_price = future_prices_for_day[stock_code]['close']

                        if base_price > 0 and future_price > 0:
                            log_return = self.log_return(future_price, base_price)
                            log_returns.append(log_return)

                if log_returns:
                    avg_log_return = np.mean(log_returns)
                    profitable_ratio = sum(1 for r in log_returns if r > 0) / len(log_returns)
                    sector_score = (0.7 * avg_log_return * 100 + 0.3 * profitable_ratio)
                    sector_strengths[sector] = float(self.sigmoid(sector_score))
                else:
                    sector_strengths[sector] = 0.5
            except Exception as e:
                logger.debug(f"计算板块 {sector} 强度时出错: {e}")
                sector_strengths[sector] = 0.5

        # 归一化板块强度分数
        if sector_strengths:
            values = list(sector_strengths.values())
            min_val = min(values)
            max_val = max(values)
            if max_val > min_val:
                for sector in sector_strengths:
                    normalized = 0.2 + 0.6 * (sector_strengths[sector] - min_val) / (max_val - min_val)
                    sector_strengths[sector] = float(normalized)

        # 计算每个股票的多板块平均强度
        stock_sector_strengths = {}
        for stock_code, sectors in stock_to_sectors.items():
            sector_scores = []
            for sector in sectors:
                if sector in sector_strengths:
                    sector_scores.append(sector_strengths[sector])
            if sector_scores:
                stock_sector_strengths[stock_code] = float(np.mean(sector_scores))
            else:
                stock_sector_strengths[stock_code] = 0.5

        return stock_sector_strengths, stock_to_sectors, sector_strengths

    def check_limit_up_status(self, stock_code, current_price, current_high, current_low, prev_close):
        """
        检查涨跌停状态（使用正确的基准价）
        :param stock_code: 股票代码
        :param current_price: 当日收盘价（仅用于某些计算，如振幅）
        :param current_high: 当日最高价
        :param current_low: 当日最低价
        :param prev_close: 前一交易日收盘价（必填，用于计算涨跌停价）
        :return: 包含涨跌停信息的字典
        """
        if prev_close is None or prev_close <= 0:
            raise ValueError(f"prev_close must be provided and >0 for {stock_code}")

        if current_price <= 0:
            return {
                'is_limit_up': False,
                'is_limit_down': False,
                'near_limit_up': False,
                'amplitude': 0.0,
                'limit_up_price': 0.0,
                'limit_down_price': 0.0
            }

        limit_up_price = prev_close * 1.1
        limit_down_price = prev_close * 0.9

        # 相对误差阈值：0.5%（基于涨停价/跌停价本身）
        tolerance_ratio = 0.005  # 0.5%

        # 判断是否涨停：最高价接近涨停价
        if limit_up_price > 0:
            is_limit_up = abs(current_high - limit_up_price) / limit_up_price < tolerance_ratio
        else:
            is_limit_up = False

        # 判断是否跌停：最低价接近跌停价
        if limit_down_price > 0:
            is_limit_down = abs(current_low - limit_down_price) / limit_down_price < tolerance_ratio
        else:
            is_limit_down = False

        # 判断是否接近涨停（距离涨停3%以内，基于涨停价）
        near_limit_up = (limit_up_price - current_high) / limit_up_price < 0.03 if limit_up_price > 0 else False

        # 计算振幅（基于当前收盘价）
        amplitude = (current_high - current_low) / current_price if current_price > 0 else 0

        return {
            'is_limit_up': is_limit_up,
            'is_limit_down': is_limit_down,
            'near_limit_up': near_limit_up,
            'amplitude': amplitude,
            'limit_up_price': limit_up_price,
            'limit_down_price': limit_down_price
        }

    def calculate_continuous_limit_up(self, stock_code, date_str, current_price, current_high, current_low,
                                      price_history_cache, days_window=5):
        """计算连续涨停天数，使用正确的 prev_close"""
        if stock_code not in price_history_cache:
            return 0

        history = price_history_cache[stock_code]
        # 按日期排序
        sorted_history = sorted(history, key=lambda x: x[0])
        # 只考虑最近 days_window 个交易日的数据（包含当前日）
        recent_history = sorted_history[-days_window:] if len(sorted_history) >= days_window else sorted_history

        continuous_limit_up = 0
        # 需要从最近一天往前追溯，需要知道每个交易日前一日的收盘价
        # 我们构建一个日期到收盘价的映射，方便查找前一交易日
        date_to_close = {item[0]: item[1] for item in recent_history}

        # 从当前日（最近）开始往前
        # 先获取当前日的前一日收盘价
        current_date = date_str
        # 获取当前日在缓存中的索引
        current_idx = None
        for i, (dt, _, _, _, _) in enumerate(recent_history):
            if dt == current_date:
                current_idx = i
                break

        if current_idx is None:
            # 当前日不在历史中（理论上不应发生），返回0
            return 0

        # 从当前日往前检查
        for i in range(current_idx, -1, -1):
            dt, close, high, low, _ = recent_history[i]
            # 获取前一交易日收盘价
            if i == 0:
                # 没有更早的历史，无法判断
                break
            prev_close = recent_history[i - 1][1]  # 前一日的收盘价

            # 判断该日是否涨停
            limit_status = self.check_limit_up_status(stock_code, close, high, low, prev_close)
            if limit_status['is_limit_up']:
                continuous_limit_up += 1
            else:
                break

        return continuous_limit_up

    def calculate_tradable_weights(self, stock_code, date_str, current_price, current_high, current_low,
                                   future_prices_dict, price_history_cache):
        """
        计算可交易性权重，基于 T+1 日（买入日）的涨跌停情况
        current_price 仍为 T 日收盘价，作为 T+1 的前一日基准
        future_prices_dict 必须包含 offset=1 的数据
        """
        weights = {}

        # ---------- 1. 获取 T+1 日的数据 ----------
        if 1 not in future_prices_dict or stock_code not in future_prices_dict[1]:
            # T+1 数据缺失，无法判断是否可买，给中性权重
            for offset in [1, 2, 3, 4, 5, 6, 7, 8, 9]:
                weights[offset] = 0.5
            return weights

        t1_data = future_prices_dict[1][stock_code]
        t1_close = t1_data['close']
        t1_high = t1_data['high']
        t1_low = t1_data['low']

        # T 日收盘价作为 T+1 的前一交易日收盘价（用于涨跌停判断）
        prev_close_t1 = current_price  # 注意：current_price 必须是 T 日收盘价

        # ---------- 2. T+1 日的涨跌停状态 ----------
        t1_limit_status = self.check_limit_up_status(
            stock_code, t1_close, t1_high, t1_low, prev_close_t1
        )

        # ---------- 3. 计算截至 T+1 日的连续涨停天数 ----------
        # 若 T+1 日涨停，则从 T 日（含）往前追溯连续涨停天数，再加 1
        continuous_limit_up = 0
        if t1_limit_status['is_limit_up']:
            # 先算 T 日往前连续的涨停天数（不包含 T+1 日）
            t_day_limit_count = self.calculate_continuous_limit_up(
                stock_code, date_str, current_price, current_high, current_low,
                price_history_cache
            )
            continuous_limit_up = t_day_limit_count + 1
        else:
            # 若 T+1 未涨停，连续涨停天数保持不变（仍为 T 日的值，但也可置0）
            # 由于权重只在 T+1 涨停时用到，这里设为 0 不影响
            continuous_limit_up = 0

        # ---------- 4. 对每个未来交易日计算权重 ----------
        for trading_days_offset in [1, 2, 3, 4, 5, 6, 7, 8, 9]:
            if trading_days_offset not in future_prices_dict or stock_code not in future_prices_dict[
                trading_days_offset]:
                weights[trading_days_offset] = 0.5
                continue

            future_data = future_prices_dict[trading_days_offset][stock_code]
            future_close = future_data['close']
            future_high = future_data['high']
            future_low = future_data['low']

            # 获取未来日的前一交易日收盘价（用于判断该日涨跌停）
            if trading_days_offset == 1:
                # T+1 的前一日就是 T 日
                prev_close_future = current_price
            else:
                if trading_days_offset - 1 not in future_prices_dict or stock_code not in future_prices_dict[
                    trading_days_offset - 1]:
                    weights[trading_days_offset] = 0.5
                    continue
                prev_close_future = future_prices_dict[trading_days_offset - 1][stock_code]['close']

            # 未来日涨跌停状态
            future_limit_status = self.check_limit_up_status(
                stock_code, future_close, future_high, future_low, prev_close_future
            )

            tradable_score = 1.0

            # --- 权重因素1：买入日（T+1）的可交易性 ---
            if t1_limit_status['is_limit_up']:
                tradable_score *= 0.2
            elif t1_limit_status['near_limit_up']:
                tradable_score *= 0.6

            # --- 权重因素2：连续涨停惩罚（基于 T+1 日）---
            if continuous_limit_up >= 1:
                tradable_score *= 0.6
            if continuous_limit_up >= 2:
                tradable_score *= 0.3
            if continuous_limit_up >= 3:
                tradable_score *= 0.1

            # --- 权重因素3：未来日涨停/接近涨停折扣 ---
            if future_limit_status['is_limit_up']:
                tradable_score *= 0.4
            elif future_limit_status['near_limit_up']:
                tradable_score *= 0.7

            # --- 权重因素4：未来日振幅影响 ---
            future_amplitude = (future_high - future_low) / future_close if future_close > 0 else 0
            if future_amplitude < 0.01:
                tradable_score *= 0.7
            elif future_amplitude < 0.02:
                tradable_score *= 0.8
            elif future_amplitude < 0.03:
                tradable_score *= 0.9
            elif future_amplitude > 0.08:
                tradable_score *= 1.3
            elif future_amplitude > 0.05:
                tradable_score *= 1.1

            # --- 权重因素5：价格绝对值影响 ---
            if future_close < 5:
                tradable_score *= 1.2
            elif future_close > 100:
                tradable_score *= 0.8

            # --- 权重因素6：时间衰减 ---
            time_decay = 1.0 / (trading_days_offset ** 0.5)
            tradable_score *= time_decay

            # --- 权重因素7：随机扰动 ---
            random_perturbation = 1.0 + (random.random() - 0.5) * 0.1
            tradable_score *= random_perturbation

            weights[trading_days_offset] = max(0.1, min(1.0, tradable_score))

        return weights

    def calculate_buy_price_forecast(self, stock_code, current_date, current_price, future_prices_dict):
        """
        计算T+1日的买入时机目标
        预测T+1日最低价相对于当天收盘价的对数收益率
        """
        if 1 not in future_prices_dict or stock_code not in future_prices_dict[1]:
            return 0.5  # 默认值

        try:
            next_day_data = future_prices_dict[1][stock_code]
            next_day_low = next_day_data['low']

            # 计算T+1日最低价相对于当天收盘价的对数收益率
            if current_price > 0 and next_day_low > 0:
                log_return = self.log_return(next_day_low, current_price)

                # 使用sigmoid转换
                # log_return为负表示价格低于当前价，我们希望负值越大（价格越低）得分越高
                # 所以使用 -log_return
                buy_timing_score = self.sigmoid(-log_return * 20)
                return float(buy_timing_score)
            else:
                return 0.5

        except Exception as e:
            logger.debug(f"计算T+1日买入时机时出错 {stock_code}: {e}")
            return 0.5

    def calculate_holding_period_return(self, stock_code, current_price, future_prices_dict):
        """
        计算持有期收益率
        T+1日最低价买入，持有T+2到T+9天的加权对数收益率
        """
        # 获取买入价格（T+1天最低价）
        if 1 not in future_prices_dict or stock_code not in future_prices_dict[1]:
            return 0.5

        try:
            buy_price = future_prices_dict[1][stock_code]['close']
            if buy_price <= 0:
                return 0.5

            # 计算持有期的每日收益率（T+2到T+9）
            holding_returns = []
            weights = []

            for day_offset in range(2, 10):  # T+2到T+9
                if day_offset in future_prices_dict and stock_code in future_prices_dict[day_offset]:
                    sell_price = future_prices_dict[day_offset][stock_code]['close']

                    if sell_price > 0:
                        # 计算对数收益率
                        log_return = self.log_return(sell_price, buy_price)

                        # 时间衰减权重（近期的权重更高）
                        weight = 1.0 / ((day_offset - 1) ** 0.7)  # 距离买入日的天数

                        holding_returns.append(log_return)
                        weights.append(weight)

            if holding_returns:
                # 计算加权平均收益率
                if sum(weights) > 0:
                    weighted_avg = np.average(holding_returns, weights=weights)
                else:
                    weighted_avg = np.mean(holding_returns)

                # 使用sigmoid转换
                return float(self.sigmoid(weighted_avg * 50))

            return 0.5

        except Exception as e:
            logger.debug(f"计算持有期收益率时出错 {stock_code}: {e}")
            return 0.5

    def calculate_next_day_rank_score(self, date_str, current_prices_dict, future_prices_dict, rank_day_offset=2, base_prices=None):
        """
        计算T+N日的股票强度排序得分

        Args:
            rank_day_offset: 排名日偏移量（2表示T+2天）
        """
        if rank_day_offset not in future_prices_dict:
            logger.warning(f"日期 {date_str} 缺少T+{rank_day_offset}日数据，无法计算排名得分")
            return {}

        # 计算所有股票的T+N日对数收益率
        log_returns = {}
        valid_stocks = 0

        for stock_code, current_price_info in current_prices_dict.items():
            if stock_code in future_prices_dict[rank_day_offset]:
                # 基准价优先使用base_prices，否则使用当日收盘价（兼容旧逻辑）
                if base_prices is not None and stock_code in base_prices:
                    base_price = base_prices[stock_code]
                else:
                    base_price = current_prices_dict[stock_code]['close']


                # current_price = current_price_info['close']
                future_price = future_prices_dict[rank_day_offset][stock_code]['close']

                if base_price > 0 and future_price > 0:
                    log_return = self.log_return(future_price, base_price)
                    log_returns[stock_code] = log_return
                    valid_stocks += 1

        if not log_returns:
            logger.warning(f"日期 {date_str} 没有有效的股票对数收益率数据")
            return {}

        # 按对数收益率从高到低排序
        sorted_stocks = sorted(log_returns.items(), key=lambda x: x[1], reverse=True)

        # 创建排名字典
        rank_scores = {}
        total_stocks = len(sorted_stocks)

        for rank, (stock_code, log_return) in enumerate(sorted_stocks):
            # 归一化排名得分：rank从0开始，最好的为1，最差的为0
            normalized_score = 1.0 - (rank / max(1, (total_stocks - 1)))
            rank_scores[stock_code] = float(normalized_score)

        logger.info(
            f"日期 {date_str}: 计算了 {len(rank_scores)} 只股票的T+{rank_day_offset}日排名得分，最高得分: {max(rank_scores.values()):.4f}")
        return rank_scores

    def calculate_holding_max_drawdown(self, stock_code, current_price, future_prices_dict):
        """
        计算持有期的最大回撤
        从T+1天最低价买入，计算T+2到T+9天的最大回撤
        """
        # 获取买入价格（T+1天最低价）
        if 1 not in future_prices_dict or stock_code not in future_prices_dict[1]:
            return 0.5

        try:
            buy_price = future_prices_dict[1][stock_code]['close']
            if buy_price <= 0:
                return 0.5

            # 收集持有期的价格（包括买入价）
            prices = [buy_price]

            for day_offset in range(2, 10):  # T+2到T+9
                if day_offset in future_prices_dict and stock_code in future_prices_dict[day_offset]:
                    future_close = future_prices_dict[day_offset][stock_code]['close']
                    if future_close > 0:
                        prices.append(future_close)

            if len(prices) < 4:  # 需要至少4个价格点（包括买入价）
                return 0.5

            # 计算每日的百分比收益率
            returns = []
            for i in range(1, len(prices)):
                if prices[i - 1] > 0:
                    daily_return = (prices[i] - prices[i - 1]) / prices[i - 1]
                    returns.append(daily_return)

            # 计算累计净值（从1开始）
            nav = [1.0]
            for ret in returns:
                nav.append(nav[-1] * (1 + ret))

            # 计算最大回撤
            max_drawdown = 0.0
            peak = nav[0]

            for value in nav:
                if value > peak:
                    peak = value

                drawdown = (peak - value) / peak if peak > 0 else 0

                if drawdown > max_drawdown:
                    max_drawdown = drawdown

            # 将最大回撤映射到0-1的分数（回撤越小分越高）
            if max_drawdown < 0.01:  # 小于1%
                # 非常小的回撤，接近完美
                base_score = 0.95
                penalty = max_drawdown * 15  # 每1%回撤减0.15分
                score = base_score - penalty
            elif max_drawdown < 0.05:  # 1%-5%
                score = 0.8 - (max_drawdown - 0.01) * 5  # 每1%回撤减0.05分
            elif max_drawdown < 0.10:  # 5%-10%
                score = 0.6 - (max_drawdown - 0.05) * 4  # 每1%回撤减0.04分
            elif max_drawdown < 0.20:  # 10%-20%
                score = 0.4 - (max_drawdown - 0.10) * 2  # 每1%回撤减0.02分
            elif max_drawdown < 0.30:  # 20%-30%
                score = 0.2 - (max_drawdown - 0.20) * 1  # 每1%回撤减0.01分
            else:  # 大于30%
                score = 0.1

            # 确保在合理范围内
            score = max(0.1, min(0.95, score))

            # 使用sigmoid平滑
            smoothed_score = self.sigmoid((score - 0.5) * 10)

            return float(smoothed_score)

        except Exception as e:
            logger.debug(f"计算持有期最大回撤时出错 {stock_code}: {e}")
            return 0.5

    def calculate_excess_return_single_day(self, stock_code, current_price, future_prices_dict,
                                           stock_avg_sector_returns_2d, base_price=None):
        """
        计算T+2天的超额对数收益率（相对于所属板块的平均收益率）

        这是修复后的版本，使用板块平均收益率而不是最高收益率
        """
        if 2 not in future_prices_dict or stock_code not in future_prices_dict[2]:
            return 0.5

        if stock_code not in stock_avg_sector_returns_2d:
            return 0.5

        try:
            future_price = future_prices_dict[2][stock_code]['close']
            if base_price is not None:
                buy_price = base_price
            else:
                buy_price = current_price

            if buy_price <= 0 or future_price <= 0:
                return 0.5

            # 计算个股在T+2天的对数收益率
            stock_log_return = self.log_return(future_price, buy_price)

            # 获取所属多板块在T+2天的平均对数收益率
            avg_sector_log_return = stock_avg_sector_returns_2d[stock_code]

            # 计算对数收益率的超额部分
            excess_log_return = stock_log_return - avg_sector_log_return

            # 调整缩放因子，使结果在合理范围内
            # 对数收益率通常在-0.1到0.1之间，缩放因子100将使sigmoid输入在-10到10之间
            scaling_factor = 100.0

            excess_prob = self.sigmoid(excess_log_return * scaling_factor)

            # 调试信息，定期输出一些示例
            if random.random() < 0.001:  # 0.1%的概率输出调试信息
                logger.debug(f"超额收益示例 - 股票 {stock_code}: "
                             f"个股收益率={stock_log_return:.6f}, "
                             f"板块平均={avg_sector_log_return:.6f}, "
                             f"超额={excess_log_return:.6f}, "
                             f"sigmoid输入={excess_log_return * scaling_factor:.6f}, "
                             f"概率={excess_prob:.6f}")

            return float(excess_prob)

        except Exception as e:
            logger.error(f"计算T+2天超额收益时出错 {stock_code}: {e}")
            return 0.5

    def calculate_market_positive_log_return_ratio(self, current_prices_dict, future_prices_dict, trading_days_offset=2,
                                                   current_date=None, base_prices=None):
        """
        计算市场情绪指标：第N个交易日收盘时对数收益率>0的股票家数比例
        """
        if trading_days_offset not in future_prices_dict:
            logger.warning(
                f"未来第{trading_days_offset}个交易日数据不存在，无法计算市场情绪指标 (当前日期: {current_date})")
            return 0.5  # 返回中性值

        future_prices = future_prices_dict[trading_days_offset]

        if not future_prices:
            logger.warning(
                f"未来第{trading_days_offset}个交易日数据为空，无法计算市场情绪指标 (当前日期: {current_date})")
            return 0.5

        positive_count = 0
        total_count = 0

        for stock_code, future_price_info in future_prices.items():
            if stock_code in current_prices_dict:
                # current_price = current_prices_dict[stock_code]['close']
                if base_prices is not None and stock_code in base_prices:
                    base_price = base_prices[stock_code]
                else:
                    base_price = current_prices_dict[stock_code]['close']

                future_price = future_price_info['close']

                if base_price  > 0 and future_price > 0:
                    log_return = self.log_return(future_price, base_price)
                    if log_return > 0:
                        positive_count += 1
                    total_count += 1

        if total_count > 0:
            ratio = positive_count / total_count
            return ratio
        else:
            logger.warning(f"没有找到有效的股票对来计算市场情绪指标 (当前日期: {current_date})")
            return 0.5  # 返回中性值

    # ================ 基于分钟数据的特征 ================

    def calculate_intraday_minute_features(self, minute_records):
        """计算基于分钟数据的日内特征"""
        features = {}

        if not minute_records or len(minute_records) < 10:
            return features

        # 提取数据
        closes = [record['close'] for record in minute_records]
        opens = [record['open'] for record in minute_records]
        highs = [record['high'] for record in minute_records]
        lows = [record['low'] for record in minute_records]
        volumes = [record['volume'] for record in minute_records]
        amounts = [record['amount'] for record in minute_records]
        times_of_day = [record['time_of_day'] for record in minute_records]

        # 1. 分钟收益率统计
        minute_returns = []
        minute_log_returns = []
        for i in range(1, len(closes)):
            if closes[i - 1] > 0:
                ret = (closes[i] - closes[i - 1]) / closes[i - 1]
                minute_returns.append(ret)
                if closes[i] > 0:
                    log_ret = math.log(closes[i] / closes[i - 1])
                    minute_log_returns.append(log_ret)

        if minute_returns:
            features['minute_return_mean'] = float(np.mean(minute_returns))
            features['minute_return_std'] = float(np.std(minute_returns))
            features['minute_return_skew'] = float(self.safe_skewness(minute_returns))
            features['minute_return_kurtosis'] = float(self.safe_kurtosis(minute_returns))

            # 分钟收益率的正负比例
            positive_ratio = sum(1 for r in minute_returns if r > 0) / len(minute_returns)
            features['minute_return_positive_ratio'] = float(positive_ratio)

            # 收益率序列的自相关性（滞后1）
            if len(minute_returns) > 1:
                autocorr = np.corrcoef(minute_returns[:-1], minute_returns[1:])[0, 1]
                features['minute_return_autocorr'] = float(autocorr if not np.isnan(autocorr) else 0)

        # 2. 分钟成交量特征
        if volumes:
            features['minute_volume_mean'] = float(np.mean(volumes))
            features['minute_volume_std'] = float(np.std(volumes))
            features['minute_volume_max'] = float(max(volumes))
            features['minute_volume_min'] = float(min([vol for vol in volumes if vol > 0]))
            features['minute_volume_range'] = float(max(volumes) - min([vol for vol in volumes if vol > 0]))

            # 成交量分布特征
            volume_skew = self.safe_skewness(volumes)
            volume_kurt = self.safe_kurtosis(volumes)
            features['minute_volume_skew'] = float(volume_skew)
            features['minute_volume_kurtosis'] = float(volume_kurt)

        # 3. 日内价格路径特征
        if len(closes) > 1:
            # 开盘价和收盘价
            open_price = opens[0]
            close_price = closes[-1]
            day_high = max(highs)
            day_low = min(lows)

            # 日内收益率
            intraday_return = (close_price - open_price) / open_price if open_price > 0 else 0
            features['intraday_return'] = float(intraday_return)

            # 日内波动率（基于分钟收益率）
            if minute_returns:
                intraday_volatility = np.std(minute_returns) * np.sqrt(240)  # 假设240分钟交易日
                features['intraday_volatility'] = float(intraday_volatility)

            # 日内最大回撤（分钟级别）
            cumulative_returns = [0]
            cum_ret = 0
            for ret in minute_returns:
                cum_ret += ret
                cumulative_returns.append(cum_ret)

            intraday_max_drawdown = 0
            peak = cumulative_returns[0]
            for value in cumulative_returns:
                if value > peak:
                    peak = value
                drawdown = peak - value
                if drawdown > intraday_max_drawdown:
                    intraday_max_drawdown = drawdown

            features['intraday_max_drawdown'] = float(intraday_max_drawdown)

            # 日内价格效率（收盘价相对于最高最低价的位置）
            if day_high > day_low:
                price_efficiency = (close_price - day_low) / (day_high - day_low)
                features['price_efficiency'] = float(price_efficiency)

            # 日内价格趋势（开盘到收盘的走势）
            features['intraday_trend'] = 1.0 if intraday_return > 0 else 0.0

        # 4. 日内时间模式特征
        if times_of_day:
            # 将交易日分为几个阶段
            morning_start = 9 * 60 + 30  # 9:30
            morning_end = 11 * 60 + 30  # 11:30
            afternoon_start = 13 * 60  # 13:00
            afternoon_end = 15 * 60  # 15:00

            # 计算各阶段的表现
            morning_records = [r for r in minute_records if morning_start <= r['time_of_day'] <= morning_end]
            afternoon_records = [r for r in minute_records if afternoon_start <= r['time_of_day'] <= afternoon_end]

            if morning_records and len(morning_records) > 1:
                morning_open = morning_records[0]['open']
                morning_close = morning_records[-1]['close']
                morning_return = (morning_close - morning_open) / morning_open if morning_open > 0 else 0
                features['morning_return'] = float(morning_return)

            if afternoon_records and len(afternoon_records) > 1:
                afternoon_open = afternoon_records[0]['open']
                afternoon_close = afternoon_records[-1]['close']
                afternoon_return = (afternoon_close - afternoon_open) / afternoon_open if afternoon_open > 0 else 0
                features['afternoon_return'] = float(afternoon_return)

            # 尾盘表现（最后30分钟）
            last_30_min = [r for r in minute_records if r['time_of_day'] >= (15 * 60 - 30)]  # 14:30之后
            if last_30_min and len(last_30_min) > 1:
                last_open = last_30_min[0]['open']
                last_close = last_30_min[-1]['close']
                last_30min_return = (last_close - last_open) / last_open if last_open > 0 else 0
                features['last_30min_return'] = float(last_30min_return)

        # 5. 量价关系特征
        if minute_returns and volumes and len(minute_returns) == len(volumes[1:]):
            # 量价相关性
            price_volume_corr = np.corrcoef(minute_returns, volumes[1:])[0, 1]
            features['price_volume_correlation'] = float(price_volume_corr if not np.isnan(price_volume_corr) else 0)

        # 6. 日内价格动量特征
        if len(minute_records) >= 30:  # 至少30分钟数据
            # 计算不同时间窗口的动量
            last_10_min = minute_records[-10:] if len(minute_records) >= 10 else minute_records
            last_30_min = minute_records[-30:] if len(minute_records) >= 30 else minute_records

            if len(last_10_min) > 1:
                start_price = last_10_min[0]['close']
                end_price = last_10_min[-1]['close']
                momentum_10min = (end_price - start_price) / start_price if start_price > 0 else 0
                features['momentum_10min'] = float(momentum_10min)

            if len(last_30_min) > 1:
                start_price = last_30_min[0]['close']
                end_price = last_30_min[-1]['close']
                momentum_30min = (end_price - start_price) / start_price if start_price > 0 else 0
                features['momentum_30min'] = float(momentum_30min)

            # 价格加速度（动量的变化）
            if 'momentum_10min' in features and 'momentum_30min' in features:
                features['price_acceleration'] = float(features['momentum_10min'] - features['momentum_30min'])

        # 7. 日内交易活跃度特征
        if amounts and volumes:
            # 平均交易金额
            avg_amount = np.mean(amounts)
            features['avg_trade_amount'] = float(avg_amount)

            # 平均交易价格（成交额/成交量）
            total_amount = sum(amounts)
            total_volume = sum(volumes)
            avg_trade_price = total_amount / total_volume if total_volume > 0 else 0
            features['avg_trade_price'] = float(avg_trade_price)

        # 8. 日内波动模式特征
        if minute_records and len(minute_records) >= 20:
            # 将交易日分为4个时段，计算各时段波动率
            time_bins = [
                (9 * 60 + 30, 10 * 60),  # 9:30-10:00
                (10 * 60, 11 * 60),  # 10:00-11:00
                (13 * 60, 14 * 60),  # 13:00-14:00
                (14 * 60, 15 * 60)  # 14:00-15:00
            ]

            bin_volatilities = []
            for start_time, end_time in time_bins:
                bin_records = [r for r in minute_records if start_time <= r['time_of_day'] < end_time]
                if len(bin_records) > 1:
                    bin_returns = []
                    for i in range(1, len(bin_records)):
                        prev_close = bin_records[i - 1]['close']
                        curr_close = bin_records[i]['close']
                        if prev_close > 0:
                            bin_returns.append((curr_close - prev_close) / prev_close)

                    if bin_returns:
                        bin_volatility = np.std(bin_returns)
                        bin_volatilities.append(bin_volatility)

            if bin_volatilities:
                features['volatility_range'] = float(max(bin_volatilities) - min(bin_volatilities))

        # 9. 日内技术指标（基于分钟数据）
        if len(closes) >= 20:
            # 分钟级别的移动平均
            ma5 = np.mean(closes[-5:]) if len(closes) >= 5 else closes[-1]
            ma10 = np.mean(closes[-10:]) if len(closes) >= 10 else closes[-1]
            ma20 = np.mean(closes[-20:]) if len(closes) >= 20 else closes[-1]

            features['minute_ma5'] = float(ma5)
            features['minute_ma10'] = float(ma10)
            features['minute_ma20'] = float(ma20)

            # 价格与移动平均的关系
            current_price = closes[-1]
            features['price_minute_ma5_ratio'] = float(current_price / ma5 if ma5 > 0 else 1.0)
            features['price_minute_ma10_ratio'] = float(current_price / ma10 if ma10 > 0 else 1.0)
            features['price_minute_ma20_ratio'] = float(current_price / ma20 if ma20 > 0 else 1.0)

            # 移动平均线的排列
            features['minute_ma_alignment'] = 1.0 if ma5 > ma10 > ma20 else 0.0

        return features

    def calculate_technical_indicators(self, stock_code, current_price, price_history_cache,
                                       window_sizes=[5, 10, 20, 60]):
        """计算技术指标特征"""
        features = {}

        # 如果历史数据不足，返回默认值字典
        if stock_code not in price_history_cache or len(price_history_cache[stock_code]) < 5:
            # 返回一个包含默认值的特征字典
            default_features = {
                'ma5': float(current_price),
                'ma10': float(current_price),
                'ma20': float(current_price),
                'ma60': float(current_price),
                'price_ma5_ratio': 1.0,
                'price_ma10_ratio': 1.0,
                'price_ma20_ratio': 1.0,
                'price_ma60_ratio': 1.0,
                'ema12': float(current_price),
                'ema26': float(current_price),
                'ema_diff': 0.0,
                'ema_diff_ratio': 0.0,
                'bb_middle': float(current_price),
                'bb_upper': float(current_price * 1.1),
                'bb_lower': float(current_price * 0.9),
                'bb_bandwidth': 0.2,
                'bb_position': 0.5,
                'price_bb_position': 0.5,
                'rsi': 50.0,
                'rsi_overbought': 0.0,
                'rsi_oversold': 0.0,
                'macd_line': 0.0,
                'macd_signal': 0.0,
                'macd_histogram': 0.0,
                'momentum_5': 0.0,
                'momentum_10': 0.0,
                'volatility_annual': 0.0,
                'atr': 0.0,
                'atr_ratio': 0.0,
                'bias_20': 0.0,
                'bias_60': 0.0,
                'price_position': 0.5,
                'price_position_60': 0.5,
                'volume_ma5': 0.0,
                'volume_ma10': 0.0,
                'volume_ratio_ma5': 1.0,
                'volume_ratio_ma10': 1.0,
                'volume_std': 0.0,
                'volume_zscore': 0.0,
                'price_volume_correlation': 0.0,
                'price_volume_correlation_20': 0.0,
                'volume_breakout': 0.0,
                'volume_breakout_strength': 1.0,
                'price_trend_slope': 0.0,
                'price_trend_strength': 0.0,
                'price_trend_5': 0.0,
                'distance_to_support': 0.5,
                'distance_to_resistance': 0.5,
                'support_resistance_range': 0.0,
                'channel_position': 0.5,
                'breakout_high': 0.0,
                'breakout_low': 0.0,
                'ma_bullish_alignment': 0.0,
                'ma_bearish_alignment': 0.0,
                'ma_golden_cross': 0.0,
                'ma_death_cross': 0.0,
                'return_mean': 0.0,
                'return_std': 0.0,
                'return_skewness': 0.0,
                'return_kurtosis': 0.0,
                'sharpe_ratio': 0.0,
                'price_percentile': 0.5,
                'price_zscore': 0.0,
                'momentum_acceleration': 0.0,
                'reversal_signal': 0.0,
                'volatility_ratio': 1.0,
                'high_volatility': 0.0,
                'envelope_position': 0.5,
                'envelope_width': 0.0,
                'price_z_score': 0.0,
                'price_extreme_high': 0.0,
                'price_high': 0.0,
                'price_extreme_low': 0.0,
                'price_low': 0.0,
                'price_normal': 1.0,
                'breakout_high_20': 0.0,
                'breakout_low_20': 0.0,
                'trend_consistency': 0.0,
                'trend_strength': 0.0,
                'momentum_autocorrelation': 0.0,
                'momentum_consistency': 0.5,
            }
            return default_features

        try:
            history = price_history_cache[stock_code]

            # 按日期排序
            sorted_history = sorted(history, key=lambda x: x[0])

            # 提取价格序列，正确解包5个变量
            closes = []
            highs = []
            lows = []
            for item in sorted_history:
                _, close, high, low, _ = item
                closes.append(close)
                highs.append(high)
                lows.append(low)

            # 1. 移动平均线
            for window in window_sizes:
                if len(closes) >= window:
                    ma = np.mean(closes[-window:])
                    features[f'ma{window}'] = float(ma)
                    features[f'price_ma{window}_ratio'] = float(current_price / ma if ma > 0 else 1.0)
                else:
                    # 数据不足时使用可用数据的平均值
                    ma = np.mean(closes) if closes else current_price
                    features[f'ma{window}'] = float(ma)
                    features[f'price_ma{window}_ratio'] = 1.0

            # 2. 指数移动平均线
            if len(closes) >= 12:
                ema12 = self.calculate_ema(closes, 12)
                features['ema12'] = float(ema12)
            else:
                features['ema12'] = float(current_price)

            if len(closes) >= 26:
                ema26 = self.calculate_ema(closes, 26)
                features['ema26'] = float(ema26)
            else:
                features['ema26'] = float(current_price)

            features['ema_diff'] = float(features.get('ema12', current_price) - features.get('ema26', current_price))
            features['ema_diff_ratio'] = float(features['ema_diff'] / current_price if current_price > 0 else 0)

            # 3. 布林带
            if len(closes) >= 20:
                bb_features = self.calculate_bollinger_bands(closes, window=20)
                features.update(bb_features)
            else:
                # 布林带默认值
                features.update({
                    'bb_middle': float(current_price),
                    'bb_upper': float(current_price * 1.1),
                    'bb_lower': float(current_price * 0.9),
                    'bb_bandwidth': 0.2,
                    'bb_position': 0.5,
                    'price_bb_position': 0.5
                })

            # 4. RSI相对强弱指标
            if len(closes) >= 14:
                rsi = self.calculate_rsi(closes, period=14)
                features['rsi'] = float(rsi)
                features['rsi_overbought'] = 1.0 if rsi > 70 else 0.0
                features['rsi_oversold'] = 1.0 if rsi < 30 else 0.0
            else:
                features['rsi'] = 50.0
                features['rsi_overbought'] = 0.0
                features['rsi_oversold'] = 0.0

            # 5. MACD
            if len(closes) >= 26:
                macd_features = self.calculate_macd(closes)
                features.update(macd_features)
            else:
                features.update({
                    'macd_line': 0.0,
                    'macd_signal': 0.0,
                    'macd_histogram': 0.0
                })

            # 6. 动量指标
            if len(closes) >= 5:
                momentum_5 = closes[-1] / closes[-5] - 1 if closes[-5] > 0 else 0
                features['momentum_5'] = float(momentum_5)
            else:
                features['momentum_5'] = 0.0

            if len(closes) >= 10:
                momentum_10 = closes[-1] / closes[-10] - 1 if closes[-10] > 0 else 0
                features['momentum_10'] = float(momentum_10)
            else:
                features['momentum_10'] = 0.0

            # 7. 波动率
            if len(closes) >= 20:
                returns = np.diff(np.log(closes[-20:]))
                volatility = np.std(returns) * np.sqrt(252) if len(returns) > 0 else 0
                features['volatility_annual'] = float(volatility)
            else:
                features['volatility_annual'] = 0.0

            # 8. ATR平均真实波幅
            if len(highs) >= 14 and len(lows) >= 14 and len(closes) >= 15:
                atr = self.calculate_atr(highs, lows, closes, period=14)
                features['atr'] = float(atr)
                features['atr_ratio'] = float(atr / current_price if current_price > 0 else 0)
            else:
                features['atr'] = 0.0
                features['atr_ratio'] = 0.0

            # 9. 乖离率
            if len(closes) >= 20:
                ma20 = np.mean(closes[-20:])
                bias = (current_price - ma20) / ma20 if ma20 > 0 else 0
                features['bias_20'] = float(bias)
            else:
                features['bias_20'] = 0.0

            if len(closes) >= 60:
                ma60 = np.mean(closes[-60:])
                bias_60 = (current_price - ma60) / ma60 if ma60 > 0 else 0
                features['bias_60'] = float(bias_60)
            else:
                features['bias_60'] = 0.0

            # 10. 价格位置特征
            if len(closes) >= 20:
                recent_high = max(closes[-20:])
                recent_low = min(closes[-20:])
                if recent_high > recent_low:
                    price_position = (current_price - recent_low) / (recent_high - recent_low)
                    features['price_position'] = float(price_position)
                else:
                    features['price_position'] = 0.5
            else:
                features['price_position'] = 0.5

            if len(closes) >= 60:
                long_term_high = max(closes[-60:])
                long_term_low = min(closes[-60:])
                if long_term_high > long_term_low:
                    price_position_60 = (current_price - long_term_low) / (long_term_high - long_term_low)
                    features['price_position_60'] = float(price_position_60)
                else:
                    features['price_position_60'] = 0.5
            else:
                features['price_position_60'] = 0.5

            # 11. 成交量特征（将在后续单独计算，此处留空）
            features['volume_ma5'] = 0.0
            features['volume_ma10'] = 0.0
            features['volume_ratio_ma5'] = 1.0
            features['volume_ratio_ma10'] = 1.0
            features['volume_std'] = 0.0
            features['volume_zscore'] = 0.0
            features['price_volume_correlation'] = 0.0
            features['price_volume_correlation_20'] = 0.0
            features['volume_breakout'] = 0.0
            features['volume_breakout_strength'] = 1.0

            # 12. 价格趋势特征
            if len(closes) >= 5:
                # 短期趋势
                price_trend_5 = closes[-1] / closes[-5] - 1 if closes[-5] > 0 else 0
                features['price_trend_5'] = float(price_trend_5)

                # 使用线性回归斜率判断趋势
                x = np.arange(len(closes[-10:]))
                y = closes[-10:]
                if len(y) >= 2:
                    slope, _ = np.polyfit(x, y, 1)
                    features['price_trend_slope'] = float(slope)
                    features['price_trend_strength'] = float(abs(slope) / np.mean(y) if np.mean(y) > 0 else 0)
                else:
                    features['price_trend_slope'] = 0.0
                    features['price_trend_strength'] = 0.0
            else:
                features['price_trend_5'] = 0.0
                features['price_trend_slope'] = 0.0
                features['price_trend_strength'] = 0.0

            # 13. 支撑阻力
            if len(closes) >= 20:
                support = min(closes[-20:])
                resistance = max(closes[-20:])
                features['distance_to_support'] = float(
                    (current_price - support) / current_price if current_price > 0 else 0)
                features['distance_to_resistance'] = float(
                    (resistance - current_price) / current_price if current_price > 0 else 0)
                features['support_resistance_range'] = float(
                    (resistance - support) / current_price if current_price > 0 else 0)
            else:
                features['distance_to_support'] = 0.5
                features['distance_to_resistance'] = 0.5
                features['support_resistance_range'] = 0.0

            # 14. 价格通道
            if len(closes) >= 20:
                high_channel = max(closes[-20:])
                low_channel = min(closes[-20:])
                channel_position = (current_price - low_channel) / (high_channel - low_channel) if (
                                                                                                           high_channel - low_channel) > 0 else 0.5
                features['channel_position'] = float(channel_position)
            else:
                features['channel_position'] = 0.5

            # 15. 价格突破
            if len(closes) >= 20:
                recent_high = max(closes[-20:-1]) if len(closes) >= 21 else max(closes[-20:])
                recent_low = min(closes[-20:-1]) if len(closes) >= 21 else min(closes[-20:])
                features['breakout_high'] = 1.0 if current_price > recent_high else 0.0
                features['breakout_low'] = 1.0 if current_price < recent_low else 0.0
            else:
                features['breakout_high'] = 0.0
                features['breakout_low'] = 0.0

            # 16. 均线排列
            if len(closes) >= 60:
                ma5 = np.mean(closes[-5:])
                ma10 = np.mean(closes[-10:])
                ma20 = np.mean(closes[-20:])
                ma60 = np.mean(closes[-60:])

                # 多头排列
                features['ma_bullish_alignment'] = 1.0 if ma5 > ma10 > ma20 > ma60 else 0.0
                # 空头排列
                features['ma_bearish_alignment'] = 1.0 if ma5 < ma10 < ma20 < ma60 else 0.0
                # 金叉死叉（简化判断）
                features['ma_golden_cross'] = 1.0 if ma5 > ma10 and np.mean(closes[-6:-1]) <= np.mean(
                    closes[-11:-6]) else 0.0
                features['ma_death_cross'] = 1.0 if ma5 < ma10 and np.mean(closes[-6:-1]) >= np.mean(
                    closes[-11:-6]) else 0.0
            else:
                features['ma_bullish_alignment'] = 0.0
                features['ma_bearish_alignment'] = 0.0
                features['ma_golden_cross'] = 0.0
                features['ma_death_cross'] = 0.0

            # 17. 收益率统计
            if len(closes) >= 10:
                returns = []
                for i in range(1, min(10, len(closes))):
                    if closes[-i - 1] > 0:
                        ret = (closes[-i] - closes[-i - 1]) / closes[-i - 1]
                        returns.append(ret)

                if returns:
                    features['return_mean'] = float(np.mean(returns))
                    features['return_std'] = float(np.std(returns))
                    features['return_skewness'] = float(self.safe_skewness(returns))
                    features['return_kurtosis'] = float(self.safe_kurtosis(returns))

                    # 收益率的夏普比率（简化版）
                    if np.std(returns) > 0:
                        features['sharpe_ratio'] = float(np.mean(returns) / np.std(returns) * np.sqrt(252))
                    else:
                        features['sharpe_ratio'] = 0.0
                else:
                    features['return_mean'] = 0.0
                    features['return_std'] = 0.0
                    features['return_skewness'] = 0.0
                    features['return_kurtosis'] = 0.0
                    features['sharpe_ratio'] = 0.0
            else:
                features['return_mean'] = 0.0
                features['return_std'] = 0.0
                features['return_skewness'] = 0.0
                features['return_kurtosis'] = 0.0
                features['sharpe_ratio'] = 0.0

            # 18. 价格分位数
            if len(closes) >= 20:
                price_percentile = sum(1 for price in closes[-20:] if price <= current_price) / 20.0
                features['price_percentile'] = float(price_percentile)
            else:
                features['price_percentile'] = 0.5

            # 19. 价格距离均值的标准差
            if len(closes) >= 20:
                price_mean = np.mean(closes[-20:])
                price_std = np.std(closes[-20:])
                if price_std > 0:
                    features['price_zscore'] = float((current_price - price_mean) / price_std)
                else:
                    features['price_zscore'] = 0.0
            else:
                features['price_zscore'] = 0.0

            # 20. 价格动量反转
            if len(closes) >= 10:
                momentum_5 = closes[-1] / closes[-5] - 1 if closes[-5] > 0 else 0
                momentum_10 = closes[-1] / closes[-10] - 1 if closes[-10] > 0 else 0

                # 动量加速
                if len(closes) >= 15:
                    momentum_prev_5 = closes[-6] / closes[-10] - 1 if closes[-10] > 0 else 0
                    momentum_acceleration = momentum_5 - momentum_prev_5
                    features['momentum_acceleration'] = float(momentum_acceleration)
                else:
                    features['momentum_acceleration'] = 0.0

                # 反转信号
                features['reversal_signal'] = 1.0 if (momentum_5 > 0.05 and momentum_10 < 0) or (
                        momentum_5 < -0.05 and momentum_10 > 0) else 0.0
            else:
                features['momentum_acceleration'] = 0.0
                features['reversal_signal'] = 0.0

            # 21. 波动率聚集（采用1.py的更稳健逻辑）
            if len(closes) >= 20:
                recent_returns = []
                for i in range(1, min(10, len(closes))):
                    if closes[-i - 1] > 0:
                        ret = math.log(closes[-i] / closes[-i - 1])
                        recent_returns.append(ret)

                historical_returns = []
                for i in range(1, min(20, len(closes))):
                    if closes[-i - 1] > 0:
                        ret = math.log(closes[-i] / closes[-i - 1])
                        historical_returns.append(ret)

                if len(historical_returns) >= 5:
                    recent_volatility = np.std(recent_returns) if len(recent_returns) > 1 else 0
                    historical_volatility = np.std(historical_returns)

                    if historical_volatility > 0:
                        volatility_ratio = recent_volatility / historical_volatility
                        features['volatility_ratio'] = float(volatility_ratio)

                        if volatility_ratio > 1.2:
                            features['high_volatility'] = 1.0
                        else:
                            features['high_volatility'] = 0.0

                        features['volatility_increasing'] = 1.0 if volatility_ratio > 1.0 else 0.0
                        features['volatility_ma5'] = float(
                            np.mean(historical_returns[-5:]) if len(historical_returns) >= 5 else 0)
                    else:
                        features['volatility_ratio'] = 1.0
                        features['high_volatility'] = 0.0
                        features['volatility_increasing'] = 0.0
                else:
                    features['volatility_ratio'] = 1.0
                    features['high_volatility'] = 0.0
                    features['volatility_increasing'] = 0.0
            else:
                features['volatility_ratio'] = 1.0
                features['high_volatility'] = 0.0
                features['volatility_increasing'] = 0.0

            # 22. 价格包络线
            if len(closes) >= 20:
                upper_envelope = []
                lower_envelope = []

                for i in range(10, len(closes)):
                    recent = closes[i - 10:i]
                    upper = max(recent)
                    lower = min(recent)
                    upper_envelope.append(upper)
                    lower_envelope.append(lower)

                if upper_envelope and lower_envelope:
                    current_upper = upper_envelope[-1]
                    current_lower = lower_envelope[-1]

                    if current_upper > current_lower:
                        envelope_position = (current_price - current_lower) / (current_upper - current_lower)
                        features['envelope_position'] = float(envelope_position)
                        features['envelope_width'] = float(
                            (current_upper - current_lower) / current_price if current_price > 0 else 0)
                    else:
                        features['envelope_position'] = 0.5
                        features['envelope_width'] = 0.0
                else:
                    features['envelope_position'] = 0.5
                    features['envelope_width'] = 0.0
            else:
                features['envelope_position'] = 0.5
                features['envelope_width'] = 0.0

            # 23. 价格乖离程度
            if len(closes) >= 20:
                ma20 = np.mean(closes[-20:])
                std20 = np.std(closes[-20:])

                if std20 > 0:
                    z_score = (current_price - ma20) / std20
                    features['price_z_score'] = float(z_score)

                    # 乖离程度分类
                    if z_score > 2:
                        features['price_extreme_high'] = 1.0
                        features['price_high'] = 0.0
                        features['price_extreme_low'] = 0.0
                        features['price_low'] = 0.0
                        features['price_normal'] = 0.0
                    elif z_score > 1:
                        features['price_extreme_high'] = 0.0
                        features['price_high'] = 1.0
                        features['price_extreme_low'] = 0.0
                        features['price_low'] = 0.0
                        features['price_normal'] = 0.0
                    elif z_score < -2:
                        features['price_extreme_high'] = 0.0
                        features['price_high'] = 0.0
                        features['price_extreme_low'] = 1.0
                        features['price_low'] = 0.0
                        features['price_normal'] = 0.0
                    elif z_score < -1:
                        features['price_extreme_high'] = 0.0
                        features['price_high'] = 0.0
                        features['price_extreme_low'] = 0.0
                        features['price_low'] = 1.0
                        features['price_normal'] = 0.0
                    else:
                        features['price_extreme_high'] = 0.0
                        features['price_high'] = 0.0
                        features['price_extreme_low'] = 0.0
                        features['price_low'] = 0.0
                        features['price_normal'] = 1.0
                else:
                    features['price_z_score'] = 0.0
                    features['price_extreme_high'] = 0.0
                    features['price_high'] = 0.0
                    features['price_extreme_low'] = 0.0
                    features['price_low'] = 0.0
                    features['price_normal'] = 1.0
            else:
                features['price_z_score'] = 0.0
                features['price_extreme_high'] = 0.0
                features['price_high'] = 0.0
                features['price_extreme_low'] = 0.0
                features['price_low'] = 0.0
                features['price_normal'] = 1.0

            # 24. 价格突破模式
            if len(closes) >= 30:
                # 近期高点和低点
                recent_20_high = max(closes[-20:])
                recent_20_low = min(closes[-20:])

                # 前期高点和低点
                prev_20_high = max(closes[-30:-10]) if len(closes) >= 30 else 0
                prev_20_low = min(closes[-30:-10]) if len(closes) >= 30 else 0

                # 突破判断
                if prev_20_high > 0:
                    features['breakout_high_20'] = 1.0 if recent_20_high > prev_20_high else 0.0
                else:
                    features['breakout_high_20'] = 0.0

                if prev_20_low > 0:
                    features['breakout_low_20'] = 1.0 if recent_20_low < prev_20_low else 0.0
                else:
                    features['breakout_low_20'] = 0.0
            else:
                features['breakout_high_20'] = 0.0
                features['breakout_low_20'] = 0.0

            # 25. 价格趋势一致性
            if len(closes) >= 30:
                # 短期趋势（5日）
                short_trend = closes[-1] / closes[-5] - 1 if closes[-5] > 0 else 0

                # 中期趋势（10日）
                medium_trend = closes[-1] / closes[-10] - 1 if closes[-10] > 0 else 0

                # 长期趋势（20日）
                long_trend = closes[-1] / closes[-20] - 1 if closes[-20] > 0 else 0

                # 趋势一致性得分（三个趋势同向则得高分）
                consistency_score = 0
                if short_trend > 0 and medium_trend > 0 and long_trend > 0:
                    consistency_score = 1.0
                elif short_trend < 0 and medium_trend < 0 and long_trend < 0:
                    consistency_score = -1.0

                features['trend_consistency'] = float(consistency_score)

                # 趋势强度（趋势的绝对值平均值）
                trend_strength = (abs(short_trend) + abs(medium_trend) + abs(long_trend)) / 3
                features['trend_strength'] = float(trend_strength)
            else:
                features['trend_consistency'] = 0.0
                features['trend_strength'] = 0.0

            # 26. 价格动量持续性
            if len(closes) >= 10:
                momentum_values = []
                for i in range(2, min(10, len(closes))):
                    if closes[-i - 2] > 0:
                        momentum = (closes[-i] - closes[-i - 2]) / closes[-i - 2]
                        momentum_values.append(momentum)

                if len(momentum_values) >= 2:
                    # 动量自相关
                    autocorr = np.corrcoef(momentum_values[:-1], momentum_values[1:])[0, 1] if len(
                        momentum_values) > 1 else 0
                    features['momentum_autocorrelation'] = float(autocorr if not np.isnan(autocorr) else 0)

                    # 动量方向一致性
                    positive_momentum = sum(1 for m in momentum_values if m > 0)
                    features['momentum_consistency'] = float(positive_momentum / len(momentum_values))
                else:
                    features['momentum_autocorrelation'] = 0.0
                    features['momentum_consistency'] = 0.5
            else:
                features['momentum_autocorrelation'] = 0.0
                features['momentum_consistency'] = 0.5

        except Exception as e:
            logger.debug(f"计算技术指标特征时出错 {stock_code}: {e}")
            # 出错时返回默认值
            return {
                'ma5': float(current_price),
                'ma10': float(current_price),
                'ma20': float(current_price),
                'ma60': float(current_price),
                'price_ma5_ratio': 1.0,
                'price_ma10_ratio': 1.0,
                'price_ma20_ratio': 1.0,
                'price_ma60_ratio': 1.0,
                'ema12': float(current_price),
                'ema26': float(current_price),
                'ema_diff': 0.0,
                'ema_diff_ratio': 0.0,
                'bb_middle': float(current_price),
                'bb_upper': float(current_price * 1.1),
                'bb_lower': float(current_price * 0.9),
                'bb_bandwidth': 0.2,
                'bb_position': 0.5,
                'price_bb_position': 0.5,
                'rsi': 50.0,
                'rsi_overbought': 0.0,
                'rsi_oversold': 0.0,
                'macd_line': 0.0,
                'macd_signal': 0.0,
                'macd_histogram': 0.0,
                'momentum_5': 0.0,
                'momentum_10': 0.0,
                'volatility_annual': 0.0,
                'atr': 0.0,
                'atr_ratio': 0.0,
                'bias_20': 0.0,
                'bias_60': 0.0,
                'price_position': 0.5,
                'price_position_60': 0.5,
                'volume_ma5': 0.0,
                'volume_ma10': 0.0,
                'volume_ratio_ma5': 1.0,
                'volume_ratio_ma10': 1.0,
                'volume_std': 0.0,
                'volume_zscore': 0.0,
                'price_volume_correlation': 0.0,
                'price_volume_correlation_20': 0.0,
                'volume_breakout': 0.0,
                'volume_breakout_strength': 1.0,
                'price_trend_slope': 0.0,
                'price_trend_strength': 0.0,
                'price_trend_5': 0.0,
                'distance_to_support': 0.5,
                'distance_to_resistance': 0.5,
                'support_resistance_range': 0.0,
                'channel_position': 0.5,
                'breakout_high': 0.0,
                'breakout_low': 0.0,
                'ma_bullish_alignment': 0.0,
                'ma_bearish_alignment': 0.0,
                'ma_golden_cross': 0.0,
                'ma_death_cross': 0.0,
                'return_mean': 0.0,
                'return_std': 0.0,
                'return_skewness': 0.0,
                'return_kurtosis': 0.0,
                'sharpe_ratio': 0.0,
                'price_percentile': 0.5,
                'price_zscore': 0.0,
                'momentum_acceleration': 0.0,
                'reversal_signal': 0.0,
                'volatility_ratio': 1.0,
                'high_volatility': 0.0,
                'envelope_position': 0.5,
                'envelope_width': 0.0,
                'price_z_score': 0.0,
                'price_extreme_high': 0.0,
                'price_high': 0.0,
                'price_extreme_low': 0.0,
                'price_low': 0.0,
                'price_normal': 1.0,
                'breakout_high_20': 0.0,
                'breakout_low_20': 0.0,
                'trend_consistency': 0.0,
                'trend_strength': 0.0,
                'momentum_autocorrelation': 0.0,
                'momentum_consistency': 0.5,
            }

        return features

    def calculate_ema(self, prices, period):
        """计算指数移动平均"""
        if len(prices) < period:
            return prices[-1] if prices else 0

        alpha = 2.0 / (period + 1)
        ema = prices[-period]

        for price in prices[-period + 1:]:
            ema = alpha * price + (1 - alpha) * ema

        return ema

    def calculate_bollinger_bands(self, prices, window=20, num_std=2):
        """计算布林带"""
        if len(prices) < window:
            return {}

        recent_prices = prices[-window:]
        middle_band = np.mean(recent_prices)
        std = np.std(recent_prices)

        upper_band = middle_band + (std * num_std)
        lower_band = middle_band - (std * num_std)

        current_price = prices[-1]
        bandwidth = (upper_band - lower_band) / middle_band if middle_band > 0 else 0
        bb_position = (current_price - lower_band) / (upper_band - lower_band) if (upper_band - lower_band) > 0 else 0.5

        return {
            'bb_middle': float(middle_band),
            'bb_upper': float(upper_band),
            'bb_lower': float(lower_band),
            'bb_bandwidth': float(bandwidth),
            'bb_position': float(bb_position),
            'price_bb_position': float(bb_position)
        }

    def calculate_rsi(self, prices, period=14):
        """计算RSI相对强弱指标"""
        if len(prices) < period + 1:
            return 50.0

        deltas = np.diff(prices[-period - 1:])
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)

        avg_gain = np.mean(gains)
        avg_loss = np.mean(losses)

        if avg_loss == 0:
            return 100.0

        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))

        return rsi

    def calculate_macd(self, prices):
        """计算MACD指标"""
        if len(prices) < 26:
            return {}

        ema12 = self.calculate_ema(prices, 12)
        ema26 = self.calculate_ema(prices, 26)

        macd_line = ema12 - ema26

        # 计算信号线（MACD的9日EMA）
        macd_history = [ema12 - ema26]
        for i in range(1, 9):
            if len(prices) >= 26 + i:
                ema12_i = self.calculate_ema(prices[:-i], 12)
                ema26_i = self.calculate_ema(prices[:-i], 26)
                macd_history.append(ema12_i - ema26_i)

        signal_line = self.calculate_ema(macd_history[::-1], 9) if len(macd_history) >= 9 else macd_line
        histogram = macd_line - signal_line

        return {
            'macd_line': float(macd_line),
            'macd_signal': float(signal_line),
            'macd_histogram': float(histogram)
        }

    def calculate_atr(self, highs, lows, closes, period=14):
        """计算平均真实波幅"""
        if len(highs) < period + 1:
            return 0.0

        tr_values = []
        for i in range(1, period + 1):
            high = highs[-i]
            low = lows[-i]
            prev_close = closes[-i - 1] if i < len(closes) else closes[-i]

            tr1 = high - low
            tr2 = abs(high - prev_close)
            tr3 = abs(low - prev_close)

            tr = max(tr1, tr2, tr3)
            tr_values.append(tr)

        atr = np.mean(tr_values)
        return atr

    def calculate_volume_features(self, stock_code, current_volume, price_history_cache):
        """计算成交量相关特征（修复成交量提取）"""
        if stock_code not in price_history_cache or len(price_history_cache[stock_code]) < 20:
            return {}

        features = {}
        history = price_history_cache[stock_code]

        # 正确提取成交量和价格序列
        volumes = []
        closes = []
        for item in history:
            if len(item) >= 5:
                _, close, _, _, volume = item
                closes.append(close)
                volumes.append(volume)
            else:
                continue

        if len(volumes) < 10:
            return features

        # 1. 成交量移动平均
        volume_ma5 = np.mean(volumes[-5:]) if len(volumes) >= 5 else current_volume
        volume_ma10 = np.mean(volumes[-10:]) if len(volumes) >= 10 else current_volume

        features['volume_ma5'] = float(volume_ma5)
        features['volume_ma10'] = float(volume_ma10)
        features['volume_ratio_ma5'] = float(current_volume / volume_ma5 if volume_ma5 > 0 else 1.0)
        features['volume_ratio_ma10'] = float(current_volume / volume_ma10 if volume_ma10 > 0 else 1.0)

        # 2. 成交量标准差
        if len(volumes) >= 20:
            volume_std = np.std(volumes[-20:])
            features['volume_std'] = float(volume_std)
            features['volume_zscore'] = float((current_volume - volume_ma10) / volume_std if volume_std > 0 else 0)

        # 3. 量价关系
        if len(closes) >= 5:
            price_change = closes[-1] / closes[-5] - 1 if closes[-5] > 0 else 0
            volume_change = current_volume / volumes[-5] - 1 if volumes[-5] > 0 else 0
            features['price_volume_correlation'] = 1.0 if (price_change > 0 and volume_change > 0) or (
                    price_change < 0 and volume_change < 0) else 0.0

            # 量价相关系数
            if len(closes) >= 20 and len(volumes) >= 20:
                price_changes = []
                volume_changes = []
                for i in range(1, min(20, len(closes))):
                    if closes[-i - 1] > 0 and volumes[-i - 1] > 0:
                        price_changes.append((closes[-i] - closes[-i - 1]) / closes[-i - 1])
                        volume_changes.append((volumes[-i] - volumes[-i - 1]) / volumes[-i - 1])

                if len(price_changes) > 1:
                    correlation = np.corrcoef(price_changes, volume_changes)[0, 1]
                    features['price_volume_correlation_20'] = float(correlation if not np.isnan(correlation) else 0)

        # 4. 成交量突破
        if len(volumes) >= 20:
            volume_max_20 = max(volumes[-20:])
            features['volume_breakout'] = 1.0 if current_volume > volume_max_20 else 0.0

            if volume_max_20 > 0:
                features['volume_breakout_strength'] = float(current_volume / volume_max_20)

        return features

    def calculate_price_pattern_features(self, stock_code, current_price, price_history_cache):
        """计算价格形态特征（修复解包）"""
        if stock_code not in price_history_cache or len(price_history_cache[stock_code]) < 10:
            return {}

        features = {}
        history = price_history_cache[stock_code]
        sorted_history = sorted(history, key=lambda x: x[0])
        closes = []
        for item in sorted_history:
            _, close, _, _, _ = item
            closes.append(close)

        # 1. 价格趋势
        if len(closes) >= 5:
            # 短期趋势
            price_trend_5 = closes[-1] / closes[-5] - 1 if closes[-5] > 0 else 0
            # 使用线性回归斜率判断趋势
            x = np.arange(len(closes[-10:]))
            y = closes[-10:]
            if len(y) >= 2:
                slope, _ = np.polyfit(x, y, 1)
                features['price_trend_slope'] = float(slope)
                features['price_trend_strength'] = float(abs(slope) / np.mean(y) if np.mean(y) > 0 else 0)

            features['price_trend_5'] = float(price_trend_5)

        # 2. 支撑阻力
        if len(closes) >= 20:
            support = min(closes[-20:])
            resistance = max(closes[-20:])
            features['distance_to_support'] = float(
                (current_price - support) / current_price if current_price > 0 else 0)
            features['distance_to_resistance'] = float(
                (resistance - current_price) / current_price if current_price > 0 else 0)
            features['support_resistance_range'] = float(
                (resistance - support) / current_price if current_price > 0 else 0)

        # 3. 价格通道
        if len(closes) >= 20:
            high_channel = max(closes[-20:])
            low_channel = min(closes[-20:])
            channel_position = (current_price - low_channel) / (high_channel - low_channel) if (
                                                                                                       high_channel - low_channel) > 0 else 0.5
            features['channel_position'] = float(channel_position)

        # 4. 价格突破
        if len(closes) >= 20:
            recent_high = max(closes[-20:-1])  # 排除当前日
            recent_low = min(closes[-20:-1])
            features['breakout_high'] = 1.0 if current_price > recent_high else 0.0
            features['breakout_low'] = 1.0 if current_price < recent_low else 0.0

        # 5. 均线排列
        if len(closes) >= 60:
            ma5 = np.mean(closes[-5:])
            ma10 = np.mean(closes[-10:])
            ma20 = np.mean(closes[-20:])
            ma60 = np.mean(closes[-60:])

            # 多头排列
            features['ma_bullish_alignment'] = 1.0 if ma5 > ma10 > ma20 > ma60 else 0.0
            # 空头排列
            features['ma_bearish_alignment'] = 1.0 if ma5 < ma10 < ma20 < ma60 else 0.0
            # 金叉死叉
            features['ma_golden_cross'] = 1.0 if ma5 > ma10 and np.mean(closes[-6:-1]) <= np.mean(
                closes[-11:-6]) else 0.0
            features['ma_death_cross'] = 1.0 if ma5 < ma10 and np.mean(closes[-6:-1]) >= np.mean(
                closes[-11:-6]) else 0.0

        return features

    def calculate_market_sentiment_features(self, date_str, current_prices_dict, stock_data_dict):
        """计算市场情绪特征（基于当前日数据）- 重写为1.py版本，确保返回完整特征"""
        features = {
            'market_up_ratio': 0.0,
            'market_down_ratio': 0.0,
            'market_limit_up_ratio': 0.0,
            'market_limit_down_ratio': 0.0,
            'market_strength_ratio': 0.0,
            'market_weakness_ratio': 0.0,
            'market_avg_return': 0.0,
            'market_return_std': 0.0,
            'market_volatility': 0.0,
            'market_volatility_20': 0.0,
            'market_up_amount_ratio': 0.0,
            'market_down_amount_ratio': 0.0,
            'market_amount_concentration': 0.0,
        }

        if not current_prices_dict:
            logger.warning(f"日期 {date_str}: current_prices_dict 为空")
            return features

        total_stocks = len(current_prices_dict)
        logger.info(f"日期 {date_str}: 开始计算市场情绪特征，总股票数: {total_stocks}")

        up_count = 0
        down_count = 0
        limit_up_count = 0
        limit_down_count = 0
        strong_up_count = 0  # 涨幅>1%
        strong_down_count = 0  # 跌幅>1%
        valid_stocks = 0
        returns = []

        for stock_code, price_info in current_prices_dict.items():
            if valid_stocks == 0:
                logger.debug(f"第一个股票 {stock_code} 的数据结构: {list(price_info.keys())}")
                logger.debug(f"open={price_info.get('open')}, close={price_info.get('close')}")

            if 'open' in price_info and 'close' in price_info:
                open_price = price_info['open']
                close_price = price_info['close']

                if open_price is not None and close_price is not None and open_price > 0:
                    daily_return = (close_price - open_price) / open_price
                    returns.append(daily_return)
                    valid_stocks += 1

                    if daily_return > 0:
                        up_count += 1
                        if daily_return > 0.01:
                            strong_up_count += 1
                    elif daily_return < 0:
                        down_count += 1
                        if daily_return < -0.01:
                            strong_down_count += 1

                    # 简单判断涨跌停（接近10%）
                    if daily_return > 0.095:
                        limit_up_count += 1
                    elif daily_return < -0.095:
                        limit_down_count += 1
                else:
                    logger.debug(f"股票 {stock_code} 数据无效: open={open_price}, close={close_price}")
            else:
                logger.debug(f"股票 {stock_code} 缺少open或close字段")

        logger.info(f"日期 {date_str}: 有效股票数: {valid_stocks}/{total_stocks}")
        logger.info(
            f"日期 {date_str}: 上涨: {up_count}, 下跌: {down_count}, 涨停: {limit_up_count}, 跌停: {limit_down_count}")

        if valid_stocks > 0:
            valid_stocks = float(valid_stocks)
            features['market_up_ratio'] = float(up_count / valid_stocks)
            features['market_down_ratio'] = float(down_count / valid_stocks)
            features['market_limit_up_ratio'] = float(limit_up_count / valid_stocks)
            features['market_limit_down_ratio'] = float(limit_down_count / valid_stocks)
            features['market_strength_ratio'] = float(strong_up_count / valid_stocks)
            features['market_weakness_ratio'] = float(strong_down_count / valid_stocks)

        if returns:
            features['market_avg_return'] = float(np.mean(returns))
            features['market_return_std'] = float(np.std(returns))
            logger.info(
                f"日期 {date_str}: 平均收益率: {features['market_avg_return']:.6f}, 标准差: {features['market_return_std']:.6f}")

            if len(returns) >= 5:
                features['market_volatility'] = float(np.std(returns[-5:]) * np.sqrt(252))
            if len(returns) >= 20:
                features['market_volatility_20'] = float(np.std(returns[-20:]) * np.sqrt(252))
        else:
            logger.warning(f"日期 {date_str}: 没有有效的收益率数据")

        # 资金流向特征
        total_amount = 0
        total_up_amount = 0
        total_down_amount = 0

        for stock_code, price_info in current_prices_dict.items():
            amount = price_info.get('amount', 0)
            if amount is not None:
                total_amount += amount

            if 'open' in price_info and 'close' in price_info:
                open_price = price_info['open']
                close_price = price_info['close']
                if open_price is not None and close_price is not None and open_price > 0:
                    daily_return = (close_price - open_price) / open_price
                    if daily_return > 0:
                        total_up_amount += amount
                    elif daily_return < 0:
                        total_down_amount += amount

        if total_amount > 0:
            features['market_up_amount_ratio'] = float(total_up_amount / total_amount)
            features['market_down_amount_ratio'] = float(total_down_amount / total_amount)
            features['market_amount_concentration'] = float(
                1.0 - (abs(total_up_amount - total_down_amount) / total_amount)
            )
            logger.info(f"日期 {date_str}: 资金流向 - 上涨资金占比: {features['market_up_amount_ratio']:.4f}")

        # 记录最终特征值
        logger.info(f"日期 {date_str}: 市场情绪特征计算结果:")
        for key, value in features.items():
            if value != 0.0:
                logger.info(f"  {key}: {value:.4f}")

        return features

    def calculate_statistical_features(self, stock_code, current_price, price_history_cache):
        """计算统计特征（修复解包）"""
        if stock_code not in price_history_cache or len(price_history_cache[stock_code]) < 20:
            return {}

        features = {}
        history = price_history_cache[stock_code]
        sorted_history = sorted(history, key=lambda x: x[0])
        closes = []
        for item in sorted_history:
            _, close, _, _, _ = item
            closes.append(close)

        # 1. 收益率统计
        if len(closes) >= 10:
            returns = []
            for i in range(1, min(10, len(closes))):
                if closes[-i - 1] > 0:
                    ret = (closes[-i] - closes[-i - 1]) / closes[-i - 1]
                    returns.append(ret)

            if returns:
                features['return_mean'] = float(np.mean(returns))
                features['return_std'] = float(np.std(returns))
                features['return_skewness'] = float(self.safe_skewness(returns))
                features['return_kurtosis'] = float(self.safe_kurtosis(returns))

                # 收益率的夏普比率（简化版）
                if np.std(returns) > 0:
                    features['sharpe_ratio'] = float(np.mean(returns) / np.std(returns) * np.sqrt(252))

        # 2. 价格分位数
        if len(closes) >= 20:
            price_percentile = sum(1 for price in closes[-20:] if price <= current_price) / 20.0
            features['price_percentile'] = float(price_percentile)

        # 3. 价格距离均值的标准差
        if len(closes) >= 20:
            price_mean = np.mean(closes[-20:])
            price_std = np.std(closes[-20:])
            if price_std > 0:
                features['price_zscore'] = float((current_price - price_mean) / price_std)

        # 4. 价格动量反转
        if len(closes) >= 10:
            momentum_5 = closes[-1] / closes[-5] - 1 if closes[-5] > 0 else 0
            momentum_10 = closes[-1] / closes[-10] - 1 if closes[-10] > 0 else 0

            # 动量加速
            if len(closes) >= 15:
                momentum_prev_5 = closes[-6] / closes[-10] - 1 if closes[-10] > 0 else 0
                momentum_acceleration = momentum_5 - momentum_prev_5
                features['momentum_acceleration'] = float(momentum_acceleration)

            # 反转信号
            features['reversal_signal'] = 1.0 if (momentum_5 > 0.05 and momentum_10 < 0) or (
                    momentum_5 < -0.05 and momentum_10 > 0) else 0.0

        # 5. 波动率聚集（使用之前计算的 volatility_ratio，这里不需要重复）
        # 保持与1.py一致，不在此重复计算

        return features

    def calculate_time_features(self, date_str):
        """计算时间相关特征 - 补充季节特征"""
        features = {}

        try:
            dt = datetime.strptime(date_str, '%Y%m%d')

            # 1. 月份特征
            month = dt.month
            features['month'] = float(month)
            features['month_sin'] = float(np.sin(2 * np.pi * month / 12))
            features['month_cos'] = float(np.cos(2 * np.pi * month / 12))

            # 2. 季度特征
            quarter = (month - 1) // 3 + 1
            features['quarter'] = float(quarter)

            # 季节特征
            if month in [12, 1, 2]:
                season = 1  # 冬季
            elif month in [3, 4, 5]:
                season = 2  # 春季
            elif month in [6, 7, 8]:
                season = 3  # 夏季
            else:
                season = 4  # 秋季

            features['season'] = float(season)
            features['season_sin'] = float(np.sin(2 * np.pi * season / 4))
            features['season_cos'] = float(np.cos(2 * np.pi * season / 4))

            # 3. 周几特征
            weekday = dt.weekday()  # 0=周一, 6=周日
            features['weekday'] = float(weekday)
            features['is_monday'] = 1.0 if weekday == 0 else 0.0
            features['is_friday'] = 1.0 if weekday == 4 else 0.0

            # 补充：是否为周末前（周四、周五）
            features['is_before_weekend'] = 1.0 if weekday >= 3 else 0.0

            # 4. 月中位置
            day_of_month = dt.day
            month_length = 31  # 简化处理
            features['month_position'] = float(day_of_month / month_length)

            # 补充：是否为月初、月中、月末
            if day_of_month <= 10:
                features['month_phase'] = 0.0  # 月初
            elif day_of_month <= 20:
                features['month_phase'] = 0.5  # 月中
            else:
                features['month_phase'] = 1.0  # 月末

            # 5. 季度末效应
            is_quarter_end = 1.0 if month in [3, 6, 9, 12] and day_of_month >= 25 else 0.0
            features['is_quarter_end'] = float(is_quarter_end)

            # 6. 月初效应
            is_month_begin = 1.0 if day_of_month <= 5 else 0.0
            features['is_month_begin'] = float(is_month_begin)

            # 7. 年末效应
            is_year_end = 1.0 if month == 12 and day_of_month >= 20 else 0.0
            features['is_year_end'] = float(is_year_end)

            # 8. 是否为半年度末（6月或12月最后一周）
            is_half_year_end = 1.0 if month in [6, 12] and day_of_month >= 25 else 0.0
            features['is_half_year_end'] = float(is_half_year_end)

            # 9. 一年中的第几天（归一化）
            day_of_year = dt.timetuple().tm_yday
            features['day_of_year'] = float(day_of_year)
            features['day_of_year_norm'] = float(day_of_year / 365.0)

            # 10. 是否为月初第一个交易日（简化）
            features['is_month_first_trading_day'] = 1.0 if day_of_month <= 3 else 0.0

        except Exception as e:
            logger.debug(f"计算时间特征时出错: {e}")

        return features

    def extract_features_simple(self, stock_code, stock_data, minute_records=None):
        """简化版特征提取，仅提取基本的数值特征用于统计信息收集"""
        features = {}

        # 基本信息
        if stock_code in self.stock_info:
            info = self.stock_info[stock_code]
            features['total_mv'] = float(info.get('total_mv', 0))
            features['circ_mv'] = float(info.get('circ_mv', 0))

        # 从股票数据中提取更多信息
        if 'i' in stock_data and stock_data['i']:
            info = stock_data['i']
            features['adj_factor'] = float(info.get('adj_factor', 0))
            features['latest_adj_factor'] = float(info.get('latest_adj_factor', 0))

            # 提取板块信息作为特征
            if 'xt_bk' in info and info['xt_bk']:
                features['sector_count'] = len(info['xt_bk'])

        # 价格特征
        if 'd' in stock_data and stock_data['d']:
            price_data = stock_data['d']

            # 解析所有分钟数据
            minute_data_list = []
            for record in price_data:
                minute_data = self.parse_minute_data(record)
                if minute_data:
                    minute_data_list.append(minute_data)

            if minute_data_list:
                # 从分钟数据中提取日级别特征
                closes = [record['close'] for record in minute_data_list]
                opens = [record['open'] for record in minute_data_list]
                highs = [record['high'] for record in minute_data_list]
                lows = [record['low'] for record in minute_data_list]
                volumes = [record['volume'] for record in minute_data_list]
                amounts = [record['amount'] for record in minute_data_list]

                if closes and len(closes) > 1:
                    current_price = closes[-1]
                    current_open = opens[0] if opens else current_price  # 修正为第一个开盘价
                    current_high = max(highs) if highs else current_price
                    current_low = min(lows) if lows else current_price
                    current_volume = sum(volumes)
                    current_amount = sum(amounts)

                    features['last_price'] = current_price
                    features['price_mean'] = float(np.mean(closes))
                    features['volume_total'] = float(current_volume)
                    features['amount_total'] = float(current_amount)
                    features['current_high'] = current_high
                    features['current_low'] = current_low
                    features['open_price'] = current_open

                    # 当日涨跌幅
                    if current_open > 0:
                        daily_return = (current_price - current_open) / current_open
                        features['daily_return'] = float(daily_return)

                    # 日内振幅
                    if current_price > 0:
                        features['intraday_range'] = (current_high - current_low) / current_price

                    # 计算涨跌停相关特征
                    limit_status = self.check_limit_up_status(stock_code, current_price, current_high, current_low)
                    features['amplitude'] = float(limit_status['amplitude'])

                    # 距离涨跌停的百分比
                    features['distance_to_limit_up'] = (limit_status[
                                                            'limit_up_price'] - current_high) / current_price if current_price > 0 else 0
                    features['distance_to_limit_down'] = (current_low - limit_status[
                        'limit_down_price']) / current_price if current_price > 0 else 0

                    # 计算日内对数收益率特征（基于分钟数据）
                    minute_log_returns = []
                    for i in range(1, len(closes)):
                        if closes[i - 1] > 0 and closes[i] > 0:
                            log_ret = math.log(closes[i] / closes[i - 1])
                            minute_log_returns.append(log_ret)

                    if minute_log_returns:
                        features['log_return_mean'] = float(np.mean(minute_log_returns))
                        features['log_return_std'] = float(np.std(minute_log_returns))
                        features['log_return_skew'] = float(self.safe_skewness(minute_log_returns))
                        features['log_return_kurtosis'] = float(self.safe_kurtosis(minute_log_returns))

                        # 日内收益的正负比例
                        positive_ratio = sum(1 for r in minute_log_returns if r > 0) / len(minute_log_returns)
                        features['log_return_positive_ratio'] = float(positive_ratio)

                    # 传统波动率特征（基于简单收益率）
                    minute_returns = [(closes[i] - closes[i - 1]) / (closes[i - 1] + 1e-8)
                                      for i in range(1, len(closes))]
                    features['volatility'] = float(np.std(minute_returns)) if minute_returns else 0.0

                    # 添加更多价格特征
                    features['price_range'] = max(closes) - min(closes)
                    features['price_range_ratio'] = features['price_range'] / features['price_mean'] if features[
                                                                                                            'price_mean'] > 0 else 0

                    # 平均每分钟成交额
                    if len(minute_data_list) > 0:
                        avg_minute_amount = current_amount / len(minute_data_list)
                        features['avg_minute_amount'] = float(avg_minute_amount)

                    # 平均每分钟成交量
                    if len(minute_data_list) > 0:
                        avg_minute_volume = current_volume / len(minute_data_list)
                        features['avg_minute_volume'] = float(avg_minute_volume)

                    # 量价比（成交额/成交量）
                    if current_volume > 0:
                        avg_trade_price = current_amount / current_volume
                        features['avg_trade_price'] = float(avg_trade_price)

        # 添加基于分钟数据的简单特征
        if minute_records and len(minute_records) >= 10:
            # 只提取几个核心特征用于统计
            closes = [record['close'] for record in minute_records]
            volumes = [record['volume'] for record in minute_records]
            amounts = [record['amount'] for record in minute_records]

            features['minute_volume_mean'] = float(np.mean(volumes)) if volumes else 0.0
            features['minute_volume_std'] = float(np.std(volumes)) if len(volumes) > 1 else 0.0
            features['minute_volume_max'] = float(max(volumes)) if volumes else 0.0
            features['minute_volume_range'] = float(max(volumes) - min(volumes)) if volumes else 0.0

        # 移除可能无效的特征值
        features = self._clean_features(features)

        return features

    def calculate_price_statistical_features(self, minute_records):
        """计算价格统计特征（补充）"""
        features = {}

        if not minute_records or len(minute_records) < 10:
            return features

        closes = [record['close'] for record in minute_records]
        highs = [record['high'] for record in minute_records]
        lows = [record['low'] for record in minute_records]
        volumes = [record['volume'] for record in minute_records]

        # 1. 价格分布特征
        if len(closes) >= 10:
            price_mean = np.mean(closes)
            price_std = np.std(closes)
            price_cv = price_std / price_mean if price_mean > 0 else 0  # 变异系数
            features['price_cv'] = float(price_cv)

            # 价格分位数
            q1 = np.percentile(closes, 25)
            q3 = np.percentile(closes, 75)
            iqr = q3 - q1
            features['price_iqr'] = float(iqr)
            features['price_iqr_ratio'] = float(iqr / price_mean if price_mean > 0 else 0)

        # 2. 价格稳定性指标
        if len(closes) >= 5:
            # 收盘价稳定性（最后5分钟）
            last_5_closes = closes[-5:]
            last_5_std = np.std(last_5_closes)
            last_5_mean = np.mean(last_5_closes)
            features['last_5min_stability'] = float(1.0 / (1.0 + last_5_std / last_5_mean) if last_5_mean > 0 else 1.0)

        # 3. 价格弹性（高低价关系）
        if len(highs) >= 5 and len(lows) >= 5:
            recent_high_avg = np.mean(highs[-5:])
            recent_low_avg = np.mean(lows[-5:])
            if recent_low_avg > 0:
                features['price_elasticity'] = float((recent_high_avg - recent_low_avg) / recent_low_avg)

        # 4. 成交量加权价格
        if len(closes) >= 5 and len(volumes) >= 5:
            vwap = np.sum(np.array(closes[-5:]) * np.array(volumes[-5:])) / np.sum(volumes[-5:]) if np.sum(
                volumes[-5:]) > 0 else 0
            current_price = closes[-1]
            features['vwap'] = float(vwap)
            features['price_vwap_ratio'] = float(current_price / vwap if vwap > 0 else 1.0)

        return features

    def calculate_market_microstructure_features(self, minute_records):
        """计算市场微观结构特征"""
        features = {}

        if not minute_records or len(minute_records) < 10:
            return features

        closes = [record['close'] for record in minute_records]
        volumes = [record['volume'] for record in minute_records]
        amounts = [record['amount'] for record in minute_records]

        # 1. 买卖失衡（基于价格变动和成交量）
        if len(closes) >= 5:
            price_changes = []
            volume_changes = []

            for i in range(1, min(5, len(closes))):
                price_change = (closes[-i] - closes[-i - 1]) / closes[-i - 1] if closes[-i - 1] > 0 else 0
                volume_change = (volumes[-i] - volumes[-i - 1]) / volumes[-i - 1] if volumes[-i - 1] > 0 else 0

                price_changes.append(price_change)
                volume_changes.append(volume_change)

            if price_changes and volume_changes:
                # 计算买卖压力
                buy_pressure = sum(1 for pc, vc in zip(price_changes, volume_changes) if pc > 0 and vc > 0)
                sell_pressure = sum(1 for pc, vc in zip(price_changes, volume_changes) if pc < 0 and vc > 0)

                total_pressure = buy_pressure + sell_pressure
                if total_pressure > 0:
                    features['buy_sell_ratio'] = float(buy_pressure / total_pressure)

        # 2. 大单特征（假设大单为成交量大于平均值的2倍）
        if volumes:
            avg_volume = np.mean(volumes)
            std_volume = np.std(volumes)

            if std_volume > 0:
                large_orders = sum(1 for v in volumes if v > avg_volume + std_volume)
                features['large_order_ratio'] = float(large_orders / len(volumes))
                features['large_order_volume_ratio'] = float(
                    sum(v for v in volumes if v > avg_volume + std_volume) / sum(volumes) if sum(volumes) > 0 else 0)

        # 3. 成交密集度
        if volumes and len(volumes) >= 10:
            # 最近10分钟成交量占比
            recent_volume = sum(volumes[-10:])
            total_volume = sum(volumes)
            features['recent_volume_concentration'] = float(recent_volume / total_volume if total_volume > 0 else 0)

        # 4. 价格连续性（有多少分钟价格是连续上涨/下跌的）
        if len(closes) >= 10:
            consecutive_up = 0
            consecutive_down = 0
            max_consecutive_up = 0
            max_consecutive_down = 0

            for i in range(len(closes) - 1, max(0, len(closes) - 10), -1):
                if closes[i] > closes[i - 1]:
                    consecutive_up += 1
                    consecutive_down = 0
                    max_consecutive_up = max(max_consecutive_up, consecutive_up)
                elif closes[i] < closes[i - 1]:
                    consecutive_down += 1
                    consecutive_up = 0
                    max_consecutive_down = max(max_consecutive_down, consecutive_down)
                else:
                    consecutive_up = 0
                    consecutive_down = 0

            features['max_consecutive_up'] = float(max_consecutive_up)
            features['max_consecutive_down'] = float(max_consecutive_down)

        return features

    def calculate_order_flow_features(self, minute_records):
        """计算订单流特征（基于价量关系）"""
        features = {}

        if not minute_records or len(minute_records) < 10:
            return features

        closes = [record['close'] for record in minute_records]
        opens = [record['open'] for record in minute_records]
        volumes = [record['volume'] for record in minute_records]
        amounts = [record['amount'] for record in minute_records]

        # 1. 价差特征（开盘-收盘价差）
        if len(closes) >= 5 and len(opens) >= 5:
            recent_spreads = []
            for i in range(1, min(5, len(closes))):
                if opens[-i] > 0:
                    spread = (closes[-i] - opens[-i]) / opens[-i]
                    recent_spreads.append(spread)

            if recent_spreads:
                features['avg_recent_spread'] = float(np.mean(recent_spreads))
                features['spread_volatility'] = float(np.std(recent_spreads))

        # 2. 成交量价格弹性
        if len(closes) >= 10:
            price_elasticity_scores = []
            for i in range(2, min(10, len(closes))):
                if closes[-i - 1] > 0 and volumes[-i - 1] > 0:
                    price_change = (closes[-i] - closes[-i - 1]) / closes[-i - 1]
                    volume_change = (volumes[-i] - volumes[-i - 1]) / volumes[-i - 1]

                    if volume_change != 0:
                        elasticity = price_change / volume_change
                        price_elasticity_scores.append(elasticity)

            if price_elasticity_scores:
                features['price_elasticity_avg'] = float(np.mean(price_elasticity_scores))
                features['price_elasticity_std'] = float(np.std(price_elasticity_scores))

        # 3. 平均成交金额特征
        if amounts and volumes:
            avg_trade_sizes = []
            for i in range(len(amounts)):
                if volumes[i] > 0:
                    avg_trade_sizes.append(amounts[i] / volumes[i])

            if avg_trade_sizes:
                features['avg_trade_size_mean'] = float(np.mean(avg_trade_sizes))
                features['avg_trade_size_std'] = float(np.std(avg_trade_sizes))

                # 大单小单比例
                mean_size = np.mean(avg_trade_sizes)
                std_size = np.std(avg_trade_sizes)
                if std_size > 0:
                    large_trades = sum(1 for size in avg_trade_sizes if size > mean_size + std_size)
                    small_trades = sum(1 for size in avg_trade_sizes if size < mean_size - std_size)
                    features['large_trade_ratio'] = float(large_trades / len(avg_trade_sizes))
                    features['small_trade_ratio'] = float(small_trades / len(avg_trade_sizes))

        return features

    def calculate_pattern_recognition_features(self, stock_code, current_price, price_history_cache):
        """计算模式识别特征（修复解包）"""
        features = {}
        if stock_code not in price_history_cache or len(price_history_cache[stock_code]) < 20:
            return features

        history = price_history_cache[stock_code]
        sorted_history = sorted(history, key=lambda x: x[0])
        closes = []
        for item in sorted_history:
            _, close, _, _, _ = item
            closes.append(close)

        if len(closes) < 10:
            return features

        # 1. 价格包络线
        if len(closes) >= 20:
            upper_envelope = []
            lower_envelope = []

            for i in range(10, len(closes)):
                recent = closes[i - 10:i]
                upper = max(recent)
                lower = min(recent)
                upper_envelope.append(upper)
                lower_envelope.append(lower)

            if upper_envelope and lower_envelope:
                current_upper = upper_envelope[-1]
                current_lower = lower_envelope[-1]

                if current_upper > current_lower:
                    envelope_position = (current_price - current_lower) / (current_upper - current_lower)
                    features['envelope_position'] = float(envelope_position)
                    features['envelope_width'] = float(
                        (current_upper - current_lower) / current_price if current_price > 0 else 0)

        # 2. 价格乖离程度
        if len(closes) >= 20:
            ma20 = np.mean(closes[-20:])
            std20 = np.std(closes[-20:])

            if std20 > 0:
                z_score = (current_price - ma20) / std20
                features['price_z_score'] = float(z_score)

                # 乖离程度分类
                if z_score > 2:
                    features['price_extreme_high'] = 1.0
                elif z_score > 1:
                    features['price_high'] = 1.0
                elif z_score < -2:
                    features['price_extreme_low'] = 1.0
                elif z_score < -1:
                    features['price_low'] = 1.0
                else:
                    features['price_normal'] = 1.0

        # 3. 价格突破模式
        if len(closes) >= 30:
            # 近期高点和低点
            recent_20_high = max(closes[-20:])
            recent_20_low = min(closes[-20:])

            # 前期高点和低点
            prev_20_high = max(closes[-30:-10]) if len(closes) >= 30 else 0
            prev_20_low = min(closes[-30:-10]) if len(closes) >= 30 else 0

            # 突破判断
            if prev_20_high > 0:
                features['breakout_high_20'] = 1.0 if recent_20_high > prev_20_high else 0.0
            if prev_20_low > 0:
                features['breakout_low_20'] = 1.0 if recent_20_low < prev_20_low else 0.0

        # 4. 价格趋势一致性
        if len(closes) >= 30:
            # 短期趋势（5日）
            short_trend = closes[-1] / closes[-5] - 1 if closes[-5] > 0 else 0

            # 中期趋势（10日）
            medium_trend = closes[-1] / closes[-10] - 1 if closes[-10] > 0 else 0

            # 长期趋势（20日）
            long_trend = closes[-1] / closes[-20] - 1 if closes[-20] > 0 else 0

            # 趋势一致性得分（三个趋势同向则得高分）
            consistency_score = 0
            if short_trend > 0 and medium_trend > 0 and long_trend > 0:
                consistency_score = 1.0
            elif short_trend < 0 and medium_trend < 0 and long_trend < 0:
                consistency_score = -1.0

            features['trend_consistency'] = float(consistency_score)

            # 趋势强度（趋势的绝对值平均值）
            trend_strength = (abs(short_trend) + abs(medium_trend) + abs(long_trend)) / 3
            features['trend_strength'] = float(trend_strength)

        # 5. 价格动量持续性
        if len(closes) >= 10:
            momentum_values = []
            for i in range(2, min(10, len(closes))):
                if closes[-i - 2] > 0:
                    momentum = (closes[-i] - closes[-i - 2]) / closes[-i - 2]
                    momentum_values.append(momentum)

            if len(momentum_values) >= 2:
                # 动量自相关
                autocorr = np.corrcoef(momentum_values[:-1], momentum_values[1:])[0, 1] if len(
                    momentum_values) > 1 else 0
                features['momentum_autocorrelation'] = float(autocorr if not np.isnan(autocorr) else 0)

                # 动量方向一致性
                positive_momentum = sum(1 for m in momentum_values if m > 0)
                features['momentum_consistency'] = float(positive_momentum / len(momentum_values))

        return features

    def calculate_market_timing_features(self, date_str):
        """计算市场择时特征 - 补充更多时间效应"""
        features = {}

        try:
            dt = datetime.strptime(date_str, '%Y%m%d')
            month = dt.month
            day_of_month = dt.day
            weekday = dt.weekday()

            # 1. 季节效应
            if month in [1, 2]:  # 冬季
                features['winter_effect'] = 1.0
                features['spring_effect'] = 0.0
                features['summer_effect'] = 0.0
                features['autumn_effect'] = 0.0
            elif month in [3, 4, 5]:  # 春季
                features['winter_effect'] = 0.0
                features['spring_effect'] = 1.0
                features['summer_effect'] = 0.0
                features['autumn_effect'] = 0.0
            elif month in [6, 7, 8]:  # 夏季
                features['winter_effect'] = 0.0
                features['spring_effect'] = 0.0
                features['summer_effect'] = 1.0
                features['autumn_effect'] = 0.0
            else:  # 秋季
                features['winter_effect'] = 0.0
                features['spring_effect'] = 0.0
                features['summer_effect'] = 0.0
                features['autumn_effect'] = 1.0

            # 2. 周一/周五效应
            if weekday == 0:  # 周一
                features['monday_effect'] = 1.0
                features['friday_effect'] = 0.0
            elif weekday == 4:  # 周五
                features['monday_effect'] = 0.0
                features['friday_effect'] = 1.0
            else:
                features['monday_effect'] = 0.0
                features['friday_effect'] = 0.0

            # 3. 月末/月初效应
            if day_of_month <= 3:  # 月初
                features['month_begin_effect'] = 1.0
                features['month_end_effect'] = 0.0
            elif day_of_month >= 28:  # 月末
                features['month_begin_effect'] = 0.0
                features['month_end_effect'] = 1.0
            else:
                features['month_begin_effect'] = 0.0
                features['month_end_effect'] = 0.0

            # 4. 季度效应
            if month in [3, 6, 9, 12] and day_of_month >= 25:
                features['quarter_end_effect'] = 1.0
            else:
                features['quarter_end_effect'] = 0.0

            # 补充：季度初效应（季度第一个月的前5天）
            if month in [1, 4, 7, 10] and day_of_month <= 5:
                features['quarter_begin_effect'] = 1.0
            else:
                features['quarter_begin_effect'] = 0.0

            # 5. 节前效应（简化版，假设节前5个交易日）
            # 这里需要实际的节假日数据，暂时简化
            features['pre_holiday_effect'] = 0.0  # 默认值

            # 6. 年末/年初效应
            if month == 12 and day_of_month >= 25:
                features['year_end_effect'] = 1.0
                features['year_begin_effect'] = 0.0
            elif month == 1 and day_of_month <= 10:
                features['year_end_effect'] = 0.0
                features['year_begin_effect'] = 1.0
            else:
                features['year_end_effect'] = 0.0
                features['year_begin_effect'] = 0.0

            # 7. 时间周期特征（正弦/余弦编码）
            # 一年中的第几天
            day_of_year = dt.timetuple().tm_yday
            features['day_of_year_sin'] = float(np.sin(2 * np.pi * day_of_year / 365))
            features['day_of_year_cos'] = float(np.cos(2 * np.pi * day_of_year / 365))

            # 一周中的第几天（更精细的编码）
            features['weekday_sin'] = float(np.sin(2 * np.pi * weekday / 7))
            features['weekday_cos'] = float(np.cos(2 * np.pi * weekday / 7))

            # 月份编码（更精细）
            features['month_sin_detailed'] = float(np.sin(2 * np.pi * month / 12))
            features['month_cos_detailed'] = float(np.cos(2 * np.pi * month / 12))

            # 8. 交易日特征（月中第几个交易日）
            # 这里简化处理，使用日期作为代理
            features['trading_day_of_month'] = float(day_of_month / 31)

            # 9. 是否为长假前后（春节、国庆等主要节日前后）
            # 简化处理：判断是否为1月、2月（春节）、10月（国庆）
            if month in [1, 2, 10]:
                features['major_holiday_effect'] = 1.0
            else:
                features['major_holiday_effect'] = 0.0

            # 10. 是否为财报季（季度结束后一个月）
            if month in [4, 5, 8, 9, 10, 11]:  # 季度结束后的一个月
                features['earnings_season'] = 1.0
            else:
                features['earnings_season'] = 0.0

        except Exception as e:
            logger.debug(f"计算市场择时特征时出错: {e}")

        return features

    def calculate_liquidity_features(self, stock_code, current_volume, current_amount, minute_records):
        """计算流动性特征"""
        features = {}

        if not minute_records or len(minute_records) < 10:
            return features

        volumes = [record['volume'] for record in minute_records]
        amounts = [record['amount'] for record in minute_records]
        closes = [record['close'] for record in minute_records]

        # 1. 流动性比率（成交额/价格波动）
        if len(closes) >= 2:
            price_range = max(closes) - min(closes)
            if price_range > 0:
                liquidity_ratio = current_amount / price_range
                features['liquidity_ratio'] = float(liquidity_ratio)

        # 2. 换手率特征（需要流通股本数据，这里用成交量近似）
        if volumes:
            avg_volume = np.mean(volumes)
            if avg_volume > 0:
                # 相对换手率（当前成交量/平均成交量）
                features['turnover_ratio'] = float(current_volume / avg_volume)

                # 换手率稳定性
                turnover_std = np.std(volumes) / avg_volume if avg_volume > 0 else 0
                features['turnover_stability'] = float(1.0 / (1.0 + turnover_std))

        # 3. 买卖盘深度（基于成交额和成交量的关系）
        if amounts and volumes:
            avg_trade_size = np.mean([a / v for a, v in zip(amounts, volumes) if v > 0]) if any(
                v > 0 for v in volumes) else 0
            features['avg_trade_size'] = float(avg_trade_size)

            # 大单深度（成交额大的分钟数比例）
            avg_amount = np.mean(amounts)
            std_amount = np.std(amounts)
            if std_amount > 0:
                large_trade_minutes = sum(1 for a in amounts if a > avg_amount + std_amount)
                features['large_trade_depth'] = float(large_trade_minutes / len(amounts))

        # 4. 流动性冲击成本（基于价格变化和成交量的关系）
        if len(closes) >= 5 and len(volumes) >= 5:
            impact_costs = []
            for i in range(1, min(5, len(closes))):
                if closes[-i - 1] > 0 and volumes[-i - 1] > 0:
                    price_change = abs(closes[-i] - closes[-i - 1]) / closes[-i - 1]
                    volume_ratio = volumes[-i] / volumes[-i - 1] if volumes[-i - 1] > 0 else 1
                    impact_cost = price_change / volume_ratio if volume_ratio > 0 else 0
                    impact_costs.append(impact_cost)

            if impact_costs:
                features['avg_impact_cost'] = float(np.mean(impact_costs))

        # 5. 流动性集中度
        if volumes:
            # 成交量最大的10%分钟占比
            sorted_volumes = sorted(volumes)
            top_10_percent = int(len(volumes) * 0.1)
            if top_10_percent > 0:
                top_10_volume = sum(sorted_volumes[-top_10_percent:])
                total_volume = sum(volumes)
                features['volume_concentration'] = float(top_10_volume / total_volume if total_volume > 0 else 0)

        return features

    def calculate_risk_adjusted_features(self, stock_code, current_price, price_history_cache):
        """计算风险调整后特征（修复解包）"""
        features = {}
        if stock_code not in price_history_cache or len(price_history_cache[stock_code]) < 20:
            return features

        history = price_history_cache[stock_code]
        sorted_history = sorted(history, key=lambda x: x[0])
        closes = []
        for item in sorted_history:
            _, close, _, _, _ = item
            closes.append(close)

        if len(closes) < 10:
            return features

        # 1. 风险调整后收益率（夏普比率、索提诺比率等）
        returns = []
        for i in range(1, min(20, len(closes))):
            if closes[-i - 1] > 0:
                ret = (closes[-i] - closes[-i - 1]) / closes[-i - 1]
                returns.append(ret)

        if returns:
            avg_return = np.mean(returns)
            std_return = np.std(returns)

            # 夏普比率（简化版）
            if std_return > 0:
                sharpe_ratio = avg_return / std_return * np.sqrt(252)
                features['sharpe_ratio'] = float(sharpe_ratio)

            # 索提诺比率（只考虑下行风险）
            downside_returns = [r for r in returns if r < 0]
            if downside_returns:
                downside_std = np.std(downside_returns)
                if downside_std > 0:
                    sortino_ratio = avg_return / downside_std * np.sqrt(252)
                    features['sortino_ratio'] = float(sortino_ratio)

        # 2. 最大回撤特征
        if len(closes) >= 20:
            max_drawdown = 0
            peak = closes[0]

            for price in closes:
                if price > peak:
                    peak = price
                drawdown = (peak - price) / peak if peak > 0 else 0
                if drawdown > max_drawdown:
                    max_drawdown = drawdown

            features['historical_max_drawdown'] = float(max_drawdown)

            # 回撤恢复能力
            recovery_score = 1.0 / (1.0 + max_drawdown * 10)
            features['recovery_capacity'] = float(recovery_score)

        # 3. 风险价值（VaR，简化版）
        if returns:
            var_95 = np.percentile(returns, 5)  # 95%置信度的VaR
            features['var_95'] = float(abs(var_95))

            # 条件风险价值（CVaR）
            cvar_returns = [r for r in returns if r <= var_95]
            if cvar_returns:
                cvar = np.mean(cvar_returns)
                features['cvar_95'] = float(abs(cvar))

        # 4. 风险收益比
        if 'historical_max_drawdown' in features and features['historical_max_drawdown'] > 0:
            if len(closes) >= 5 and closes[-5] > 0:
                recent_return = (closes[-1] - closes[-5]) / closes[-5]
                risk_reward_ratio = abs(recent_return) / features['historical_max_drawdown']
                features['risk_reward_ratio'] = float(risk_reward_ratio)

        # 5. 波动率调整后价格
        if len(closes) >= 20:
            recent_volatility = np.std(
                [(closes[i] - closes[i - 1]) / closes[i - 1] for i in range(1, len(closes)) if closes[i - 1] > 0])
            if recent_volatility > 0:
                volatility_adjusted_price = current_price / (1 + recent_volatility)
                features['volatility_adjusted_price'] = float(volatility_adjusted_price)

        return features

    def extract_features_with_limit_info(self, stock_code, stock_data, price_history_cache, minute_records=None):
        """完整版特征提取，包括涨跌停相关信息和分钟数据特征（使用正确的 prev_close）"""
        features = {}

        # 记录各个模块提取的特征数量
        feature_counts = {}

        # 1. 基本信息
        try:
            if stock_code in self.stock_info:
                info = self.stock_info[stock_code]
                features['total_mv'] = float(info.get('total_mv', 0))
                features['circ_mv'] = float(info.get('circ_mv', 0))

            # 从股票数据中提取更多信息
            if 'i' in stock_data and stock_data['i']:
                info = stock_data['i']
                features['stock_name'] = stock_data.get("name", "")
                features['adj_factor'] = float(info.get('adj_factor', 0))
                features['latest_adj_factor'] = float(info.get('latest_adj_factor', 0))

                # 提取板块信息作为特征
                if 'xt_bk' in info and info['xt_bk']:
                    features['sector_count'] = len(info['xt_bk'])
        except Exception as e:
            logger.debug(f"提取基本信息时出错 {stock_code}: {e}")

        feature_counts['basic'] = len(features)

        # 2. 价格特征（基于分钟数据）
        try:
            if 'd' in stock_data and stock_data['d'] and minute_records:
                price_data = stock_data['d']

                if minute_records:
                    # 从分钟数据中提取日级别特征
                    closes = [record['close'] for record in minute_records]
                    opens = [record['open'] for record in minute_records]
                    highs = [record['high'] for record in minute_records]
                    lows = [record['low'] for record in minute_records]
                    volumes = [record['volume'] for record in minute_records]
                    amounts = [record['amount'] for record in minute_records]

                    if closes and len(closes) > 1:
                        current_price = closes[-1]
                        current_open = opens[0] if opens else current_price  # 修正为第一个开盘价
                        current_high = max(highs) if highs else current_price
                        current_low = min(lows) if lows else current_price
                        current_volume = sum(volumes)
                        current_amount = sum(amounts)

                        features['last_price'] = current_price
                        features['price_mean'] = float(np.mean(closes))
                        features['volume_total'] = float(current_volume)
                        features['amount_total'] = float(current_amount)
                        features['current_high'] = current_high
                        features['current_low'] = current_low
                        features['open_price'] = current_open

                        # 当日涨跌幅
                        if current_open > 0:
                            daily_return = (current_price - current_open) / current_open
                            features['daily_return'] = float(daily_return)

                        # 日内振幅
                        if current_price > 0:
                            features['intraday_range'] = (current_high - current_low) / current_price

                        # ========== 修正后的涨跌停相关特征 ==========
                        # 获取前一交易日收盘价
                        prev_close = None
                        if stock_code in price_history_cache:
                            history = sorted(price_history_cache[stock_code], key=lambda x: x[0])
                            if len(history) >= 2:
                                # 倒数第二个是前一交易日
                                prev_close = history[-2][1]  # 索引1是close
                        if prev_close is not None and prev_close > 0:
                            limit_status = self.check_limit_up_status(
                                stock_code, current_price, current_high, current_low, prev_close
                            )

                            # 当天是否涨停
                            features['is_limit_up'] = 1.0 if limit_status['is_limit_up'] else 0.0
                            # 当天是否跌停
                            features['is_limit_down'] = 1.0 if limit_status['is_limit_down'] else 0.0

                            features['near_limit_up'] = 1.0 if limit_status['near_limit_up'] else 0.0
                            features['amplitude'] = float(limit_status['amplitude'])
                            features['distance_to_limit_up'] = (limit_status[
                                                                    'limit_up_price'] - current_high) / current_price if current_price > 0 else 0
                            features['distance_to_limit_down'] = (current_low - limit_status[
                                'limit_down_price']) / current_price if current_price > 0 else 0
                        else:
                            # 无法获取前一收盘价，使用默认值并记录警告
                            logger.debug(f"股票 {stock_code} 无法获取前一交易日收盘价，涨跌停特征使用默认值")
                            features['near_limit_up'] = 0.0
                            features['amplitude'] = 0.0
                            features['distance_to_limit_up'] = 0.0
                            features['distance_to_limit_down'] = 0.0
                        # ============================================

                        # 计算日内对数收益率特征（基于分钟数据）
                        minute_log_returns = []
                        for i in range(1, len(closes)):
                            if closes[i - 1] > 0 and closes[i] > 0:
                                log_ret = math.log(closes[i] / closes[i - 1])
                                minute_log_returns.append(log_ret)

                        if minute_log_returns:
                            features['log_return_mean'] = float(np.mean(minute_log_returns))
                            features['log_return_std'] = float(np.std(minute_log_returns))
                            features['log_return_skew'] = float(self.safe_skewness(minute_log_returns))
                            features['log_return_kurtosis'] = float(self.safe_kurtosis(minute_log_returns))

                            # 添加日内对数收益率范围
                            features['log_return_range'] = max(minute_log_returns) - min(
                                minute_log_returns) if minute_log_returns else 0

                            # 日内收益的正负比例
                            positive_ratio = sum(1 for r in minute_log_returns if r > 0) / len(minute_log_returns)
                            features['log_return_positive_ratio'] = float(positive_ratio)

                        # 传统波动率特征（基于简单收益率）
                        minute_returns = [(closes[i] - closes[i - 1]) / (closes[i - 1] + 1e-8) for i in
                                          range(1, len(closes))]
                        features['volatility'] = float(np.std(minute_returns)) if minute_returns else 0.0

                        # 添加更多价格特征
                        features['price_range'] = max(closes) - min(closes)
                        features['price_range_ratio'] = features['price_range'] / features['price_mean'] if features[
                                                                                                                'price_mean'] > 0 else 0

                        # 平均每分钟成交额
                        if len(minute_records) > 0:
                            avg_minute_amount = current_amount / len(minute_records)
                            features['avg_minute_amount'] = float(avg_minute_amount)

                        # 平均每分钟成交量
                        if len(minute_records) > 0:
                            avg_minute_volume = current_volume / len(minute_records)
                            features['avg_minute_volume'] = float(avg_minute_volume)

                        # 量价比（成交额/成交量）
                        if current_volume > 0:
                            avg_trade_price = current_amount / current_volume
                            features['avg_trade_price'] = float(avg_trade_price)
        except Exception as e:
            logger.debug(f"提取价格特征时出错 {stock_code}: {e}")

        feature_counts['price'] = len(features) - feature_counts.get('basic', 0)

        # 3. 添加历史涨停特征（需要前一收盘价，但此处计算的是振幅，不需要prev_close，可保留原逻辑）
        try:
            if stock_code in price_history_cache:
                history = price_history_cache[stock_code]

                # 计算最近5日的平均振幅
                recent_amplitudes = []
                for i in range(min(5, len(history))):
                    item = history[i]
                    if len(item) >= 5:
                        hist_date, hist_close, hist_high, hist_low, _ = item
                        if hist_close > 0:
                            amplitude = (hist_high - hist_low) / hist_close
                            recent_amplitudes.append(amplitude)

                if recent_amplitudes:
                    features['recent_avg_amplitude'] = float(np.mean(recent_amplitudes))
                    features['recent_max_amplitude'] = float(max(recent_amplitudes))
        except Exception as e:
            logger.debug(f"提取历史涨停特征时出错 {stock_code}: {e}")

        feature_counts['history_limit'] = len(features) - sum(feature_counts.values())

        # 4. 基于分钟数据的日内特征
        try:
            if minute_records:
                intraday_features = self.calculate_intraday_minute_features(minute_records)
                feature_counts['intraday'] = len(intraday_features)
                features.update(intraday_features)
            else:
                feature_counts['intraday'] = 0
        except Exception as e:
            logger.debug(f"计算日内特征时出错 {stock_code}: {e}")
            feature_counts['intraday'] = 0

        # 5. 技术指标特征
        try:
            if 'last_price' in features:
                tech_features = self.calculate_technical_indicators(
                    stock_code, features['last_price'], price_history_cache
                )
                feature_counts['technical'] = len(tech_features)
                features.update(tech_features)

                # 记录技术指标是否使用默认值
                if feature_counts['technical'] == 74:  # 默认值字典的大小
                    features['technical_default_used'] = 1.0
                else:
                    features['technical_default_used'] = 0.0
            else:
                feature_counts['technical'] = 0
                features['technical_default_used'] = 1.0
        except Exception as e:
            logger.debug(f"计算技术指标特征时出错 {stock_code}: {e}")
            feature_counts['technical'] = 0
            features['technical_default_used'] = 1.0

        # 6. 成交量特征
        try:
            if 'volume_total' in features:
                volume_features = self.calculate_volume_features(
                    stock_code, features['volume_total'], price_history_cache
                )
                feature_counts['volume'] = len(volume_features)
                features.update(volume_features)
            else:
                feature_counts['volume'] = 0
        except Exception as e:
            logger.debug(f"计算成交量特征时出错 {stock_code}: {e}")
            feature_counts['volume'] = 0

        # 7. 价格形态特征
        try:
            if 'last_price' in features:
                pattern_features = self.calculate_price_pattern_features(
                    stock_code, features['last_price'], price_history_cache
                )
                feature_counts['pattern'] = len(pattern_features)
                features.update(pattern_features)
            else:
                feature_counts['pattern'] = 0
        except Exception as e:
            logger.debug(f"计算价格形态特征时出错 {stock_code}: {e}")
            feature_counts['pattern'] = 0

        # 8. 统计特征
        try:
            if 'last_price' in features:
                stat_features = self.calculate_statistical_features(
                    stock_code, features['last_price'], price_history_cache
                )
                feature_counts['statistical'] = len(stat_features)
                features.update(stat_features)
            else:
                feature_counts['statistical'] = 0
        except Exception as e:
            logger.debug(f"计算统计特征时出错 {stock_code}: {e}")
            feature_counts['statistical'] = 0

        # 9. 价格统计特征（基于分钟数据）
        try:
            if minute_records:
                price_stat_features = self.calculate_price_statistical_features(minute_records)
                feature_counts['price_stat'] = len(price_stat_features)
                features.update(price_stat_features)
            else:
                feature_counts['price_stat'] = 0
        except Exception as e:
            logger.debug(f"计算价格统计特征时出错 {stock_code}: {e}")
            feature_counts['price_stat'] = 0

        # 10. 市场微观结构特征
        try:
            if minute_records:
                microstructure_features = self.calculate_market_microstructure_features(minute_records)
                feature_counts['microstructure'] = len(microstructure_features)
                features.update(microstructure_features)
            else:
                feature_counts['microstructure'] = 0
        except Exception as e:
            logger.debug(f"计算市场微观结构特征时出错 {stock_code}: {e}")
            feature_counts['microstructure'] = 0

        # 11. 订单流特征
        try:
            if minute_records:
                order_flow_features = self.calculate_order_flow_features(minute_records)
                feature_counts['order_flow'] = len(order_flow_features)
                features.update(order_flow_features)
            else:
                feature_counts['order_flow'] = 0
        except Exception as e:
            logger.debug(f"计算订单流特征时出错 {stock_code}: {e}")
            feature_counts['order_flow'] = 0

        # 12. 模式识别特征
        try:
            if 'last_price' in features:
                pattern_recognition_features = self.calculate_pattern_recognition_features(
                    stock_code, features['last_price'], price_history_cache
                )
                feature_counts['pattern_recognition'] = len(pattern_recognition_features)
                features.update(pattern_recognition_features)
            else:
                feature_counts['pattern_recognition'] = 0
        except Exception as e:
            logger.debug(f"计算模式识别特征时出错 {stock_code}: {e}")
            feature_counts['pattern_recognition'] = 0

        # 13. 流动性特征
        try:
            if 'volume_total' in features and 'amount_total' in features and minute_records:
                liquidity_features = self.calculate_liquidity_features(
                    stock_code, features['volume_total'], features['amount_total'], minute_records
                )
                feature_counts['liquidity'] = len(liquidity_features)
                features.update(liquidity_features)
            else:
                feature_counts['liquidity'] = 0
        except Exception as e:
            logger.debug(f"计算流动性特征时出错 {stock_code}: {e}")
            feature_counts['liquidity'] = 0

        # 14. 风险调整后特征
        try:
            if 'last_price' in features:
                risk_adjusted_features = self.calculate_risk_adjusted_features(
                    stock_code, features['last_price'], price_history_cache
                )
                feature_counts['risk_adjusted'] = len(risk_adjusted_features)
                features.update(risk_adjusted_features)
            else:
                feature_counts['risk_adjusted'] = 0
        except Exception as e:
            logger.debug(f"计算风险调整后特征时出错 {stock_code}: {e}")
            feature_counts['risk_adjusted'] = 0

        # 15. 添加特征工程标志
        features['feature_engineered'] = 1.0
        features['minute_data_available'] = 1.0 if minute_records else 0.0
        features['num_minute_records'] = float(len(minute_records)) if minute_records else 0.0

        # 16. 记录特征提取统计
        total_features = len(features)
        features['feature_extraction_stats'] = {
            'total_features': total_features,
            'feature_counts': feature_counts
        }

        # 17. 移除可能无效的特征值
        features = self._clean_features(features)

        # 18. 记录调试信息
        if total_features < 50:  # 如果特征数量太少，记录警告
            logger.warning(f"股票 {stock_code} 特征数量较少: {total_features}, 特征统计: {feature_counts}")
        else:
            logger.debug(f"股票 {stock_code} 提取特征统计: 总数={total_features}, 特征分布: {feature_counts}")

        return features

    def _clean_features(self, features):
        """清理特征值，处理NaN和无穷大 - 补充对新特征的范围限制"""
        cleaned = {}
        for key, value in features.items():
            if isinstance(value, (int, float)):
                if np.isnan(value) or np.isinf(value):
                    cleaned[key] = 0.0
                else:
                    # 技术指标特征范围限制
                    if key.startswith('ma') and not key.startswith('price_ma'):
                        # 移动平均线值应该为正
                        cleaned[key] = float(max(0.0, value))
                    elif key.startswith('price_ma') and key.endswith('_ratio'):
                        # 价格/均线比值通常为0.8-1.2
                        cleaned[key] = float(max(0.5, min(2.0, value)))
                    elif key == 'ema_diff_ratio':
                        cleaned[key] = float(max(-0.2, min(0.2, value)))
                    elif key == 'bb_bandwidth':
                        cleaned[key] = float(max(0.0, min(0.5, value)))
                    elif key in ['bb_position', 'price_bb_position', 'price_position', 'price_position_60',
                                 'channel_position', 'envelope_position']:
                        cleaned[key] = float(max(0.0, min(1.0, value)))
                    elif key == 'rsi':
                        cleaned[key] = float(max(0.0, min(100.0, value)))
                    elif key in ['rsi_overbought', 'rsi_oversold', 'volume_breakout',
                                 'breakout_high', 'breakout_low', 'ma_bullish_alignment',
                                 'ma_bearish_alignment', 'ma_golden_cross', 'ma_death_cross',
                                 'is_monday', 'is_friday', 'is_quarter_end', 'is_month_begin',
                                 'is_year_end']:
                        cleaned[key] = float(1.0 if value > 0.5 else 0.0)
                    elif key in ['momentum_5', 'momentum_10', 'daily_return', 'intraday_return',
                                 'bias_20', 'bias_60']:
                        cleaned[key] = float(max(-1.0, min(1.0, value)))
                    elif key == 'volatility_annual':
                        cleaned[key] = float(max(0.0, min(2.0, value)))
                    elif key == 'atr_ratio':
                        cleaned[key] = float(max(0.0, min(0.2, value)))
                    elif key in ['volume_ratio_ma5', 'volume_ratio_ma10', 'volume_ratio_ma20']:
                        cleaned[key] = float(max(0.0, min(5.0, value)))
                    elif key == 'volume_zscore':
                        cleaned[key] = float(max(-5.0, min(5.0, value)))
                    elif key in ['price_volume_correlation', 'price_volume_correlation_20']:
                        cleaned[key] = float(max(-1.0, min(1.0, value)))
                    elif key in ['market_up_ratio', 'market_down_ratio', 'market_limit_up_ratio',
                                 'market_limit_down_ratio', 'market_strength_ratio', 'market_weakness_ratio',
                                 'market_up_amount_ratio', 'market_down_amount_ratio', 'market_amount_concentration',
                                 'month_position', 'month_phase', 'day_of_year_norm', 'trading_day_of_month']:
                        cleaned[key] = float(max(0.0, min(1.0, value)))
                    elif key in ['month', 'quarter', 'season']:
                        # 分类特征，保留整数
                        cleaned[key] = float(int(value))
                    elif key in ['month_sin', 'month_cos', 'season_sin', 'season_cos',
                                 'day_of_year_sin', 'day_of_year_cos', 'weekday_sin', 'weekday_cos',
                                 'month_sin_detailed', 'month_cos_detailed']:
                        cleaned[key] = float(max(-1.0, min(1.0, value)))
                    elif key == 'log_return_mean':
                        cleaned[key] = float(max(-0.2, min(0.2, value)))
                    elif key == 'log_return_std':
                        cleaned[key] = float(max(0.0, min(0.1, value)))
                    else:
                        cleaned[key] = float(value)
            else:
                cleaned[key] = value
        return cleaned

    def safe_skewness(self, data):
        """安全计算偏度"""
        if len(data) < 3 or np.std(data) == 0:
            return 0.0
        return float(self.sigmoid(np.mean((data - np.mean(data)) ** 3) / (np.std(data) ** 3 + 1e-8)))

    def safe_kurtosis(self, data):
        """安全计算峰度"""
        if len(data) < 4 or np.std(data) == 0:
            return 0.0
        return float(self.sigmoid(np.mean((data - np.mean(data)) ** 4) / (np.std(data) ** 4 + 1e-8) - 3))

    def parse_stock_data(self, line):
        """解析单行股票数据"""
        if not line:
            return None, None

        try:
            data = json.loads(line)
            for stock_code, stock_data in data.items():
                return stock_code, stock_data
        except:
            return None, None

        return None, None

    def update_price_history_cache(self, stock_code, date_str, current_price, current_high, current_low, current_volume):
        """更新价格历史缓存"""
        if stock_code not in self.price_history_cache:
            self.price_history_cache[stock_code] = []

        # 添加当前价格信息
        self.price_history_cache[stock_code].append((date_str, current_price, current_high, current_low, current_volume))

        # 保持最近60个交易日的记录
        if len(self.price_history_cache[stock_code]) > 60:
            self.price_history_cache[stock_code] = self.price_history_cache[stock_code][-60:]

    def process_single_date_collect_stats(self, date_str, input_file):
        """第一阶段：仅收集特征统计信息（轻量级处理）"""
        logger.info(f"收集统计信息 - 处理文件: {date_str}")

        # 统计处理的股票数量
        stocks_processed = 0

        # 读取文件，提取特征并收集统计信息
        with open(input_file, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue

                stock_code, stock_data = self.parse_stock_data(line.strip())
                if not stock_code or not stock_data:
                    continue

                if 'd' not in stock_data or not stock_data['d']:
                    continue

                # 解析分钟数据
                price_data = stock_data['d']
                minute_records = []
                for record in price_data:
                    minute_data = self.parse_minute_data(record)
                    if minute_data:
                        minute_records.append(minute_data)

                if not minute_records:
                    continue

                # 提取简化版特征（仅用于统计信息收集）
                features = self.extract_features_simple(stock_code, stock_data, minute_records)

                # 更新特征统计信息
                for feature_name, value in features.items():
                    if isinstance(value, (int, float)):
                        self.update_feature_stats(feature_name, value)

                stocks_processed += 1

                # 每处理1000个股票记录一次
                if stocks_processed % 1000 == 0:
                    logger.info(f"  已处理 {stocks_processed} 只股票的特征统计信息")

        logger.info(f"日期 {date_str} 完成特征统计信息收集，共处理 {stocks_processed} 只股票")
        self.stats['dates_processed'] += 1
        self.stats['stocks_processed'] += stocks_processed

        return True

    def process_single_date_full(self, date_str, input_file, apply_normalization):
        """第二阶段：完整处理，包括特征提取、目标计算和文件写入"""
        logger.info(f"开始处理日期: {date_str} (归一化: {apply_normalization})")

        # 第一步：收集当前日期的所有股票代码、价格和原始数据
        stock_codes_current = set()
        current_prices_dict = {}
        current_prices_detail = {}  # 包含高低价
        stock_data_dict = {}  # 存储原始股票数据

        logger.info(f"第一步：收集当前日期股票信息...")
        with open(input_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        data = json.loads(line.strip())
                        for stock_code, stock_data in data.items():
                            stock_codes_current.add(stock_code)
                            stock_data_dict[stock_code] = stock_data

                            # 提取当前价格信息
                            if 'd' in stock_data and stock_data['d']:
                                price_data = stock_data['d']
                                if price_data and len(price_data) > 0:
                                    try:
                                        # 解析分钟数据
                                        minute_records = []
                                        closes = []
                                        opens = []
                                        highs = []
                                        lows = []
                                        volumes = []
                                        amounts = []

                                        for record in price_data:
                                            minute_data = self.parse_minute_data(record)
                                            if minute_data:
                                                minute_records.append(minute_data)
                                                closes.append(minute_data['close'])
                                                opens.append(minute_data['open'])
                                                highs.append(minute_data['high'])
                                                lows.append(minute_data['low'])
                                                volumes.append(minute_data['volume'])
                                                amounts.append(minute_data['amount'])

                                        if closes:
                                            current_price = closes[-1]
                                            current_open = opens[0] if opens else current_price  # 修正为第一个开盘价
                                            current_high = max(highs) if highs else current_price
                                            current_low = min(lows) if lows else current_price
                                            current_volume = sum(volumes)
                                            current_amount = sum(amounts)

                                            current_prices_dict[stock_code] = {
                                                'open': current_open,
                                                'close': current_price,
                                                'high': current_high,
                                                'low': current_low,
                                                'volume': current_volume,
                                                'amount': current_amount,
                                                'minute_records': minute_records  # 保存分钟数据
                                            }

                                            current_prices_detail[stock_code] = {
                                                'price': current_price,
                                                'high': current_high,
                                                'low': current_low,
                                                'open': current_open,
                                                'minute_records': minute_records
                                            }

                                            # 更新价格历史缓存
                                            self.update_price_history_cache(stock_code, date_str,
                                                                            current_price, current_high, current_low, current_volume)
                                    except Exception as e:
                                        logger.debug(f"解析当前价格 {stock_code} 时出错: {e}")
                                        continue
                    except Exception as e:
                        continue

        logger.info(
            f"日期 {date_str} 共有 {len(stock_codes_current)} 只股票，成功获取价格 {len(current_prices_dict)} 只")

        # 第二步：加载未来数据（需要加载到T+9天）
        logger.info(f"第二步：加载未来数据（按交易日）...")
        future_prices = {}
        trading_days_needed = [1, 2, 3, 4, 5, 6, 7, 8, 9]  # 需要加载到T+9天

        for trading_days_offset in trading_days_needed:
            future_file = self.get_future_trading_day_file_path(date_str, trading_days_offset)
            if future_file:
                # 只加载当前日期股票的数据
                future_prices[trading_days_offset] = self.load_single_day_prices(future_file, stock_codes_current)
                if future_prices[trading_days_offset]:
                    logger.info(
                        f"  成功加载未来第{trading_days_offset}个交易日数据: {len(future_prices[trading_days_offset])} 只股票")

                    # 记录实际日期
                    future_date = os.path.basename(future_file).split('_')[-1].split('.')[0]
                    logger.info(f"    实际日期: {future_date} (距离当前日期 {trading_days_offset} 个交易日)")
                else:
                    logger.warning(f"  未来第{trading_days_offset}个交易日数据加载为空")
            else:
                logger.warning(f"  未来第{trading_days_offset}个交易日数据文件不存在")

        # 检查关键日数据
        critical_days = [1, 2, 9]  # T+1, T+2, T+9是关键日
        for day in critical_days:
            if day not in future_prices or not future_prices[day]:
                logger.error(f"关键错误: 日期 {date_str} 缺少未来第{day}个交易日数据，将影响目标计算")
            else:
                logger.info(f"未来第{day}个交易日数据已加载，包含 {len(future_prices[day])} 只股票")

        # --- 构建 T+1 日收盘价字典，作为所有收益率目标的买入基准 ---
        next_1d_close_prices = {}
        if 1 in future_prices:
            for code, info in future_prices[1].items():
                next_1d_close_prices[code] = info['close']
        # -------------------------------------------


        # 第三步：计算T+2天的市场情绪指标
        logger.info(f"第三步：计算T+2天的市场情绪指标...")
        market_positive_ratio_2d = self.calculate_market_positive_log_return_ratio(
            current_prices_dict, future_prices, trading_days_offset=2, current_date=date_str, base_prices=next_1d_close_prices
        )

        # 第四步：计算T+2天的板块强度
        logger.info(f"第四步：计算T+2天的板块强度...")
        stock_sector_strengths_2d, stock_to_sectors, sector_strengths_2d = self.calculate_sector_strengths_single_day(
            date_str, current_prices_dict, future_prices, stock_data_dict, target_day_offset=2, base_prices=next_1d_close_prices
        )

        # 第五步：计算T+2天的板块对数收益率（用于超额收益目标）
        logger.info(f"第五步：计算T+2天的板块对数收益率...")
        # 注意：这里现在返回4个值，包括stock_avg_sector_returns_2d
        stock_best_sector_returns_2d, stock_avg_sector_returns_2d, _, _ = self.calculate_sector_returns_single_day(
            date_str, current_prices_dict, future_prices, stock_data_dict, target_day_offset=2, base_prices=next_1d_close_prices
        )

        # 第六步：计算T+2日的股票排名得分
        logger.info(f"第六步：计算T+2日的股票强度排序得分...")
        next_2d_rank_scores = self.calculate_next_day_rank_score(date_str, current_prices_dict, future_prices,
                                                                 rank_day_offset=2, base_prices=next_1d_close_prices)

        # 第七步：计算市场情绪特征（基于当前日数据）
        logger.info(f"第七步：计算市场情绪特征...")
        market_sentiment_features = self.calculate_market_sentiment_features(
            date_str, current_prices_dict, stock_data_dict
        )

        # 第七步B：计算 KPL 题材级别特征（从K线数据+题材映射计算，无需外部API）
        logger.info(f"第七步B：计算KPL题材特征...")
        kpl_theme_features = self._compute_kpl_theme_features_from_klines(
            date_str, current_prices_dict
        )
        logger.info(f"  题材特征覆盖 {len(kpl_theme_features)} 只股票")

        # 第八步：创建输出文件（JSON Lines格式）
        output_file = os.path.join(self.feature_dir, f"train_targets_{date_str}.jsonl")
        temp_output_file = output_file + '.tmp'

        # 分批处理并写入文件（每行一个JSON对象）
        batch_size = 100
        batch_count = 0
        processed_stocks = 0

        # 存储所有股票的权重用于后续分析
        all_tradable_weights = {}

        logger.info(f"第八步：生成特征和目标（带可交易性权重）...")
        with open(input_file, 'r', encoding='utf-8') as infile, \
                open(temp_output_file, 'w', encoding='utf-8') as outfile:

            # 按批次处理
            while True:
                batch_lines = list(itertools.islice(infile, batch_size))
                if not batch_lines:
                    break

                for line in batch_lines:
                    if not line.strip():
                        continue

                    stock_code, stock_data = self.parse_stock_data(line.strip())
                    if not stock_code or not stock_data:
                        continue

                    if 'd' not in stock_data or not stock_data['d']:
                        continue

                    # 获取当前价格和分钟数据
                    price_data = stock_data['d']
                    minute_records = []
                    for record in price_data:
                        minute_data = self.parse_minute_data(record)
                        if minute_data:
                            minute_records.append(minute_data)

                    if not minute_records:
                        continue

                    current_price = minute_records[-1]['close']
                    if current_price <= 0:
                        continue

                    # 获取当前高低价
                    highs = [record['high'] for record in minute_records]
                    lows = [record['low'] for record in minute_records]
                    current_high = max(highs) if highs else current_price
                    current_low = min(lows) if lows else current_price

                    # 计算可交易性权重
                    tradable_weights = self.calculate_tradable_weights(
                        stock_code, date_str, current_price, current_high, current_low,
                        future_prices, self.price_history_cache
                    )
                    # 验证权重计算
                    if all_tradable_weights and len(all_tradable_weights) % 100 == 0:
                        weight_1d_list = [w.get(1, 0.5) for w in all_tradable_weights.values()]
                        logger.info(f"权重统计 - 均值={np.mean(weight_1d_list):.4f}, "
                                    f"最小值={np.min(weight_1d_list):.4f}, "
                                    f"最大值={np.max(weight_1d_list):.4f}, "
                                    f"小于0.5的比例={sum(1 for w in weight_1d_list if w < 0.5) / len(weight_1d_list):.4f}")

                    all_tradable_weights[stock_code] = tradable_weights

                    # 计算目标 - 使用新的key名称
                    targets = {}

                    # 1. 持有期收益率：T+1最低价买入，持有T+2到T+9天的加权对数收益率
                    holding_return = self.calculate_holding_period_return(
                        stock_code, current_price, future_prices
                    )
                    targets['next_2d_7d_log_return'] = float(holding_return)

                    # 2. T+1日买入时机目标：预测T+1日最低价的对数收益率
                    next_1d_buy_timing = self.calculate_buy_price_forecast(
                        stock_code, date_str, current_price, future_prices
                    )
                    targets['next_1d_buy_timing'] = float(next_1d_buy_timing)

                    # 3. T+2日股票强度排序目标
                    if stock_code in next_2d_rank_scores:
                        targets['next_2d_rank_score'] = float(next_2d_rank_scores[stock_code])
                    else:
                        targets['next_2d_rank_score'] = 0.5  # 默认值

                    # 4. T+2日板块强度目标
                    if stock_code in stock_sector_strengths_2d:
                        sector_strength = stock_sector_strengths_2d[stock_code]
                    else:
                        sector_strength = 0.5  # 默认值
                    targets['next_2d_sector_strength'] = float(sector_strength)

                    # 5. T+2日超额对数收益率目标 - 使用修复后的函数和板块平均收益率
                    base_price_this = next_1d_close_prices.get(stock_code, None)
                    excess_return_target = self.calculate_excess_return_single_day(
                        stock_code, current_price, future_prices, stock_avg_sector_returns_2d, base_price=base_price_this
                    )
                    targets['next_2d_log_return_over_sectors'] = float(excess_return_target)

                    # 6. T+2日市场情绪指标
                    targets['next_2d_market_positive_log_return'] = float(market_positive_ratio_2d)

                    # 7. 持有期最大回撤目标：从T+1最低价开始，计算T+2到T+9天的最大回撤
                    max_drawdown_target = self.calculate_holding_max_drawdown(
                        stock_code, current_price, future_prices
                    )
                    targets['next_2d_7d_max_drawdown'] = float(max_drawdown_target)

                    # 8. T+2日对数收益率
                    next_2d_log_return_norm = 0.5
                    next_2d_log_return = 0.0
                    next_2d_return_over_3pct = 0.0  # T+2相对于T+1是否有3个点收益
                    next_2d_return_over_5pct = 0.0  # T+2相对于T+1是否有5个点收益（大涨信号）
                    next_2d_simple_return = 0.0     # T+2简单收益率（不做sigmoid，保留幅度）

                    if 2 in future_prices and stock_code in future_prices[2] and stock_code in next_1d_close_prices:
                        t1_close = next_1d_close_prices[stock_code]
                        t2_close = future_prices[2][stock_code]['close']
                        if t1_close > 0 and t2_close > 0:
                            log_ret = self.log_return(t2_close, t1_close)
                            next_2d_log_return_norm = float(self.sigmoid(log_ret * 100))
                            next_2d_log_return = log_ret
                            # 计算简单收益率
                            simple_ret = (t2_close - t1_close) / t1_close
                            next_2d_simple_return = simple_ret
                            if simple_ret > 0.03:
                                next_2d_return_over_3pct = 1.0
                            if simple_ret > 0.05:
                                next_2d_return_over_5pct = 1.0

                    targets['next_2d_log_return_norm'] = next_2d_log_return_norm
                    targets['next_2d_log_return'] = next_2d_log_return
                    targets['next_2d_return_over_3pct'] = next_2d_return_over_3pct
                    targets['next_2d_return_over_5pct'] = next_2d_return_over_5pct
                    targets['next_2d_simple_return'] = next_2d_simple_return


                    # ================= 未来 2~4 天是否有涨停（T+1为买入日，不计入）=================
                    has_limit_in_next_2d_4d = 0
                    for offset in [2, 3, 4]:
                        if offset not in future_prices:
                            continue
                        if stock_code not in future_prices[offset]:
                            continue

                        future_data = future_prices[offset][stock_code]
                        future_close = future_data['close']
                        future_high = future_data['high']
                        future_low = future_data['low']

                        # 获取前一交易日收盘价（offset >= 2，所以前一日必定在 future_prices 中）
                        if offset - 1 not in future_prices or stock_code not in future_prices[offset - 1]:
                            continue
                        prev_close = future_prices[offset - 1][stock_code]['close']

                        limit_status = self.check_limit_up_status(
                            stock_code, future_close, future_high, future_low,
                            prev_close=prev_close
                        )
                        if limit_status['is_limit_up']:
                            has_limit_in_next_2d_4d = 1
                            break

                    targets['has_limit_in_next_2d_4d'] = float(has_limit_in_next_2d_4d)

                    # ================================================================

                    # 提取完整特征（包含涨跌停信息和分钟数据特征）
                    features = self.extract_features_with_limit_info(
                        stock_code, stock_data, self.price_history_cache, minute_records
                    )

                    # 添加板块信息作为特征
                    if stock_code in stock_to_sectors:
                        # 合并QMT板块 + KPL题材
                        qmt_sectors = stock_to_sectors[stock_code]
                        code_no_suffix = stock_code.split('.')[0] if '.' in stock_code else stock_code
                        kpl_themes = self.kpl_stock_themes.get(code_no_suffix, [])
                        features['sectors'] = qmt_sectors + kpl_themes
                        features['kpl_theme_count'] = len(kpl_themes)
                        features['sector_count'] = len(qmt_sectors) + len(kpl_themes)
                        # KPL板块级数值特征
                        features.update(self._compute_kpl_sector_features(stock_code, date_str))
                        # KPL题材聚合特征（从K线数据计算，无未来函数）
                        if stock_code in kpl_theme_features:
                            features.update(kpl_theme_features[stock_code])
                        # 文本索引（供模型可训练 Embedding 层使用）
                        text_indices = self._get_text_indices(stock_code, qmt_sectors)
                    else:
                        # 无QMT板块但有KPL题材的股票
                        code_no_suffix = stock_code.split('.')[0] if '.' in stock_code else stock_code
                        kpl_themes = self.kpl_stock_themes.get(code_no_suffix, [])
                        features['sectors'] = kpl_themes
                        features['kpl_theme_count'] = len(kpl_themes)
                        features['sector_count'] = len(kpl_themes)
                        if stock_code in kpl_theme_features:
                            features.update(kpl_theme_features[stock_code])
                        text_indices = self._get_text_indices(stock_code, [])

                    # 添加市场情绪特征
                    features.update(market_sentiment_features)

                    # 添加时间特征
                    time_features = self.calculate_time_features(date_str)
                    market_timing_features = self.calculate_market_timing_features(date_str)
                    time_features.update(market_timing_features)  # 合并时间特征和择时特征
                    features.update(time_features)

                    # 添加特征工程标志
                    features['feature_engineered'] = 1.0
                    features['minute_data_available'] = 1.0 if minute_records else 0.0
                    features['num_minute_records'] = float(len(minute_records))

                    # ================ 特征归一化 ================
                    # 对特征进行归一化（根据参数决定）
                    if apply_normalization and self.apply_normalization:
                        features = self.normalize_features_dict(features)

                    # 创建标签权重字典（label weights）
                    label_weights = {
                        'tradable_weight_1d': float(tradable_weights.get(1, 0.5)),
                        'tradable_weight_2d': float(tradable_weights.get(2, 0.5)),
                        'tradable_weight_3d': float(tradable_weights.get(3, 0.5)),
                        'tradable_weight_avg': float(np.mean(list(tradable_weights.values()))),
                        'weight_source': 'tradability',  # 权重来源标识
                        # 添加其他可能的权重
                        'continuous_limit_up_penalty': 1.0 / (1.0 + self.calculate_continuous_limit_up(
                            stock_code, date_str, current_price, current_high, current_low,
                            self.price_history_cache
                        ))
                    }

                    # 确定归一化方法
                    if apply_normalization and self.apply_normalization:
                        normalization_method_used = self.normalization_method
                    else:
                        normalization_method_used = 'none'

                    # 创建样本对象
                    sample = {
                        'date': date_str,
                        'stock_code': stock_code,
                        'targets': targets,
                        'features': features,
                        'label_weights': label_weights,
                        'text_indices': text_indices,  # 文本索引（供可训练 Embedding 层）
                        'normalization_method': normalization_method_used,
                        'normalization_applied': apply_normalization and self.apply_normalization
                    }

                    # 写入JSON Lines格式（每行一个JSON对象）
                    outfile.write(json.dumps(sample, ensure_ascii=False) + '\n')
                    processed_stocks += 1

                batch_count += 1
                self.stats['stocks_processed'] += len(batch_lines)

                if batch_count % 10 == 0:
                    logger.info(f"  已处理 {batch_count * batch_size} 行，累计 {processed_stocks} 只股票")

        # 输出可交易性权重的统计信息
        if all_tradable_weights:
            weight_values = []
            for weights in all_tradable_weights.values():
                weight_values.extend(list(weights.values()))

            logger.info(f"可交易性权重统计 - 日期: {date_str}")
            logger.info(f"  平均权重: {np.mean(weight_values):.4f}")
            logger.info(f"  最小权重: {np.min(weight_values):.4f}")
            logger.info(f"  最大权重: {np.max(weight_values):.4f}")
            logger.info(f"  权重<0.3的比例: {sum(1 for w in weight_values if w < 0.3) / len(weight_values):.4f}")

        # 重命名临时文件
        if os.path.exists(temp_output_file):
            try:
                os.replace(temp_output_file, output_file)
            except Exception:
                os.remove(output_file)
                os.rename(temp_output_file, output_file)
            logger.info(f"成功创建输出文件: {output_file}")
        else:
            logger.error(f"输出文件创建失败: {temp_output_file} 不存在")

        # 清理缓存
        current_prices_dict.clear()
        future_prices.clear()
        stock_data_dict.clear()

        self.stats['dates_processed'] += 1
        logger.info(f"完成日期 {date_str}，输出文件: {output_file} (JSON Lines格式，{processed_stocks} 个样本)")

        return True

    def calculate_portfolio_metrics(self):
        """计算投资组合级别的指标（后处理阶段）- 适配JSON Lines格式"""
        logger.info("开始计算投资组合指标...")

        # 收集所有日期的输出文件
        output_files = glob.glob(os.path.join(self.feature_dir, "train_targets_*.jsonl"))

        for output_file in sorted(output_files):
            date_str = os.path.basename(output_file).split('_')[-1].split('.')[0]
            temp_output_file = output_file + '.tmp'

            # 第一遍：读取数据并计算胜率
            all_samples = []
            returns = []
            tradable_weights_1d = []  # 收集T+1日可交易性权重

            with open(output_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        try:
                            sample = json.loads(line.strip())
                            all_samples.append(sample)

                            # 收集未来多日对数收益率用于计算胜率 - 使用新的key名称
                            if 'targets' in sample and 'next_2d_7d_log_return' in sample['targets']:
                                # 使用对数收益率的目标值
                                returns.append(1 if sample['targets']['next_2d_7d_log_return'] > 0.5 else 0)

                            # 从label_weights中收集可交易性权重
                            if 'label_weights' in sample and 'tradable_weight_1d' in sample['label_weights']:
                                tradable_weights_1d.append(sample['label_weights']['tradable_weight_1d'])
                        except Exception as e:
                            continue

            # 计算胜率
            win_rate = sum(returns) / len(returns) if returns else 0.5

            # 计算平均可交易性权重
            avg_tradable_weight = np.mean(tradable_weights_1d) if tradable_weights_1d else 0.5

            # 第二遍：更新数据并写入临时文件
            with open(temp_output_file, 'w', encoding='utf-8') as f:
                for sample in all_samples:
                    if 'targets' in sample:
                        sample['targets']['portfolio_win_rate'] = float(win_rate)
                        sample['targets']['avg_tradable_weight'] = float(avg_tradable_weight)

                    # 写入更新后的样本
                    f.write(json.dumps(sample, ensure_ascii=False) + '\n')

            # 替换原文件
            if os.path.exists(temp_output_file):
                os.rename(temp_output_file, output_file)
                logger.info(
                    f"更新日期 {date_str} 的投资组合指标，对数收益率胜率: {win_rate:.4f}, 平均可交易性权重: {avg_tradable_weight:.4f}")
            else:
                logger.error(f"更新投资组合指标失败: {temp_output_file} 不存在")

        logger.info("投资组合指标计算完成")

    def run(self, target_date=None):
        """主运行函数

        Args:
            target_date: 可选, 仅处理指定日期 (格式 YYYYMMDD 如 '20260105')
        """
        logger.info("开始处理数据...")
        logger.info(f"归一化方法: {self.normalization_method}, 应用归一化: {self.apply_normalization}")

        # 收集所有输入文件
        all_files = []
        for year in ['2017', '2018', '2019', '2020', '2021', '2022', '2023', '2024', '2025', '2026']:
            year_dir = os.path.join(self.quant_dir, year)
            if os.path.isdir(year_dir):
                year_files = glob.glob(os.path.join(year_dir, "hs_quant_base_*.json"))
                all_files.extend(sorted(year_files))
            # 也支持扁平目录 (无年份子目录)
            flat_files = glob.glob(os.path.join(self.quant_dir, f"hs_quant_base_{year}*.json"))
            all_files.extend(sorted(flat_files))
        # 去重
        all_files = sorted(set(all_files))

        if target_date:
            # 只处理指定日期
            target_file = os.path.join(self.quant_dir, f"hs_quant_base_{target_date}.json")
            # 也尝试年份子目录
            if not os.path.exists(target_file):
                target_file_year = os.path.join(self.quant_dir, target_date[:4], f"hs_quant_base_{target_date}.json")
                if os.path.exists(target_file_year):
                    target_file = target_file_year
            if not os.path.exists(target_file):
                logger.error(f"指定日期 {target_date} 的文件不存在: {target_file}")
                return

            # 为目标日期构建历史缓存（60天回溯）
            logger.info(f"为目标日期 {target_date} 构建历史缓存...")
            target_stocks = self._get_stocks_from_file(target_file)
            self._build_history_cache_for_target(target_date, target_stocks, lookback_days=60)

            all_files = [target_file]
            logger.info(f"仅处理指定日期: {target_date}")

        logger.info(f"找到 {len(all_files)} 个数据文件")

        # ================ 处理逻辑 ================
        if self.normalization_method == 'none' or not self.apply_normalization:
            # 不应用归一化，直接处理
            logger.info("不进行归一化处理，直接生成特征数据")
            for file_idx, input_file in enumerate(all_files):
                date_str = self.get_file_date(input_file)
                logger.info(f"处理文件 [{file_idx + 1}/{len(all_files)}]: {date_str}")
                self.process_single_date_full(date_str, input_file, apply_normalization=False)

                if file_idx % 5 == 0:
                    import gc
                    gc.collect()
        else:
            # 尝试加载现有的归一化器
            scalers_loaded = self.load_feature_scalers()

            if scalers_loaded:
                # 已经加载了归一化器，直接应用归一化处理
                logger.info("已加载归一化器，直接应用归一化处理")
                self.collecting_stats = False
                self.applying_normalization = True

                for file_idx, input_file in enumerate(all_files):
                    date_str = self.get_file_date(input_file)
                    logger.info(f"应用归一化处理文件 [{file_idx + 1}/{len(all_files)}]: {date_str}")
                    self.process_single_date_full(date_str, input_file, apply_normalization=True)

                    if file_idx % 5 == 0:
                        import gc
                        gc.collect()
            else:
                # 两阶段处理：先收集统计信息，再应用归一化
                logger.info("开始两阶段归一化处理")

                # 第一阶段：收集特征统计信息（轻量级）
                logger.info("第一阶段：收集特征统计信息（轻量级处理）...")
                self.collecting_stats = True
                self.applying_normalization = False

                # 重置统计信息
                self.feature_stats = defaultdict(lambda: {
                    'values': [],
                    'mean': 0,
                    'std': 1,
                    'min': 0,
                    'max': 1,
                    'count': 0
                })

                for file_idx, input_file in enumerate(all_files):
                    date_str = self.get_file_date(input_file)

                    # 第一阶段只收集统计信息，不进行复杂计算
                    self.process_single_date_collect_stats(date_str, input_file)

                    if file_idx % 5 == 0:
                        import gc
                        gc.collect()
                        logger.info(f"已完成 {file_idx + 1}/{len(all_files)} 个文件的特征统计信息收集")

                # 计算归一化参数
                logger.info("计算特征归一化参数...")
                self.calculate_feature_scalers()

                # 第二阶段：应用归一化
                logger.info("第二阶段：应用归一化处理数据...")
                self.collecting_stats = False
                self.applying_normalization = True

                # 重新处理所有文件，这次应用归一化
                for file_idx, input_file in enumerate(all_files):
                    date_str = self.get_file_date(input_file)
                    logger.info(f"应用归一化 - 处理文件 [{file_idx + 1}/{len(all_files)}]: {date_str}")

                    # 第二阶段应用归一化
                    self.process_single_date_full(date_str, input_file, apply_normalization=True)

                    if file_idx % 5 == 0:
                        import gc
                        gc.collect()

        # 计算投资组合指标（仅全量处理时）
        if not target_date:
            self.calculate_portfolio_metrics()

        # 保存文本嵌入元数据（词汇表 + BERT 初始化权重）
        try:
            import json as _json
            text_meta = self.get_text_meta()
            text_meta_path = os.path.join(self.feature_dir, 'text_meta.json')
            text_meta_serializable = {
                'text_vocab_sizes': text_meta['text_vocab_sizes'],
                'text_bert_weights': {k: v.tolist() if hasattr(v, 'tolist') else v
                                      for k, v in text_meta['text_bert_weights'].items()},
            }
            with open(text_meta_path, 'w', encoding='utf-8') as f:
                _json.dump(text_meta_serializable, f, ensure_ascii=False)
            logger.info(f"Text meta saved to {text_meta_path}")
            self.save_text_embedding_cache()
        except Exception as e:
            logger.warning(f"Failed to save text_meta: {e}")

        # 聚合所有 text_indices 存为独立文件（供训练时查表）
        try:
            import pickle as _pickle
            text_indices_all = {}  # {(date_str, stock_code): text_indices_dict}
            all_jsonl = sorted(glob.glob(os.path.join(self.feature_dir, "train_targets_*.jsonl")))
            for fpath in all_jsonl:
                with open(fpath, 'r', encoding='utf-8') as f:
                    for line in f:
                        try:
                            item = json.loads(line.strip())
                            key = (item['date'], item['stock_code'])
                            ti = item.get('text_indices', {})
                            if ti:
                                text_indices_all[key] = ti
                        except:
                            continue
            ti_path = os.path.join(self.feature_dir, 'text_indices_all.pkl')
            with open(ti_path, 'wb') as f:
                _pickle.dump(text_indices_all, f)
            logger.info(f"Text indices saved: {len(text_indices_all)} samples to {ti_path}")
        except Exception as e:
            logger.warning(f"Failed to save text_indices_all: {e}")

        # 输出统计
        logger.info("处理完成!")
        logger.info("=" * 80)
        logger.info(f"统计信息:")
        logger.info(f"  处理日期数: {self.stats['dates_processed']}")
        logger.info(f"  处理股票数: {self.stats['stocks_processed']}")
        logger.info(f"  错误数: {self.stats['errors']}")
        logger.info(f"  归一化方法: {self.normalization_method}")
        logger.info(f"  应用归一化: {self.apply_normalization}")
        if self.apply_normalization and self.normalization_method != 'none':
            logger.info(f"  归一化特征数: {len(self.feature_scalers)}")
            if self.scalers_loaded:
                logger.info(f"  归一化器已加载")
            else:
                logger.info(f"  归一化器已计算并保存")
        logger.info("=" * 80)
        logger.info("特征归一化说明:")
        logger.info("  支持两种归一化方法:")
        logger.info("  1. Z-score标准化: (x - mean) / std")
        logger.info("  2. Min-Max归一化: (x - min) / (max - min)")
        logger.info("  3. 无归一化: 保持原始特征值")
        if self.apply_normalization and self.normalization_method != 'none':
            logger.info("  归一化参数已保存到: %s", self.scaler_save_path)
            logger.info("  在推理阶段，需要加载相同的归一化参数")
        logger.info("=" * 80)
        logger.info("深度学习多目标训练建议:")
        logger.info("  1. 使用归一化后的特征进行训练")
        logger.info("  2. 目标值已归一化到0-1范围，适合使用sigmoid激活函数")
        logger.info("  3. 考虑使用label_weights进行样本加权训练")
        logger.info("  4. 多目标损失函数建议:")
        logger.info("     - 对回归目标使用MSE或MAE损失")
        logger.info("     - 对分类目标使用Binary Cross-Entropy损失")
        logger.info("     - 使用加权和组合多个损失")
        logger.info("=" * 80)

        # 保存统计信息
        stats_file = os.path.join(self.feature_dir, "processing_stats.json")
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(dict(self.stats), f, ensure_ascii=False, indent=2)

        return True


def main():
    """主函数"""
    # 创建配置解析器
    config = configparser.ConfigParser()

    # 读取配置文件
    config_path = '../conf/config.ini'
    if os.path.exists(config_path):
        config.read(config_path, encoding="utf8")
        logger.info(f"读取配置文件: {config_path}")
    else:
        logger.warning(f"配置文件不存在: {config_path}")
        config['get_train_feature_json'] = {}

    # 运行处理器
    processor = LowMemoryFeatureProcessor()
    processor.run()


if __name__ == '__main__':
    main()
