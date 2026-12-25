#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
导出全部题材股票明细到CSV
功能：遍历所有题材，获取每个题材的股票明细，导出到CSV文件
同时生成同名的 .meta 文件，记录本次运行的统计信息
"""
import os
import sys
import json
import re
import time
from typing import List, Dict, Any
from datetime import datetime

import requests
import pandas as pd

root_dir = r"D:\tool\pycharm_workspace\Hephaestus-Forge"
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from data.recall.sources.kpl_sector.get_block_stocks import fetch_theme_list

# API配置
API_BASE = (
    "https://applhb.longhuvip.com/w1/api/index.php?"
    "a=InfoGet&apiv=w43&c=Theme&PhoneOSNew=1&"
    "UserID=397605&DeviceID=548d826f-a2a7-301a-b148-920f31f15331&"
    "VerSion=5.22.0.2&Token=df9cadb87bbba7d04e9fcbaa2aa229b3&ID="
)

# 替代 openpyxl 的 ILLEGAL_CHARACTERS_RE，移除 Excel 不允许的控制字符
_ILLEGAL_CHARACTERS_RE = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f]')


def get_theme_detail(theme_id: str, debug: bool = False) -> Dict[str, Any]:
    """获取单个题材的详细信息"""
    url = API_BASE + theme_id
    try:
        if debug:
            print(f"\n    [DEBUG] 请求URL: {url}")
            print(f"    [DEBUG] 题材ID: {theme_id!r} (长度: {len(theme_id)}, 类型: {type(theme_id)})")
            # 打印ID的十六进制表示（如果是字节）
            if isinstance(theme_id, bytes):
                print(f"    [DEBUG] 题材ID(hex): {theme_id.hex()}")

        response = requests.get(url, timeout=30)

        if debug:
            print(f"    [DEBUG] HTTP状态码: {response.status_code}")
            print(f"    [DEBUG] 响应头: {dict(response.headers)}")

        response.raise_for_status()
        data = response.json()

        if debug:
            print(f"    [DEBUG] API响应: {json.dumps(data, ensure_ascii=False, indent=2)[:500]}...")

        if data.get("errcode") != "0":
            errcode = data.get("errcode")
            errmsg = data.get("errmsg", "")
            raise ValueError(f"API返回错误: {errcode}" + (f" - {errmsg}" if errmsg else ""))

        return data
    except Exception as e:
        if debug:
            print(f"    [DEBUG] 异常类型: {type(e).__name__}")
            print(f"    [DEBUG] 异常详情: {str(e)}")
        raise Exception(f"获取题材 {theme_id} 详情失败: {str(e)}")


def parse_stock_data(data: Dict[str, Any], theme_name: str) -> List[Dict[str, str]]:
    """
    解析股票数据，返回列表
    返回格式: [{theme_name, level1, level2, stock_id, stock_name, reason}, ...]
    """
    stocks_data = []

    # 情况1：Table为空但根级有Stocks
    if (not data.get("Table") or len(data.get("Table", [])) == 0) and data.get("Stocks"):
        for stock in data.get("Stocks", []):
            stocks_data.append({
                "题材名称": theme_name,
                "第一层级": "",
                "第二层级": "",
                "股票代码": stock.get("StockID", ""),
                "股票名称": stock.get("prod_name", ""),
                "关联原因": stock.get("Reason", "")
            })

    # 情况2：有Table层级结构
    elif data.get("Table") and len(data.get("Table", [])) > 0:
        for table_item in data.get("Table", []):
            if table_item.get("Level1"):
                level1 = table_item.get("Level1")
                level1_name = level1.get("Name", "")

                # Level1自身的Stocks
                if level1.get("Stocks"):
                    for stock in level1.get("Stocks", []):
                        stocks_data.append({
                            "题材名称": theme_name,
                            "第一层级": level1_name,
                            "第二层级": "",
                            "股票代码": stock.get("StockID", ""),
                            "股票名称": stock.get("prod_name", ""),
                            "关联原因": stock.get("Reason", "")
                        })

                # Level2子层级
                if table_item.get("Level2"):
                    for level2 in table_item.get("Level2", []):
                        level2_name = level2.get("Name", "")
                        if level2.get("Stocks"):
                            for stock in level2.get("Stocks", []):
                                stocks_data.append({
                                    "题材名称": theme_name,
                                    "第一层级": level1_name,
                                    "第二层级": level2_name,
                                    "股票代码": stock.get("StockID", ""),
                                    "股票名称": stock.get("prod_name", ""),
                                    "关联原因": stock.get("Reason", "")
                                })

    return stocks_data


def sanitize_text(value: Any) -> str:
    """
    清理文本，去除 Excel 不允许的控制字符，并确保返回字符串
    """
    if value is None:
        return ""
    text = str(value)
    return _ILLEGAL_CHARACTERS_RE.sub("", text)


def sanitize_row(row: Dict[str, Any]) -> Dict[str, str]:
    """清理单行数据中的所有字段"""
    return {k: sanitize_text(v) for k, v in row.items()}


def format_progress(current: int, total: int, theme_name: str) -> str:
    """格式化进度信息"""
    percentage = (current / total * 100) if total > 0 else 0
    return f"[{current}/{total}] ({percentage:.1f}%) {theme_name}"


def export_all_themes_to_csv(output_file: str = "kpl_all_sector_stocks_details.csv"):
    """
    导出全部题材股票明细到CSV，并生成同名的 .meta 文件记录统计信息

    Args:
        output_file: 输出CSV文件名，默认为"kpl_all_sector_stocks_details.csv"
    """
    # 记录开始时间
    start_time = datetime.now()
    # 统计信息字典
    stats = {
        "start_time": start_time.isoformat(),
        "status": "running",
        "total_themes": 0,
        "valid_themes": 0,
        "invalid_themes": 0,
        "success_count": 0,
        "fail_count": 0,
        "total_stock_records": 0,
        "output_csv": os.path.abspath(output_file) if not os.path.isabs(output_file) else output_file,
        "error_message": None
    }

    # 构造 .meta 文件路径：同名文件，扩展名改为 .meta
    dir_name = os.path.dirname(stats["output_csv"])
    base_name = os.path.splitext(os.path.basename(stats["output_csv"]))[0]
    meta_file = os.path.join(dir_name, base_name + ".meta")

    print("=" * 80)
    print("开始导出全部题材股票明细")
    print("=" * 80)

    try:
        # 1. 获取题材列表
        print("\n[步骤 1/4] 正在获取题材列表...")
        try:
            themes = fetch_theme_list()
            if not themes:
                print("❌ 获取题材列表失败或列表为空")
                stats["status"] = "failed"
                stats["error_message"] = "获取题材列表失败或列表为空"
                return

            print(f"✅ 成功获取 {len(themes)} 个题材")

            # 检查并过滤异常数据
            valid_themes = []
            invalid_count = 0
            for theme in themes:
                theme_id = theme.get("id", "")
                theme_name = theme.get("name", "")

                # 验证ID是否为纯数字
                if not theme_id or not str(theme_id).strip().isdigit():
                    invalid_count += 1
                    continue

                # 验证名称
                if not theme_name or len(theme_name) == 0 or len(theme_name) > 100:
                    invalid_count += 1
                    continue

                valid_themes.append(theme)

            if invalid_count > 0:
                print(f"⚠️  过滤掉 {invalid_count} 个异常题材")

            themes = valid_themes
            if not themes:
                print("❌ 没有有效的题材数据")
                stats["status"] = "failed"
                stats["error_message"] = "没有有效的题材数据"
                return

            stats["total_themes"] = len(themes) + invalid_count
            stats["valid_themes"] = len(themes)
            stats["invalid_themes"] = invalid_count

        except Exception as e:
            print(f"❌ 获取题材列表失败: {str(e)}")
            stats["status"] = "failed"
            stats["error_message"] = f"获取题材列表失败: {str(e)}"
            return

        # 2. 遍历所有题材，获取详细信息
        print(f"\n[步骤 2/4] 正在获取各题材详细信息...")
        all_rows = []
        success_count = 0
        fail_count = 0

        total = len(themes)
        for i, theme in enumerate(themes, 1):
            theme_id = theme.get("id", "")
            theme_name = theme.get("name", "未知题材")
            theme_code = theme.get("code", "")

            # 打印进度
            progress = format_progress(i, total, theme_name)
            print(f"  {progress}", end="", flush=True)

            try:
                # 获取题材详情
                detail_data = get_theme_detail(theme_id, debug=False)

                # 解析股票数据
                stocks_data = parse_stock_data(detail_data, theme_name)
                # 清理非法字符，避免写入 CSV 时出现问题
                stocks_data = [sanitize_row(row) for row in stocks_data]

                if stocks_data:
                    all_rows.extend(stocks_data)
                    print(f" ✅ ({len(stocks_data)} 只股票)")
                    success_count += 1
                else:
                    # 没有股票数据也记录一行
                    all_rows.append(sanitize_row({
                        "题材名称": theme_name,
                        "第一层级": "",
                        "第二层级": "",
                        "股票代码": "",
                        "股票名称": "",
                        "关联原因": "没有可用的股票数据"
                    }))
                    print(f" ⚠️  (无股票数据)")
                    success_count += 1

                # 避免请求过快，添加短暂延迟
                if i < total:
                    time.sleep(0.2)

            except Exception as e:
                error_msg = str(e)
                # 简化错误信息显示
                if len(error_msg) > 100:
                    error_msg = error_msg[:100] + "..."
                print(f" ❌ 失败: {error_msg}")
                fail_count += 1

                # 记录失败信息
                all_rows.append(sanitize_row({
                    "题材名称": theme_name,
                    "第一层级": "",
                    "第二层级": "",
                    "股票代码": "",
                    "股票名称": "",
                    "关联原因": f"获取详细信息失败: {str(e)}"
                }))

        stats["success_count"] = success_count
        stats["fail_count"] = fail_count
        stats["total_stock_records"] = len(all_rows)

        print(f"\n✅ 数据获取完成: 成功 {success_count} 个，失败 {fail_count} 个，共 {len(all_rows)} 条记录")

        # 3. 创建DataFrame并导出到CSV
        print(f"\n[步骤 3/3] 正在生成CSV文件...")
        try:
            if not all_rows:
                print("❌ 没有数据可导出")
                stats["status"] = "failed"
                stats["error_message"] = "没有数据可导出"
                return

            df = pd.DataFrame(all_rows)

            # 确保列的顺序
            columns = ["题材名称", "第一层级", "第二层级", "股票代码", "股票名称", "关联原因"]
            df = df[columns]

            # 导出到CSV (utf-8-sig 保证 Excel 正确显示中文)
            df.to_csv(output_file, index=False, encoding='utf-8-sig')
            print(f"✅ CSV文件已生成: {output_file}")

        except Exception as e:
            print(f"❌ 生成CSV文件失败: {str(e)}")
            stats["status"] = "failed"
            stats["error_message"] = f"生成CSV文件失败: {str(e)}"
            return

        # 4. 完成
        end_time = datetime.now()
        stats["end_time"] = end_time.isoformat()
        stats["duration_seconds"] = (end_time - start_time).total_seconds()
        stats["status"] = "success"

        print("\n" + "=" * 80)
        print("导出完成！")
        print(f"📊 统计信息:")
        print(f"   - 题材总数: {stats['total_themes']}")
        print(f"   - 有效题材: {stats['valid_themes']}")
        print(f"   - 异常题材: {stats['invalid_themes']}")
        print(f"   - 成功导出: {stats['success_count']}")
        print(f"   - 失败数量: {stats['fail_count']}")
        print(f"   - 股票记录: {stats['total_stock_records']}")
        print(f"   - 输出文件: {output_file}")
        print("=" * 80)

    except KeyboardInterrupt:
        print("\n\n⚠️  用户中断操作")
        stats["status"] = "interrupted"
        stats["error_message"] = "用户手动中断"
        raise  # 重新抛出，以便外层捕获
    except Exception as e:
        print(f"\n❌ 发生未预期的错误: {str(e)}")
        import traceback
        traceback.print_exc()
        stats["status"] = "failed"
        stats["error_message"] = f"未预期错误: {str(e)}"
        raise
    finally:
        # 无论成功或失败，都写入 .meta 文件
        try:
            # 如果没有结束时间，则记录当前时间作为失败结束时间
            if "end_time" not in stats:
                stats["end_time"] = datetime.now().isoformat()
                stats["duration_seconds"] = (datetime.now() - start_time).total_seconds()
            # 确保输出目录存在
            os.makedirs(dir_name, exist_ok=True)
            with open(meta_file, 'w', encoding='utf-8') as f:
                json.dump(stats, f, ensure_ascii=False, indent=2)
            print(f"\n📝 统计信息已写入: {meta_file}")
        except Exception as meta_err:
            print(f"\n⚠️ 无法写入 .meta 文件: {meta_err}")


if __name__ == "__main__":

    # 支持命令行参数指定输出文件名
    # D:/tool/dataset/kpl_all_sector_stocks_details.csv
    output_file = sys.argv[1] if len(sys.argv) > 1 else "kpl_all_sector_stocks_details.csv"

    try:
        export_all_themes_to_csv(output_file)
    except KeyboardInterrupt:
        print("\n\n⚠️  用户中断操作")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ 发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
