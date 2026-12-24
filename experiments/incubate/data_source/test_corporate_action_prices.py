"""Offline integration checks against 10jqka v6/line/hs_{code}/01/{year}.js, 2026-11-30."""

import csv
import json
import tempfile
import unittest
import zipfile
from decimal import Decimal, ROUND_HALF_UP
from datetime import datetime
from pathlib import Path

from corporate_actions import ActionHistory
from parse_source_data import (
    FACTOR_DIR_DEFAULT,
    LATEST_FACTOR_DEFAULT,
    parse_source_data,
    make_minute_data,
    select_source_files,
)


def displayed(value):
    return Decimal(str(value)).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)


class FrontAdjustmentTest(unittest.TestCase):
    def test_repairs_ohlc_envelope_without_changing_trade_fields(self):
        counts = {}
        examples = []
        rows = [
            (datetime(2005, 10, 28, 15, 0), 4.75, 4.75, 4.75, 4.72, 100, 475.0),
            (datetime(2005, 10, 28, 15, 1), 5.0, 4.9, 5.1, 5.05, 200, 1000.0),
        ]

        result = make_minute_data(
            "000019.SZ", "20051028", rows, 1.0, 0.0, counts, examples
        )

        self.assertEqual(result[0][3:5], [4.75, 4.72])
        self.assertEqual(result[1][3:5], [5.05, 5.0])
        self.assertEqual([row[5:7] for row in result], [[100, 475.0], [200, 1000.0]])
        self.assertEqual(counts, {"000019.SZ": 2})
        self.assertEqual(len(examples), 2)

    def test_bond_inputs_are_excluded_from_stock_parse(self):
        with tempfile.TemporaryDirectory() as directory:
            source_dir = Path(directory)
            for code in ("000001.SZ", "000022.SZ", "000043.SZ", "600849.SH"):
                (source_dir / f"{code}.csv").touch()

            included, excluded = select_source_files(source_dir)

        self.assertEqual(
            [path.stem for path in included], ["000001.SZ"]
        )
        self.assertEqual(
            [path.stem for path in excluded], ["000022.SZ", "000043.SZ", "600849.SH"]
        )

    def test_unknown_capital(self):
        self.assertIsNone(ActionHistory([], "20261127").turnover("20191217", 6800800))

    def test_affine_actions_are_applied_only_after_the_ex_date(self):
        history = ActionHistory(
            [
                {
                    "date": "2020-01-02T00:00:00.000",
                    "category": 1,
                    "fenhong": 1.0,
                    "peigujia": 6.0,
                    "songzhuangu": 0.5,
                    "peigu": 0.5,
                },
                {
                    "date": "2021-01-04T00:00:00.000",
                    "category": 1,
                    "fenhong": 2.0,
                    "peigujia": 0.0,
                    "songzhuangu": 0.0,
                    "peigu": 0.0,
                },
            ],
            "20261127",
        )
        # The first event maps P to P/2 + 1; the later dividend subtracts 2.
        self.assertEqual(history.transform("20191231"), (0.5, -1.0))
        # The first event is excluded on its ex-date; only the later action applies.
        self.assertEqual(history.transform("20200102"), (1.0, -2.0))
        self.assertEqual(history.transform("20210104"), (1.0, 0.0))

    def test_published_quotes(self):
        cases = {
            ("000019.SZ", 2019): {
                "20191216": ("4.59 4.64 4.54 4.62", 1.187),
                "20191217": ("4.61 4.72 4.59 4.69", 1.635),
            },
            ("600030.SH", 2022): {
                "20220118": ("21.44 21.79 21.37 21.51", 1.335),
                "20220127": ("22.09 22.18 21.16 21.43", 2.292),
                "20220128": ("21.48 22.64 21.46 21.88", 1.833),
            },
            ("000333.SZ", 2016): {
                "20160505": ("-0.46 -0.35 -0.61 -0.51", 0.872),
                "20160506": ("-0.74 -0.57 -1.36 -1.36", 1.154),
            },
        }
        for (code, year), quotes in cases.items():
            with self.subTest(code=code), tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / "source" / str(year)
                target = Path(tmp) / "result"
                source.mkdir(parents=True)
                with zipfile.ZipFile(Path(r"D:\BaiduNetdiskDownload") / f"{year}.zip") as archive:
                    with archive.open(f"{year}/{code}.csv") as raw, (source / (code + ".csv")).open("wb") as sample:
                        sample.write(raw.readline())
                        for line in raw:
                            if line[:10].decode("ascii").replace("-", "") in quotes:
                                sample.write(line)
                source_totals = {}
                with (source / (code + ".csv")).open(
                    "r", encoding="utf-8-sig", newline=""
                ) as sample:
                    for row in csv.DictReader(sample):
                        day = row["trade_time"][:10].replace("-", "")
                        totals = source_totals.setdefault(day, [0.0, 0.0])
                        totals[0] += float(row["vol"])
                        totals[1] += float(row["amount"])
                stats = parse_source_data(source, target, FACTOR_DIR_DEFAULT, LATEST_FACTOR_DEFAULT)
                self.assertEqual(stats["daily_files"], len(quotes))
                for day, (prices, turnover) in quotes.items():
                    stock = json.loads((target / str(year) / f"hs_quant_base_{day}.json").read_bytes())[code]
                    info = stock["i"]
                    observed = [displayed(info["bar_" + key]) for key in ("open", "high", "low", "close")]
                    self.assertEqual(observed, [Decimal(price) for price in prices.split()])
                    self.assertLessEqual(abs(info["turnover_pct"] - turnover), 0.00051)
                    self.assertTrue(info["ohlc_valid"])
                    self.assertEqual(info["daily_volume"], round(source_totals[day][0]))
                    self.assertEqual(sum(row[5] for row in stock["d"]), round(source_totals[day][0]))
                    self.assertEqual(info["daily_amount"], round(source_totals[day][1], 4))
                    self.assertEqual(
                        round(sum(row[6] for row in stock["d"]), 4),
                        round(source_totals[day][1], 4),
                    )
                    if day == "20191217":
                        self.assertEqual(stock["d"][-1][0:5], ["20191217150000", 4.69, 4.69, 4.69, 4.69])
                        self.assertEqual(displayed(info["daily_pct_chg"]), Decimal("1.52"))
                        self.assertEqual(displayed(info["amplitude_pct"]), Decimal("2.81"))
                        self.assertEqual(displayed(info["daily_amount"] / 10000), Decimal("4106.69"))


if __name__ == "__main__":
    unittest.main()
