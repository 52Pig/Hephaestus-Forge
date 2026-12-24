"""Per-share corporate actions and dated circulating A-share capital from TDX."""

import gzip
import json
import math
from bisect import bisect_right
from pathlib import Path


SNAPSHOT = Path(r"D:\tool\dataset\source_data\tdx\corporate_actions\20261127.jsonl.gz")


class ActionHistory:
    def __init__(self, rows, anchor):
        changes = {}
        capital = {}
        self.unsupported = set()
        for row in rows:
            day = row["date"][:10].replace("-", "")
            if day > anchor:
                continue
            shares = row.get("panhou_liutong")
            if shares and shares > 0:
                capital[day] = shares * 10000
            if row.get("suogu"):
                self.unsupported.add(day)
            if row["category"] != 1:
                continue
            values = [row.get(k) for k in ("fenhong", "peigujia", "songzhuangu", "peigu")]
            if any(value is None or value == "" for value in values):
                self.unsupported.add(day)
                continue
            cash, price, bonus, rights = (float(value) for value in values)
            divisor = 1 + bonus + rights
            if day in changes or divisor <= 0 or not all(map(math.isfinite, (cash, price, bonus, rights))):
                self.unsupported.add(day)
                continue
            changes[day] = (1 / divisor, (price * rights - cash) / divisor)

        self._changes = changes
        self._rebuild_transforms()
        self.capital_days = sorted(capital)
        self.shares = [capital[day] for day in self.capital_days]

    def _rebuild_transforms(self):
        self.days = sorted(self._changes)
        self.transforms = [(1.0, 0.0)] * (len(self.days) + 1)
        for i in reversed(range(len(self.days))):
            a, b = self._changes[self.days[i]]
            later_a, later_b = self.transforms[i + 1]
            self.transforms[i] = (later_a * a, later_a * b + later_b)

    def transform(self, day):
        return self.transforms[bisect_right(self.days, day)]

    def turnover(self, day, volume):
        index = bisect_right(self.capital_days, day) - 1
        return round(100 * volume / self.shares[index], 6) if index >= 0 else None


def load_histories(path, codes):
    histories = {}
    with gzip.open(path, "rt", encoding="utf8") as source:
        for line in source:
            record = json.loads(line)
            data = record["data"]
            suffix = {0: "SZ", 1: "SH", 2: "BJ"}[data["market"]]
            code = data["code"] + "." + suffix
            if code in codes:
                if code in histories or record["partition"] != path.name[:8]:
                    raise ValueError(f"ambiguous corporate action snapshot for {code}")
                histories[code] = ActionHistory(data["rows"], record["partition"])
    return histories
