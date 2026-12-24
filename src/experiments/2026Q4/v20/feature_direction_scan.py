"""Compare momentum and contrarian directions on future tradable returns."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

def scan(cache: Path, lookbacks=(5, 10, 20), horizon=5, max_dates=None,
         start_date=None, end_date=None):
    dates = sorted(json.loads((cache / "dates.json").read_text(encoding="utf-8")))
    if start_date and end_date and start_date > end_date:
        raise ValueError("start_date must not be after end_date")
    result = {str(lb): [] for lb in lookbacks}; count = 0
    for i in range(max(lookbacks), len(dates) - horizon):
        if start_date and dates[i] < start_date:
            continue
        if end_date and dates[i] > end_date:
            continue
        codes = json.loads((cache / f"{dates[i]}_codes.json").read_text(encoding="utf-8"))
        old_codes = json.loads((cache / f"{dates[i-max(lookbacks)]}_codes.json").read_text(encoding="utf-8"))
        close = np.asarray(np.load(cache / "close" / f"{dates[i]}.npy", mmap_mode="r"), float)
        old = np.asarray(np.load(cache / "close" / f"{dates[i-max(lookbacks)]}.npy", mmap_mode="r"), float)
        old_map = {str(c): float(v) for c, v in zip(old_codes, old)}
        future_codes = json.loads((cache / f"{dates[i+horizon]}_codes.json").read_text(encoding="utf-8"))
        future = np.asarray(np.load(cache / "close" / f"{dates[i+horizon]}.npy", mmap_mode="r"), float)
        fmap = {str(c): float(v) for c, v in zip(future_codes, future)}
        for lb in lookbacks:
            hist_codes = json.loads((cache / f"{dates[i-lb]}_codes.json").read_text(encoding="utf-8"))
            hist = np.asarray(np.load(cache / "close" / f"{dates[i-lb]}.npy", mmap_mode="r"), float)
            hmap = {str(c): float(v) for c, v in zip(hist_codes, hist)}
            pairs = [(float(p)/hmap[str(c)]-1, fmap[str(c)]/float(p)-1)
                     for c,p in zip(codes,close) if str(c) in hmap and str(c) in fmap and hmap[str(c)]>0 and p>0]
            if len(pairs) >= 10:
                x,y=map(np.asarray,zip(*pairs)); k=max(1,len(y)//10); order=np.argsort(x)
                result[str(lb)].append(float(np.mean(y[order[:k]])-np.mean(y[order[-k:]])))
        count += 1
        if max_dates and count >= max_dates: break
    return {lb:{"days":len(v),"contrarian_top_bottom":float(np.mean(v)),"positive_ratio":float(np.mean(np.asarray(v)>0))} for lb,v in result.items()}

if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("cache",type=Path); p.add_argument("--max-dates",type=int)
    p.add_argument("--lookbacks",type=int,nargs="+",default=[5,10,20]); p.add_argument("--horizon",type=int,default=5)
    p.add_argument("--start-date"); p.add_argument("--end-date"); a=p.parse_args()
    print(json.dumps(scan(a.cache,lookbacks=tuple(a.lookbacks),horizon=a.horizon,
                          max_dates=a.max_dates,start_date=a.start_date,end_date=a.end_date),
                     ensure_ascii=False,indent=2))
