#coding=utf8


import os, sys
import json
file_path = "D:/tool/dataset/source_data/train_data"


stock = "300817.SZ"
fw_file = open("tmp/"+stock, 'w')


a = os.listdir(file_path)
for name in a:
    if not name.startswith("train_targets_"):
        continue
    b = os.path.join(file_path, name)

    for i, line in enumerate(open(b, encoding="utf8")):
        line = line.rstrip("\r\n")
        aa = json.loads(line)
        code = aa.get("stock_code", "")
        if code != stock:
            continue
        fw_file.write(line+"\n")

