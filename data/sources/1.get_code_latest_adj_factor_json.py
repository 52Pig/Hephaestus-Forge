#coding=utf8
## 最新复权因子解析成json格式
import os
import json
import configparser

config = configparser.ConfigParser()
config.read('../conf/config.ini', encoding="utf8")

filename = config.get("get_code_latest_adj_factor_json", "input_file")
out_path = config.get("get_code_latest_adj_factor_json", "out_path")
out_file = config.get("get_code_latest_adj_factor_json", "out_file")
print("input_file:"+filename)
print("out_path:"+out_path)
print("out_file:"+out_file)

cdict = dict()
ds = ""
for i, line in enumerate(open(filename)):
    line = line.rstrip('\r\n')
    lines = line.split(",")
    if len(lines) < 4:
        continue
    code = lines[1].strip()
    if len(code) == 0 or code == "code":
        continue
    if ds == "":
        ds = lines[2].strip()
    adj_factor = float(lines[3].strip())
    cdict[code] = adj_factor


if len(cdict) > 10:
    stc_json = open(os.path.join(out_path, out_file+".json"), 'w')
    stc_str = json.dumps(cdict, ensure_ascii=False, indent=4)
    stc_json.write(stc_str+'\n')

    meta = open(os.path.join(out_path, out_file+'.meta'), 'w')
    row_lines = '\t'.join(('pools_size', str(len(cdict))))
    meta.write(row_lines + '\n')






