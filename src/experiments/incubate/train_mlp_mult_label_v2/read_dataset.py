import re
import math
import glob
import torch
import random
import numpy as np
from datetime import datetime
from torch.utils.data import IterableDataset, DataLoader


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

class DatasetGenerator(object):
    def __init__(self, shuffle_buffer_size=20000):
        self.data_path = "D:/tool/dataset/train_data/"
        self.batch_size = 4096
        self.shuffle_buffer_size = shuffle_buffer_size
        self.epoch = 1
        self.with_headers = True
        self.split_delimiter = '\t'
        header = "code,label,weight,open,close,high,low,volume,amount,amplitude,change_pct,change_amount,turnover_rate,time"
        self.select_header, _ = self.header_parse(header)

    @staticmethod
    def extract_date_from_filename(filename):
        match = re.search(r'/(\d{8})_clean\.txt$', filename)
        if match:
            return datetime.strptime(match.group(1), '%Y%m%d')
        return None

    def find_all_files(self):
        ans = []
        file_pattern = f'{self.data_path}/*'
        for cur_file in glob.iglob(file_pattern):
            if "clean" in cur_file:
                ans.append(cur_file.replace('\\', '/'))
        ans = sorted(ans, key=lambda x: self.extract_date_from_filename(x))
        return ans

    def header_parse(self, header):
        true_header, true_header_index = list(), list()
        for index, h in enumerate(header.split(",")):
            cur_feature_name = h.strip()
            true_header.append(cur_feature_name)
            true_header_index.append(index)
        return true_header, true_header_index

    def input_fn(self, is_train_set=True):
        data_files = self.find_all_files()
        dataset = StockIterableDataset(
            file_list=data_files,
            select_header=self.select_header,
            is_train_set=is_train_set,
            epoch=self.epoch if is_train_set else 1,
            split_delimiter=self.split_delimiter,
            with_headers=self.with_headers,
            shuffle=is_train_set,
            shuffle_buffer_size=self.shuffle_buffer_size
        )

        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            num_workers=4,
            worker_init_fn=seed_worker,
            collate_fn=collate_fn,
            pin_memory=True,
            drop_last=True
        )
        return dataloader


class StockIterableDataset(IterableDataset):
    def __init__(self, file_list, select_header, is_train_set=True, epoch=1,
                 split_delimiter='\t', with_headers=False, shuffle=True, shuffle_buffer_size=10000):
        self.file_list = file_list
        self.select_header = select_header
        self.is_train_set = is_train_set
        self.epoch = epoch
        self.split_delimiter = split_delimiter
        self.with_headers = with_headers
        self.shuffle = shuffle
        self.shuffle_buffer_size = shuffle_buffer_size
        self.file_list.sort()

        # 构建类型转换器
        self.column_converters = []
        for h in select_header:
            if h in ['open', 'high', 'low', 'close', 'volume', 'weight', 'label']:
                self.column_converters.append(float)
            elif h == 'code':
                self.column_converters.append(int)
            else:
                self.column_converters.append(str)

    def preprocess_value(self, value, feature_name):
        """预处理单个特征值"""
        if isinstance(value, str):
            # 移除逗号和百分号
            value = value.replace(',', '').replace('%', '').strip()

            # 空值处理
            if not value:
                if feature_name in ['open', 'high', 'low', 'close', 'volume', 'weight']:
                    return 0.0
                elif feature_name == 'code':
                    return 0
                else:
                    return value

            # 尝试类型转换
            try:
                if feature_name in ['open', 'high', 'low', 'close', 'volume', 'weight', 'label']:
                    return float(value)
                elif feature_name == 'code':
                    return int(value)
            except ValueError:
                pass

        return value


    def _parse_time_feature(self, time_str):
        """解析时间字符串为多个时间特征"""
        if not isinstance(time_str, str) or len(time_str) != 14:
            return {}

        try:
            # 提取基本时间组件
            year = int(time_str[:4])
            month = int(time_str[4:6])
            day = int(time_str[6:8])
            hour = int(time_str[8:10])
            minute = int(time_str[10:12])
            second = int(time_str[12:14])

            # 创建datetime对象
            dt = datetime(year, month, day, hour, minute, second)

            # 计算时间特征
            total_minutes = hour * 60 + minute
            day_of_week = dt.weekday()  # 0=Monday, 6=Sunday
            day_of_month = day
            week_of_year = dt.isocalendar()[1]

            # 周期性编码函数
            def cyclic_encode(value, period):
                sin_val = math.sin(2 * math.pi * value / period)
                cos_val = math.cos(2 * math.pi * value / period)
                return sin_val, cos_val

            # 应用周期性编码
            minute_sin, minute_cos = cyclic_encode(minute, 60)
            hour_sin, hour_cos = cyclic_encode(hour, 24)
            day_sin, day_cos = cyclic_encode(day_of_week, 7)
            month_sin, month_cos = cyclic_encode(month, 12)

            return {
                'year': year,
                'month': month,
                'day': day,
                'hour': hour,
                'minute': minute,
                'second': second,
                'total_minutes': total_minutes,
                'day_of_week': day_of_week,
                'day_of_month': day_of_month,
                'week_of_year': week_of_year,
                'minute_sin': minute_sin,
                'minute_cos': minute_cos,
                'hour_sin': hour_sin,
                'hour_cos': hour_cos,
                'day_sin': day_sin,
                'day_cos': day_cos,
                'month_sin': month_sin,
                'month_cos': month_cos,
                'timestamp': int(time_str)  # 保留原始时间戳作为ID
            }
        except Exception as e:
            print(f"Error parsing time: {time_str}, error: {e}")
            return {}

    def _worker_file_list(self, worker_id, num_workers):
        """为每个工作进程分配文件"""
        worker_files = self.file_list[worker_id::num_workers]
        if self.shuffle and self.is_train_set:
            random.shuffle(worker_files)
        return worker_files

    def __iter__(self):
        buffer = []
        # 多次遍历数据集
        for epoch_idx in range(self.epoch):
            if self.shuffle:
                random.shuffle(self.file_list)

            for file_path in self.file_list:
                try:
                    with open(file_path, 'r') as f:
                        if self.with_headers:
                            headers = f.readline().strip().split(self.split_delimiter)
                            header_map = {h.strip(): i for i, h in enumerate(headers)}
                        else:
                            headers = None
                            header_map = None

                        for line in f:
                            line = line.strip()
                            if not line:
                                continue

                            parts = line.split(self.split_delimiter)
                            if len(parts) != len(self.select_header) and not self.with_headers:
                                continue

                            # 解析特征
                            features = {}
                            if self.with_headers and header_map:
                                for header in self.select_header:
                                    if header in header_map:
                                        idx = header_map[header]
                                        if idx < len(parts):
                                            # 预处理每个值
                                            value = self.preprocess_value(parts[idx], header)
                                            features[header] = value
                            else:
                                # 没有表头的处理
                                for i, header in enumerate(self.select_header):
                                    if i < len(parts):
                                        # 预处理每个值
                                        value = self.preprocess_value(parts[i], header)
                                        features[header] = value

                            # 确保必要的特征存在
                            if 'label' not in features or 'weight' not in features:
                                continue

                            # 提取标签和权重
                            label = features.pop("label")
                            weight = features.pop("weight")

                            # 处理时间特征
                            time_str = features.get('time', '')
                            if time_str:
                                time_features = self._parse_time_feature(time_str)
                                features.update(time_features)
                                if 'time' in features:
                                    del features['time']

                            # 添加到缓冲区
                            buffer.append((features, label, weight))

                            # 当缓冲区满时打乱并输出
                            if self.shuffle and len(buffer) >= self.shuffle_buffer_size:
                                random.shuffle(buffer)
                                while buffer:
                                    yield buffer.pop(0)

                except Exception as e:
                    print(f"处理文件 {file_path} 时出错: {e}")
                    continue

        # 处理剩余数据
        if self.shuffle:
            random.shuffle(buffer)
        for item in buffer:
            yield item

def collate_fn(batch):
    features_batch = {}
    labels_batch = []
    weights_batch = []

    # 初始化特征字典结构
    if batch:
        sample_features = batch[0][0]
        for key in sample_features.keys():
            features_batch[key] = []

    # 填充数据
    for features, label, weight in batch:
        for key, value in features.items():
            features_batch[key].append(value)
        labels_batch.append(label)
        weights_batch.append(weight)

    # 预处理和转换特征
    processed_features = {}
    for key, values in features_batch.items():
        try:
            # 数值特征处理
            if key in ['open', 'high', 'low', 'close', 'volume', 'weight', 'label',
                       'minute_sin', 'minute_cos', 'hour_sin', 'hour_cos',
                       'day_sin', 'day_cos', 'month_sin', 'month_cos']:
                # 清理字符串值
                cleaned_values = []
                for v in values:
                    if isinstance(v, str):
                        v = v.replace(',', '').replace('%', '').strip()
                        v = float(v) if v else 0.0
                    cleaned_values.append(v)
                processed_features[key] = torch.tensor(cleaned_values, dtype=torch.float32)

            # 整型特征处理
            elif key in ['code', 'year', 'month', 'day', 'hour', 'minute', 'second',
                         'day_of_week', 'day_of_month', 'week_of_year', 'timestamp']:
                cleaned_values = []
                for v in values:
                    if isinstance(v, str):
                        v = v.replace(',', '').strip()
                        v = int(v) if v else 0
                    cleaned_values.append(v)
                processed_features[key] = torch.tensor(cleaned_values, dtype=torch.int32)

            # 其他特征保持原样
            else:
                processed_features[key] = values

        except Exception as e:
            print(f"转换特征 {key} 时出错: {e}")
            # 创建默认张量
            processed_features[key] = torch.zeros(len(values), dtype=torch.float32)

    return processed_features, torch.tensor(labels_batch, dtype=torch.float32), torch.tensor(weights_batch,
                                                                                             dtype=torch.float32)






