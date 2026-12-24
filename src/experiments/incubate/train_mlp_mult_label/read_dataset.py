import re
import math
import glob
import torch
import random
from datetime import datetime
from torch.utils.data import IterableDataset, DataLoader



class DatasetGenerator(object):
    def __init__(self):
        self.data_path = "D:/tool/dataset/train_data/"
        self.batch_size = 128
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
            shuffle=is_train_set
        )

        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            num_workers=4,
            collate_fn=collate_fn,
            pin_memory=True,
            drop_last=True
        )
        return dataloader


class StockIterableDataset(IterableDataset):
    def __init__(self, file_list, select_header, is_train_set=True, epoch=1,
                 split_delimiter='\t', with_headers=False, shuffle=True):
        self.file_list = file_list
        self.select_header = select_header
        self.is_train_set = is_train_set
        self.epoch = epoch
        self.split_delimiter = split_delimiter
        self.with_headers = with_headers
        self.shuffle = shuffle

        # 构建类型转换器
        self.column_converters = []
        for h in select_header:
            if h in ['open', 'high', 'low', 'close', 'volume', 'weight', 'label']:
                self.column_converters.append(float)
            elif h == 'code':
                self.column_converters.append(int)
            else:
                self.column_converters.append(str)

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

    def _process_file(self, file_path):
        """处理单个文件，生成样本"""
        with open(file_path, 'r') as f:
            if self.with_headers:
                next(f)  # 跳过标题行

            for line in f:
                line = line.strip()
                if not line:
                    continue

                parts = line.split(self.split_delimiter)
                if len(parts) != len(self.select_header):
                    continue

                try:
                    # 类型转换
                    converted = [conv(part) for conv, part in zip(self.column_converters, parts)]
                    features = dict(zip(self.select_header, converted))

                    # 处理时间特征
                    time_features = self._parse_time_feature(features.get('time', ''))
                    features.update(time_features)

                    # 删除原始时间字符串
                    if 'time' in features:
                        del features['time']

                    # 提取标签和权重
                    weight = features.pop("weight")
                    label = features.pop("label")
                    yield features, label, weight

                except Exception as e:
                    print(f"Error processing line: {line}, error: {e}")
                    continue

    def _worker_file_list(self, worker_id, num_workers):
        """为每个工作进程分配文件"""
        worker_files = self.file_list[worker_id::num_workers]
        if self.shuffle and self.is_train_set:
            random.shuffle(worker_files)
        return worker_files

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:  # 单进程加载
            worker_id = 0
            num_workers = 1
        else:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers

        # 获取当前worker处理的文件列表
        worker_files = self._worker_file_list(worker_id, num_workers)
        if not worker_files:
            return

        # 处理epoch逻辑
        epoch_count = 0
        while True:
            for file_path in worker_files:
                yield from self._process_file(file_path)

            epoch_count += 1
            if self.epoch is not None and epoch_count >= self.epoch:
                break

            # 每个epoch后重新洗牌文件
            if self.shuffle and self.is_train_set:
                worker_files = self._worker_file_list(worker_id, num_workers)


# def collate_fn(batch):
#     """自定义批处理函数"""
#     features_batch = {}
#     labels_batch = []
#     weights_batch = []
#
#     # 初始化特征字典结构
#     if batch:
#         sample_features = batch[0][0]
#         for key in sample_features.keys():
#             features_batch[key] = []
#
#     # 填充数据
#     for features, label, weight in batch:
#         for key, value in features.items():
#             features_batch[key].append(value)
#         labels_batch.append(label)
#         weights_batch.append(weight)
#
#     # 转换为张量（数值特征）或保持列表（分类特征）
#     for key in list(features_batch.keys()):
#         if key in ['open', 'high', 'low', 'volume', 'total_minutes',
#                    'minute_sin', 'minute_cos', 'hour_sin', 'hour_cos',
#                    'day_sin', 'day_cos', 'month_sin', 'month_cos']:
#             features_batch[key] = torch.tensor(features_batch[key], dtype=torch.float32)
#         elif key in ['code', 'year', 'month', 'day', 'hour', 'minute', 'second',
#                      'day_of_week', 'day_of_month', 'week_of_year', 'timestamp']:
#             features_batch[key] = torch.tensor(features_batch[key], dtype=torch.int32)
#         # 其他分类特征保持为列表
#
#     return features_batch, torch.tensor(labels_batch, dtype=torch.float32), torch.tensor(weights_batch,
#                                                                                          dtype=torch.float32)


def collate_fn(batch):
    """自定义批处理函数"""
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

    # 转换为张量（数值特征）或保持列表（分类特征）
    for key in list(features_batch.keys()):
        # 数值特征
        if key in ['open', 'high', 'low', 'close', 'volume', 'weight', 'label',
                   'minute_sin', 'minute_cos', 'hour_sin', 'hour_cos',
                   'day_sin', 'day_cos', 'month_sin', 'month_cos']:
            try:
                features_batch[key] = torch.tensor(features_batch[key], dtype=torch.float32)
            except:
                print(f"警告: 无法将特征 {key} 转换为浮点张量，保持为列表")

        # 整型特征
        elif key in ['code', 'year', 'month', 'day', 'hour', 'minute', 'second',
                     'day_of_week', 'day_of_month', 'week_of_year', 'timestamp']:
            try:
                features_batch[key] = torch.tensor(features_batch[key], dtype=torch.int32)
            except:
                print(f"警告: 无法将特征 {key} 转换为整型张量，保持为列表")

        # 其他特征保持为列表
        # 可以添加更多处理逻辑

    return features_batch, torch.tensor(labels_batch, dtype=torch.float32), torch.tensor(weights_batch,
                                                                                         dtype=torch.float32)