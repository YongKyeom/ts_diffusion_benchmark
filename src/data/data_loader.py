# data_loader.py

import os
import sys
import warnings
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

current_path = os.path.dirname(__file__)
sys.path.append(os.path.join(current_path, ".."))


from utils.timefeatures import time_features


class DataReader:
    """
    시계열 데이터셋 클래스를 일반화한 로더
        - CSV 파일을 읽어서 날짜 컬럼을 인덱스로 설정한다.
        - 데이터 길이의 70/10/20% (기본값) 비율로 train/val/test를 순차적으로 분할
        - features='S' (target만), 'M' (모든 변수), 'MS' (target 포함 모든 변수)
    """

    def __init__(
        self,
        root_path: str,
        dataset_name: str,
        date_col: str = "date",
        target_col: str = "OT",
        features: str = "S",
    ):
        self.root_path = root_path
        self.dataset_name = dataset_name
        self.date_col = date_col
        self.target_col = target_col
        self.features = features.upper()
        assert self.features in ["S", "M", "MS"], "features must be 'S', 'M', or 'MS'"

    def load_raw(self) -> pd.DataFrame:
        """
        CSV 파일을 읽어 raw DataFrame을 반환합니다. 날짜 컬럼을 index로 설정합니다.
        """
        csv_path = os.path.abspath(os.path.join(self.root_path, f"{self.dataset_name}.csv"))
        raw_df = pd.read_csv(csv_path)

        # Date column
        if self.date_col in raw_df.columns:
            raw_df[self.date_col] = pd.to_datetime(raw_df[self.date_col])
            # raw_df.set_index(self.date_col, inplace=True)

        return raw_df


class Dataset_ETT_hour(Dataset):

    def __init__(
        self,
        raw_df,
        flag="train",
        size=None,
        features="S",
        target="OT",
        scale=True,
        timeenc=0,
        freq="h",
        train_only=False,
        return_dict: bool = False,
    ):
        # size [seq_len, label_len, pred_len]
        # info
        if size is None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ["train", "test", "val"]
        type_map = {"train": 0, "val": 1, "test": 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.return_dict = return_dict

        self.__read_data__(df_raw=raw_df)

    def __read_data__(self, df_raw):
        self.scaler = StandardScaler()
        border1s = [
            0,
            12 * 30 * 24 - self.seq_len,
            12 * 30 * 24 + 4 * 30 * 24 - self.seq_len,
        ]
        border2s = [
            12 * 30 * 24,
            12 * 30 * 24 + 4 * 30 * 24,
            12 * 30 * 24 + 8 * 30 * 24,
        ]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features == "M" or self.features == "MS":
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == "S":
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0] : border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[["date"]][border1:border2]
        df_stamp["date"] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp["month"] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp["day"] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp["weekday"] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp["hour"] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(["date"], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp["date"].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end
        r_end = r_begin + self.pred_len

        seq_x = self.data_x[s_begin:s_end]  # (T_in, C)
        seq_y = self.data_y[r_begin:r_end]  # (T_out, C)

        if not self.return_dict:
            return seq_x, seq_y

        # 시간 특성(이미 만들어둔 self.data_stamp에서 꺼냄)
        x_mark = self.data_stamp[s_begin:s_end]  # (T_in, time_feat_dim)
        y_mark = self.data_stamp[r_begin:r_end]  # (T_out, time_feat_dim)

        # 관측 마스크(여기선 전부 관측된 것으로 간주)
        observed_mask = np.ones_like(seq_x, dtype=np.float32)  # (T_in, C)

        # Window별 scale(공식 TimeGrad와 비슷하게 평균 절대값 기반의 안정적 스케일)
        # 평균 절대값 + eps
        scale = np.clip(np.mean(np.abs(seq_x), axis=0, keepdims=True), 1e-6, None)  # (1, C)

        sample = {
            "x": torch.as_tensor(seq_x, dtype=torch.float32),  # (T_in, C)
            "y": torch.as_tensor(seq_y, dtype=torch.float32),  # (T_out, C)
            "x_mark": torch.as_tensor(x_mark, dtype=torch.float32),  # (T_in, F_t)
            "y_mark": torch.as_tensor(y_mark, dtype=torch.float32),  # (T_out, F_t)
            "observed_mask": torch.as_tensor(observed_mask, dtype=torch.float32),
            "scale": torch.as_tensor(scale, dtype=torch.float32),  # (1, C)
        }

        return sample

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_Custom(Dataset):

    def __init__(
        self,
        raw_df,
        flag="train",
        size=None,
        features="S",
        target="OT",
        scale=True,
        timeenc=0,
        freq="h",
        train_only=False,
    ):
        # size [seq_len, label_len, pred_len]
        # info
        if size is None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ["train", "test", "val"]
        type_map = {"train": 0, "val": 1, "test": 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.train_only = train_only

        self.__read_data__(df_raw=raw_df)

    def __read_data__(self, df_raw):
        self.scaler = StandardScaler()

        """
        df_raw.columns: ['date', ...(other features), target feature]
        """
        cols = list(df_raw.columns)
        if self.features == "S":
            cols.remove(self.target)
        cols.remove("date")
        # print(cols)
        num_train = int(len(df_raw) * (0.7 if not self.train_only else 1))
        num_test = int(len(df_raw) * 0.2)
        num_vali = len(df_raw) - num_train - num_test
        border1s = [0, num_train - self.seq_len, len(df_raw) - num_test - self.seq_len]
        border2s = [num_train, num_train + num_vali, len(df_raw)]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features == "M" or self.features == "MS":
            df_raw = df_raw[["date"] + cols]
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == "S":
            df_raw = df_raw[["date"] + cols + [self.target]]
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0] : border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[["date"]][border1:border2]
        df_stamp["date"] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp["month"] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp["day"] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp["weekday"] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp["hour"] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(["date"], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp["date"].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end
        r_end = r_begin + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        # seq_x_mark = self.data_stamp[s_begin:s_end]
        # seq_y_mark = self.data_stamp[r_begin:r_end]

        # return seq_x, seq_y, seq_x_mark, seq_y_mark
        return seq_x, seq_y

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_Pred(Dataset):

    def __init__(
        self,
        raw_df,
        flag="pred",
        size=None,
        features="S",
        target="OT",
        scale=True,
        inverse=False,
        timeenc=0,
        freq="15min",
        cols=None,
        train_only=False,
        return_dict: bool = False,
    ):
        # size [seq_len, label_len, pred_len]
        # info
        if size is None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ["pred"]

        self.features = features
        self.target = target
        self.scale = scale
        self.inverse = inverse
        self.timeenc = timeenc
        self.freq = freq
        self.cols = cols
        self.return_dict = return_dict
        self.__read_data__(df_raw=raw_df)

    def __read_data__(self, df_raw):
        self.scaler = StandardScaler()

        """
        df_raw.columns: ['date', ...(other features), target feature]
        """
        if self.cols:
            cols = self.cols.copy()
        else:
            cols = list(df_raw.columns)
            self.cols = cols.copy()
            cols.remove("date")
        if self.features == "S":
            cols.remove(self.target)
        border1 = len(df_raw) - self.seq_len
        border2 = len(df_raw)

        if self.features == "M" or self.features == "MS":
            df_raw = df_raw[["date"] + cols]
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == "S":
            df_raw = df_raw[["date"] + cols + [self.target]]
            df_data = df_raw[[self.target]]

        if self.scale:
            self.scaler.fit(df_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        tmp_stamp = df_raw[["date"]][border1:border2]
        tmp_stamp["date"] = pd.to_datetime(tmp_stamp.date)
        pred_dates = pd.date_range(tmp_stamp.date.values[-1], periods=self.pred_len + 1, freq=self.freq)

        df_stamp = pd.DataFrame(columns=["date"])
        df_stamp.date = list(tmp_stamp.date.values) + list(pred_dates[1:])
        self.future_dates = list(pred_dates[1:])
        if self.timeenc == 0:
            df_stamp["month"] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp["day"] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp["weekday"] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp["hour"] = df_stamp.date.apply(lambda row: row.hour, 1)
            df_stamp["minute"] = df_stamp.date.apply(lambda row: row.minute, 1)
            df_stamp["minute"] = df_stamp.minute.map(lambda x: x // 15)
            data_stamp = df_stamp.drop(["date"], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp["date"].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        if self.inverse:
            self.data_y = df_data.values[border1:border2]
        else:
            self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end
        # r_end = r_begin + self.pred_len  # pred에서는 미래 y가 없으므로 주로 x만 사용

        seq_x = self.data_x[s_begin:s_end]
        if self.inverse:
            seq_y = self.data_x[r_begin : r_begin + self.label_len]
        else:
            seq_y = self.data_y[r_begin : r_begin + self.label_len]

        if not self.return_dict:
            return seq_x, seq_y

        # dict 모드(필요 시)
        x_mark = self.data_stamp[s_begin:s_end]
        observed_mask = np.ones_like(seq_x, dtype=np.float32)
        scale = np.clip(np.mean(np.abs(seq_x), axis=0, keepdims=True), 1e-6, None)

        return {
            "x": torch.as_tensor(seq_x, dtype=torch.float32),
            "y": torch.as_tensor(seq_y, dtype=torch.float32),  # pred에선 보통 안 씀
            "x_mark": torch.as_tensor(x_mark, dtype=torch.float32),
            "y_mark": torch.zeros((self.pred_len, x_mark.shape[-1]), dtype=torch.float32),  # 자리만 맞춤
            "observed_mask": torch.as_tensor(observed_mask, dtype=torch.float32),
            "scale": torch.as_tensor(scale, dtype=torch.float32),
        }

    def __len__(self):
        return len(self.data_x) - self.seq_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


def create_windows_for_inference(
    raw_data: pd.DataFrame, window_size: int = 336, forecast_size: int = 96, value_col_nm: str = "OT", scaler: StandardScaler = None
) -> Tuple[list, list, list]:
    """
    예측모델의 추론을 위한 Window를 생성하는 함수
    Date, Input Window, Forecast Window를 생성하여 반환함
    최소한 Window size + Forecast size 만큼의 데이터가 존재해야함

    Args:
        raw_data (pd.DataFrame): The raw data with a datetime index.
        window_size (int): The size of the input window.
        forecast_size (int): The size of the forecast window.

    Returns:
        Tuple[list, list, list]:: A tuple containing lists of dates, input windows, and forecast windows.
    """
    raw_data_window = raw_data.copy()
    if scaler is not None:
        raw_data_window[value_col_nm] = scaler.transform(raw_data[value_col_nm].values.reshape(-1, 1))

    date_ls, x_ls, y_ls = [], [], []
    for i in range(len(raw_data_window) - window_size - forecast_size + 1):
        # Date List
        date_ls.append(raw_data_window.index[i : i + window_size + forecast_size].values)
        # X List(Window)
        x_ls.append(raw_data_window.iloc[i : i + window_size].values)
        # Y List(Forecast)
        y_ls.append(raw_data_window.iloc[i + window_size : i + window_size + forecast_size].values)

    return date_ls, x_ls, y_ls
