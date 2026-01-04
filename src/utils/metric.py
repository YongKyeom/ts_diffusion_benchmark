from typing import Dict

import numpy as np
import pandas as pd


def mae(pred, true):
    return np.mean(np.abs(pred - true))


def mse(pred, true):
    return np.mean((pred - true) ** 2)


def rmse(pred, true):
    return np.sqrt(mse(pred, true))


def mape(pred, true):
    # return np.mean(np.abs((pred - true) / true))
    return adj_mape(pred, true, cutoff=0)


# def smape(pred, true):
#     return np.mean((np.abs(true - pred)) / (np.abs(true) + np.abs(pred)))


def mdape(pred, true):
    return np.median(np.abs((pred - true) / true))


def adj_mape(pred, true, cutoff=10):
    true_cut = true[true > cutoff]
    pred_cut = pred[true > cutoff]

    if len(true_cut) > 0:
        return np.mean(np.abs((pred_cut - true_cut) / true_cut))
    else:
        return np.nan


def smape(pred: pd.Series, true: pd.Series, cutoff: int = 10):
    true_cut = true[true > cutoff]
    pred_cut = pred[true > cutoff]

    if len(true_cut) > 0:
        return np.mean(np.abs(pred_cut - true_cut) / (np.abs(pred_cut) + np.abs(true_cut)))
    else:
        return np.nan


def cal_error_metric(
    pred: pd.Series,
    true: pd.Series,
    cutoff: int,
) -> Dict[str, float]:
    """
    ML 모델의 예측오차를 계산하는 함수

    Args:
        pred (pd.Series): 예측치
        true (pd.Series): 실제값
        cutoff (int): MAPE Cutoff

    Returns:
        Dict[str, float]: 지표별 예측오차 Score
    """

    mae_result = mae(pred=pred, true=true)
    mse_result = mse(pred=pred, true=true)
    adj_mape_result = adj_mape(pred=pred, true=true, cutoff=cutoff)
    smape_result = smape(pred=pred, true=true, cutoff=cutoff)

    return {
        "mae": mae_result,
        "mse": mse_result,
        "adj_mape": adj_mape_result,
        "smape": smape_result,
    }


def compute_metrics(y_true: np.typing.NDArray, y_pred: np.typing.NDArray) -> Dict[str, float]:
    """
    예측값과 실제값에 대한 기본 지표(MSE, MAE) 계산

    Args:
        y_true (np.typing.NDArray): 실제값 배열
        y_pred (np.typing.NDArray: 예측값 배열

    Returns:
        dict: {'mse': float, 'mae': float, 'mape': float}
    """
    mse = np.mean((y_pred - y_true) ** 2)
    mae = np.mean(np.abs(y_pred - y_true))
    mape = np.mean(np.abs((y_pred - y_true) / y_true))

    return {
        "mse": mse,
        "mae": mae,
        "mape": mape,
    }
