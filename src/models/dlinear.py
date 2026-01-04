import logging
from typing import Any, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .base_model import BaseModel


class moving_avg(nn.Module):
    """
    Moving-average block for trend extraction in time series.

    This module applies a 1D average pooling along the **time dimension** with
    replicate-padding to keep the output length equal to the input length.
    """

    def __init__(self, kernel_size: int, stride: int = 1) -> None:
        """
        Initialize the moving average module.

        Args:
            kernel_size: Window size of the moving average.
            stride: Stride for the average pooling. Defaults to 1.
        """
        super().__init__()
        self.kernel_size: int = kernel_size
        self.stride: int = stride
        self.avg: nn.AvgPool1d = nn.AvgPool1d(kernel_size=self.kernel_size, stride=self.stride, padding=0)

    def forward(self, x: Tensor) -> Tensor:
        """
        Apply replicate-padding and average pooling along time axis.

        The input is padded on the time dimension so that `AvgPool1d` does not
        shrink the sequence. Padding is **replicate** to avoid boundary artifacts.

        Args:
            x: (B, C, T) input tensor.

        Returns:
            (B, C, T) moving-average result.
        """
        left = (self.kernel_size - 1) // 2
        right = (self.kernel_size - 1) - left
        x_pad = F.pad(x, (left, right), mode="replicate")
        y: Tensor = self.avg(x_pad)
        return y


class series_decomp(nn.Module):
    """
    Series decomposition into residual (seasonal) and moving mean (trend).

    This block decomposes a signal `x` into:
        residual = x - moving_mean
        trend    = moving_mean
    """

    def __init__(self, kernel_size: int) -> None:
        """
        Initialize the series decomposition module.

        Args:
            kernel_size: Window size for the moving average used to estimate trend.
        """
        super().__init__()
        self.moving_avg: moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """
        Decompose the input into residual and moving mean.

        Args:
            x: (B, C, T) input tensor.

        Returns:
            (residual, moving_mean), both (B, C, T).
        """
        moving_mean: Tensor = self.moving_avg(x)
        res: Tensor = x - moving_mean
        return res, moving_mean


class DLinearModel(BaseModel):
    """
    DLinear forecasting model (Decomposition + Linear projections).

    Pipeline:
        1) Subtract last-step value per channel to mitigate distribution shift.
        2) Decompose input into residual (seasonal) and moving mean (trend).
        3) Project each component from `seq_len` → `pred_len` via Linear layer(s).
        4) Sum seasonal/trend projections and add back the last-step shift.

    Two operation modes:
        - `individual=True`  : Channel-Dependent (CD) – per-channel Linear layers.
        - `individual=False` : Channel-Independent (CI) – shared Linear layers.
    """

    def __init__(
        self,
        date_nm: str,
        target_nm: str,
        feature_nms: List[str],
        freq: Optional[str] = None,
        input_window: int = 336,
        output_window: int = 96,
        kernel_size: int = 25,
        individual: bool = False,
        epochs: int = 100,
        batch_size: int = 32,
        lr: float = 1e-3,
        device: Optional[str] = None,
        seed: int = 2025,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        """
        Initialize DLinearModel with decomposition and linear layers.

        Args:
            date_nm: Name of the date column.
            target_nm: Name of the target column.
            feature_nms: List of feature column names.
            freq: Frequency of time features (unused if None).
            input_window: Length of input sequence.
            output_window: Length of prediction horizon.
            kernel_size: Window size for moving average.
            individual: Use channel-dependent (True) or channel-independent (False) linear layers.
            epochs: Number of training epochs.
            batch_size: Training batch size.
            lr: Learning rate.
            device: Device string (e.g., 'cpu' or 'cuda').
            seed: Random seed.
            logger: Optional logger instance.
        """
        self.logger = logger or logging.getLogger(__name__)

        super().__init__(
            date_nm=date_nm,
            target_nm=target_nm,
            feature_nms=feature_nms,
            freq=freq,
            input_window=input_window,
            output_window=output_window,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            device=device,
            seed=seed,
            logger=logger,
        )
        self.kernel_size: int = kernel_size
        self.individual: bool = individual
        self.channels: int = len(self.feature_nms)
        self.decomp: Optional[series_decomp] = None
        self._build_model()

    def _build_model(
        self,
        input_window: Optional[int] = None,
        output_window: Optional[int] = None,
        kernel_size: Optional[int] = None,
        batch_size: Optional[int] = None,
        epochs: Optional[int] = None,
        lr: Optional[float] = None,
        **kwargs: Any,
    ) -> None:
        """
        (Re)build the DLinear modules and optimizer.

        Called initially or after hyperparameter search to refresh shapes
        and optimizer with new hyperparameters.
        """
        self.input_window = input_window or self.input_window
        self.output_window = output_window or self.output_window
        self.kernel_size = kernel_size or self.kernel_size
        self.batch_size = batch_size or self.batch_size
        self.epochs = epochs or self.epochs
        self.lr = lr or self.lr

        self.decomp = series_decomp(self.kernel_size)

        if self.individual:
            self.linear_seasonal = nn.ModuleList([nn.Linear(self.input_window, self.output_window) for _ in range(self.channels)]).to(
                self.device
            )
            self.linear_trend = nn.ModuleList([nn.Linear(self.input_window, self.output_window) for _ in range(self.channels)]).to(
                self.device
            )
        else:
            self.linear_seasonal = nn.Linear(self.input_window, self.output_window).to(self.device)
            self.linear_trend = nn.Linear(self.input_window, self.output_window).to(self.device)

        params = list(self.linear_seasonal.parameters()) + list(self.linear_trend.parameters())
        self.optimizer = torch.optim.Adam(params, lr=self.lr)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass of DLinear.

        Args:
            x: (B, T, C) input tensor.

        Returns:
            (B, P, C) forecast tensor.
        """
        x = x.float()
        seq_last: Tensor = x[:, -1:, :].detach()
        x = x - seq_last

        seasonal_init, trend_init = self.decomp(x)
        seasonal_init, trend_init = seasonal_init.permute(0, 2, 1), trend_init.permute(0, 2, 1)

        if self.individual:
            seasonal_output = torch.zeros(
                [seasonal_init.size(0), seasonal_init.size(1), self.output_window],
                dtype=seasonal_init.dtype,
                device=seasonal_init.device,
            )
            trend_output = torch.zeros(
                [trend_init.size(0), trend_init.size(1), self.output_window],
                dtype=trend_init.dtype,
                device=trend_init.device,
            )
            for i in range(self.channels):
                seasonal_output[:, i, :] = self.linear_seasonal[i](seasonal_init[:, i, :])
                trend_output[:, i, :] = self.linear_trend[i](trend_init[:, i, :])
        else:
            seasonal_output = self.linear_seasonal(seasonal_init)
            trend_output = self.linear_trend(trend_init)

        x = seasonal_output + trend_output
        x = x.permute(0, 2, 1) + seq_last

        return x
