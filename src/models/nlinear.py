import logging
from typing import Any, List, Optional

import torch
import torch.nn as nn
from torch import Tensor

from .base_model import BaseModel


class NLinearModel(BaseModel):
    """
    NLinear forecasting model (Linear head with last-step shift).

    Pipeline:
        1) Subtract last time-step per channel to mitigate distribution shift.
        2) Apply a linear projection from `seq_len` to `pred_len`.
            - CD (individual=True): per-channel linear layers.
            - CI (individual=False): a single shared linear layer across channels.
        3) Add back the removed last-step shift.
    """

    def __init__(
        self,
        date_nm: str,
        target_nm: str,
        feature_nms: List[str],
        freq: Optional[str] = None,
        input_window: int = 335,
        output_window: int = 96,
        individual: bool = False,
        epochs: int = 100,
        batch_size: int = 32,
        lr: float = 1e-3,
        device: Optional[str] = None,
        seed: int = 2025,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        """
        Initialize NLinearModel with linear layer(s) and shared training utilities.

        Args:
            date_nm: Name of the date column.
            target_nm: Name of the target column.
            feature_nms: List of feature column names (channels).
            freq: Frequency of time features (unused if None).
            input_window: Length of input sequence (seq_len).
            output_window: Length of prediction horizon (pred_len).
            individual: Use channel-dependent (True) or channel-independent (False) linear layer(s).
            epochs: Number of training epochs (stored for consistency).
            batch_size: Training batch size (stored for consistency).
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
        # Model-specific attributes
        self.input_window: int = input_window
        self.output_window: int = output_window
        self.individual: bool = individual
        self.channels: int = len(self.feature_nms)  # number of variables (channels)

        # Build layers/optimizer
        self._build_model()

    def _build_model(
        self,
        input_window: Optional[int] = None,
        output_window: Optional[int] = None,
        batch_size: Optional[int] = None,
        epochs: Optional[int] = None,
        lr: Optional[float] = None,
        **kwargs: Any,
    ) -> None:
        """
        (Re)build NLinear modules and optimizer.

        This method may be called initially or after hyperparameter search to
        refresh shapes and the optimizer with new hyperparameters.
        """
        # Update hyperparameters if overrides are provided
        self.input_window = input_window or self.input_window
        self.output_window = output_window or self.output_window
        self.batch_size = batch_size or self.batch_size
        self.epochs = epochs or self.epochs
        self.lr = lr or self.lr

        if self.individual:
            # CD (Channel-Dependent): separate linear layer per channel
            self.linear = nn.ModuleList([nn.Linear(self.input_window, self.output_window) for _ in range(self.channels)]).to(self.device)
        else:
            # CI (Channel-Independent): shared linear across all channels
            self.linear = nn.Linear(self.input_window, self.output_window).to(self.device)

        # Optimizer on linear parameters only (as in original logic)
        params = (
            self.linear.parameters() if not isinstance(self.linear, nn.ModuleList) else [p for m in self.linear for p in m.parameters()]
        )
        self.optimizer = torch.optim.Adam(params, lr=self.lr)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass of NLinear.

        Args:
            x: (B, T, C) input tensor.

        Returns:
            (B, P, C) forecast tensor.
        """
        # Ensure float32 for computation
        x = x.float()

        # Save and remove last value per channel to mitigate distribution shift
        seq_last: Tensor = x[:, -1:, :].detach()
        x = x - seq_last

        if self.individual:
            # CD (Channel-Dependent): apply each per-channel linear to its corresponding series
            output = torch.zeros([x.size(0), self.output_window, x.size(2)], dtype=x.dtype, device=x.device)
            for i in range(self.channels):
                output[:, :, i] = self.linear[i](x[:, :, i])
            x = output

        else:
            # CI (Channel-Independent): linear projects time dimension, shared across channels
            # Permute to (B, C, T) -> apply Linear(T->P) -> back to (B, P, C)
            x = self.linear(x.permute(0, 2, 1)).permute(0, 2, 1)

        # Restore the previously removed shift
        x = x + seq_last

        return x
