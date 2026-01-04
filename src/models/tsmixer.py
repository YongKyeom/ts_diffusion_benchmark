import logging
import os
import sys
from typing import Any, List, Optional

import torch
import torch.nn as nn

current_path = os.path.dirname(__file__)
sys.path.append(current_path)

from layers.tsmixer_layers import MixerLayer

from .base_model import BaseModel, _time_feature_count


class TSMixerBackbone(nn.Module):
    """
    Stacked Mixer blocks followed by a projection along the time dimension.

    Given (B, L, C), applies `depth` Mixer layers, then linearly projects the
    time axis from `seq_len` to `pred_len` to produce (B, pred_len, C).
    """

    def __init__(
        self,
        seq_len: int,
        n_channels: int,
        pred_len: int,
        depth: int = 4,
        expansion_factor: int = 256,
        dropout: float = 0.3,
        activation: str = "gelu",
        prenorm: bool = True,
    ) -> None:
        """
        Initialize the TSMixer backbone.

        Args:
            seq_len: Input sequence length L.
            n_channels: Number of input channels C.
            pred_len: Forecast horizon P.
            depth: Number of Mixer blocks.
            expansion_factor: Expansion ratio in MLPs inside Mixer blocks.
            dropout: Dropout probability in Mixer blocks.
            activation: Activation function name used in Mixer blocks.
            prenorm: Whether to apply pre-norm inside Mixer blocks.
        """
        super().__init__()
        self.seq_len = seq_len
        self.n_channels = n_channels
        self.pred_len = pred_len

        self.blocks = nn.ModuleList(
            [
                MixerLayer(
                    seq_len=seq_len,
                    n_channels=n_channels,
                    expansion_factor=expansion_factor,
                    dropout=dropout,
                    activation=activation,
                    prenorm=prenorm,
                )
                for _ in range(depth)
            ]
        )
        # Final projection along time: (B, L, C) → (B, P, C)
        self.proj = nn.Linear(seq_len, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the backbone.

        Args:
            x: Input tensor of shape (B, L, C).

        Returns:
            Tensor of shape (B, pred_len, C).
        """
        for blk in self.blocks:
            x = blk(x)  # (B, L, C)

        # Project along the time dimension
        x = x.transpose(1, 2)  # (B, C, L)
        x = self.proj(x)  # (B, C, P)
        x = x.transpose(1, 2)  # (B, P, C)

        # Final shape: (B, pred_len, channels)
        return x


class TSMixerModel(BaseModel):
    """
    TSMixer forecaster (channel-last, BaseModel-compatible).

    Unified I/O:
        Input:  (B, T, C_all)  where C_all = variables + optional time feats
        Output: (B, P, C_y)    where P = output_window, C_y = num_out_vars

    Notes:
        - The baseline TSMixer uses only the variable channels and ignores
        time features (if any). This mirrors common implementations for fair comparison.
    """

    def __init__(
        self,
        date_nm: str,
        target_nm: str,
        feature_nms: List[str],
        freq: Optional[str] = None,
        input_window: int = 336,
        output_window: int = 96,
        depth: int = 4,
        expansion_factor: int = 256,
        dropout: float = 0.3,
        activation: str = "gelu",
        prenorm: bool = True,
        epochs: int = 100,
        batch_size: int = 32,
        lr: float = 1e-5,
        device: Optional[str] = None,
        seed: int = 2025,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        """
        Initialize the TSMixer model and its backbone.

        Args:
            date_nm: Name of the date column in the dataset.
            target_nm: Name of the target column.
            feature_nms: Names of variable features (the first element is usually the target).
            freq: Optional frequency string (used externally to decide time features).
            input_window: Input sequence length T.
            output_window: Forecast horizon P.
            depth: Number of Mixer blocks in the backbone.
            expansion_factor: Expansion ratio for MLPs in Mixer blocks.
            dropout: Dropout probability inside Mixer blocks.
            activation: Activation function used in Mixer blocks.
            prenorm: Whether to use pre-norm in Mixer blocks.
            epochs: Training epochs (stored for consistency).
            batch_size: Batch size (stored for consistency).
            lr: Learning rate for optimizer.
            device: Device string (e.g., 'cpu' or 'cuda').
            seed: Random seed.
            logger: Optional logger instance.
        """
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

        # Mixer configuration
        self.depth = depth
        self.expansion_factor = expansion_factor
        self.dropout = dropout
        self.activation = activation
        self.prenorm = prenorm

        # Channels
        self.num_out_vars = len(self.feature_nms)  # number of predicted variables
        self.time_feats = _time_feature_count(self.freq)  # count of optional time features
        self.num_in_vars = len(self.feature_nms)  # exclude time features

        self._build_model()

    def _build_model(
        self,
        input_window: Optional[int] = None,
        output_window: Optional[int] = None,
        batch_size: Optional[float] = None,
        epochs: Optional[float] = None,
        lr: Optional[float] = None,
        **params: Any,
    ) -> None:
        """
        Build/Reset TSMixer (called at init and after hyperparameter search).

        Args:
            input_window: Optional override for input sequence length T.
            output_window: Optional override for forecast horizon P.
            batch_size: Optional override for batch size (stored only).
            epochs: Optional override for number of epochs (stored only).
            lr: Optional override for learning rate.
            **params: Additional overrides for depth/expansion/dropout/activation/prenorm.
        """
        self.input_window = input_window or self.input_window
        self.output_window = output_window or self.output_window
        self.batch_size = batch_size or self.batch_size
        self.epochs = epochs or self.epochs
        self.lr = lr or self.lr

        self.depth = params.get("depth", self.depth)
        self.expansion_factor = params.get("expansion_factor", self.expansion_factor)
        self.dropout = params.get("dropout", self.dropout)
        self.activation = params.get("activation", self.activation)
        self.prenorm = params.get("prenorm", self.prenorm)
        lr = params.get("lr", self.lr)

        # Backbone expects (B, L, C) with C = num_in_vars (variables; time feats excluded)
        self.backbone = TSMixerBackbone(
            seq_len=self.input_window,
            n_channels=self.num_in_vars,
            pred_len=self.output_window,
            depth=self.depth,
            expansion_factor=self.expansion_factor,
            dropout=self.dropout,
            activation=self.activation,
            prenorm=self.prenorm,
        )

        self.to(self.device)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass compatible with BaseModel.

        Args:
            x: Input tensor of shape (B, T, C_all) where C_all = variables + optional time_feats.

        Returns:
            Tensor of shape (B, P, C_y) where P = output_window, C_y = num_out_vars.
        """
        x = x.float()
        B, T, C_all = x.shape

        # Split variables (front part) and ignore time features if appended after
        vars_x = x[:, :, : self.num_in_vars]  # (B, T, C_vars)

        # Backbone expects (B, L, C) == (B, T, C_vars)
        out = self.backbone(vars_x)  # (B, P, C_vars)

        # Keep only the first `num_out_vars` channels as outputs (target variables first)
        out = out[:, :, : self.num_out_vars]  # (B, P, C_y)

        # Final shape: (B, pred_len, channels)
        return out
