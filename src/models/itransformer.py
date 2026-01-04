import logging
import os
import sys
from typing import Any, List, Optional

import torch
import torch.nn as nn

current_path = os.path.dirname(__file__)
sys.path.append(current_path)

from layers.embed import DataEmbedding_inverted
from layers.self_attention_family import AttentionLayer, FullAttention
from layers.transformer_enc_dec import Encoder, EncoderLayer

from .base_model import BaseModel


class ITransformerModel(BaseModel):
    """
    iTransformer (Encoder-only, inverted dimension tokens)

    Unified I/O with BaseModel:
        - Args:
            x (torch.Tensor): Input tensor of shape (batch, seq_len, channels)
        - Returns:
            torch.Tensor: Output tensor of shape (batch, pred_len, channels)

    Notes:
        * Variables (feature channels) are treated as tokens ("inverted"),
          but the public interface remains channel-last like the other models.
        * Time features (if present) are accepted as extra channels trailing
          the variable channels. We detect them dynamically at forward-time
          so the model works whether the DataLoader appended them or not.
    """

    def __init__(
        self,
        date_nm: str,
        target_nm: str,
        feature_nms: List[str],
        freq: Optional[str] = None,
        input_window: int = 336,
        output_window: int = 96,
        d_model: int = 512,
        n_heads: int = 8,
        e_layers: int = 2,
        d_ff: int = 2048,
        factor: int = 1,
        embed: str = "fixed",
        dropout: float = 0.1,
        activation: str = "gelu",
        use_norm: bool = True,
        output_attention: bool = False,
        epochs: int = 100,
        batch_size: int = 32,
        lr: float = 0.0001,
        device: Optional[str] = None,
        seed: int = 2025,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        """
        Initialize ITransformerModel and build encoder-only architecture.

        Args:
            date_nm: Name of the date column (metadata).
            target_nm: Name of the target column.
            feature_nms: List of feature names (variables) used as input channels.
            freq: Optional frequency string (handled externally for time features).
            input_window: Input sequence length (L).
            output_window: Forecast horizon (H).
            d_model: Token embedding dimension.
            n_heads: Number of attention heads.
            e_layers: Number of encoder layers.
            d_ff: Hidden size of feed-forward network inside each encoder layer.
            factor: Attention sparsity factor (passed to FullAttention).
            embed: Embedding type for `DataEmbedding_inverted` (kept for parity).
            dropout: Dropout probability used across the encoder.
            activation: Activation function used in encoder layers.
            use_norm: Whether to apply per-variable non-stationary normalization.
            output_attention: Whether encoder returns attention maps (unused downstream).
            epochs: Training epochs (stored for consistency with BaseModel).
            batch_size: Batch size (stored for consistency).
            lr: Learning rate.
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

        # Architecture / hyper-params (stored as attributes to support rebuild via _build_model)
        self.d_model = d_model
        self.n_heads = n_heads
        self.e_layers = e_layers
        self.d_ff = d_ff
        self.factor = factor
        self.embed = embed
        self.dropout = dropout
        self.activation = activation
        self.use_norm = use_norm
        self.output_attention = output_attention

        # Channels
        self.num_in_vars = len(self.feature_nms)  # input variable channels (predictors)
        self.num_out_vars = len(self.feature_nms)  # output channels (predict all vars)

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
        Build/Reset iTransformer (called once or after hyperopt).

        Args:
            input_window: Optional override for input sequence length.
            output_window: Optional override for forecast horizon.
            batch_size: Optional override for batch size (stored only).
            epochs: Optional override for number of epochs (stored only).
            lr: Optional override for the learning rate.
            **params: Additional hyperparameters to override (d_model, n_heads, etc.).
        """
        # Sync overridable training hyperparameters
        self.input_window = input_window or self.input_window
        self.output_window = output_window or self.output_window
        self.batch_size = batch_size or self.batch_size
        self.epochs = epochs or self.epochs
        self.lr = lr or self.lr

        # Sync architectural hyperparameters if provided
        self.d_model = params.get("d_model", self.d_model)
        self.n_heads = params.get("n_heads", self.n_heads)
        self.e_layers = params.get("e_layers", self.e_layers)
        self.d_ff = params.get("d_ff", self.d_ff)
        self.dropout = params.get("dropout", self.dropout)

        # Embedding (inverted): treat variables as tokens, sequence length as feature dim
        # Expects inputs shaped like (B, L, N_vars) at call time
        self.enc_embedding = DataEmbedding_inverted(
            c_in=self.input_window,
            d_model=self.d_model,
            dropout=self.dropout,
        )

        # Encoder stack
        enc_layers = [
            EncoderLayer(
                AttentionLayer(
                    FullAttention(
                        mask_flag=False,
                        factor=self.factor,
                        attention_dropout=self.dropout,
                        output_attention=self.output_attention,
                    ),
                    d_model=self.d_model,
                    n_heads=self.n_heads,
                ),
                d_model=self.d_model,
                d_ff=self.d_ff,
                dropout=self.dropout,
                activation=self.activation,
            )
            for _ in range(self.e_layers)
        ]
        self.encoder = Encoder(enc_layers, norm_layer=nn.LayerNorm(self.d_model))

        # Projection head: d_model -> horizon
        self.projector = nn.Linear(self.d_model, self.output_window, bias=True)

        # Device/optimizer
        self.to(self.device)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: (B, seq_len, channels) input tensor in channel-last format.

        Returns:
            (B, pred_len, channels) forecast tensor.
        """
        x = x.float()
        B, L, C_all = x.shape

        # Split into variable tokens and (optional) time features appended after variables
        N_vars = self.num_in_vars
        vars_x = x[:, :, :N_vars]  # (B, L, N_vars)
        time_feats_actual = max(0, C_all - N_vars)
        time_x = x[:, :, N_vars:] if time_feats_actual > 0 else None  # (B, L, time_feats) or None

        # iTransformer uses variable-as-token; keep (B, L, N_vars)
        x_enc = vars_x
        x_mark_enc = time_x  # (B, L, time_feats) or None

        # Non-stationary normalization along time dimension (per variable)
        if self.use_norm:
            means = x_enc.mean(dim=1, keepdim=True).detach()  # (B,1,N_vars)
            x_norm = x_enc - means
            stdev = torch.sqrt(torch.var(x_norm, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_norm = x_norm / stdev
        else:
            x_norm = x_enc
            means, stdev = None, None

        # Embedding + Encoder
        enc_out = self.enc_embedding(x_norm, x_mark_enc)  # -> (B, N_all, d_model)
        enc_out, _ = self.encoder(enc_out, attn_mask=None)

        # Project to horizon per token, then keep only original variable tokens
        dec_out = self.projector(enc_out).permute(0, 2, 1)  # (B, H, N_all)
        dec_out = dec_out[:, :, :N_vars]  # (B, H, N_vars)
        dec_out = dec_out[:, :, : self.num_out_vars]  # (B, H, C_out)

        # De-normalize
        if self.use_norm:
            dec_out = dec_out * stdev[:, 0, : self.num_out_vars].unsqueeze(1) + means[:, 0, : self.num_out_vars].unsqueeze(1)

        # Final shape: (B, pred_len, channels)
        return dec_out
