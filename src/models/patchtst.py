import logging
import math
import os
import sys
from typing import Any, List, Optional

import torch
import torch.nn as nn

current_path = os.path.dirname(__file__)
sys.path.append(current_path)

from layers.patchtst_layers import series_decomp
from layers.rev_in import RevIN

from .base_model import BaseModel, _time_feature_count


# ------------------------- Positional Embeddings ------------------------- #
class LearnablePositionalEmbedding(nn.Module):
    """
    Learnable positional embedding that grows to match sequence length.

    This module keeps a learnable parameter of shape (1, L, d_model) and expands it
    on-the-fly when the input length L increases.
    """

    def __init__(self, d_model: int):
        """
        Initialize the learnable positional embedding.

        Args:
            d_model: Channel dimension of the token embeddings.
        """
        super().__init__()
        self.pe: Optional[nn.Parameter] = None
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add (broadcasted) positional embeddings to input tokens.

        Args:
            x: Tensor of shape (B*, L, d_model).

        Returns:
            Tensor of shape (B*, L, d_model) with positional embeddings added.
        """
        L = x.size(1)
        if (self.pe is None) or (self.pe.size(1) < L):
            self.pe = nn.Parameter(torch.randn(1, L, x.size(2), device=x.device))

        return x + self.pe[:, :L, :]


class SinusoidalPositionalEncoding(nn.Module):
    """
    Classic sinusoidal positional encoding with dropout.

    Precomputes a buffer `pe` with sin/cos values and adds it to inputs.
    """

    def __init__(self, d_model: int, dropout: float = 0.0, max_len: int = 5000):
        """
        Initialize sinusoidal positional encoding.

        Args:
            d_model: Channel dimension of the token embeddings.
            dropout: Dropout probability applied after adding positional encodings.
            max_len: Maximum supported sequence length.
        """
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add precomputed positional encodings to input tokens.

        Args:
            x: Tensor of shape (B*, L, d_model).

        Returns:
            Tensor of shape (B*, L, d_model) with dropout applied after addition.
        """
        L = x.size(1)
        x = x + self.pe[:, :L]

        return self.dropout(x)


# ------------------------------ Core Blocks ------------------------------ #
class PatchEmbedding(nn.Module):
    """
    Linear projection from raw patch tokens to model dimension.

    Given tokens of shape (B*, L, P), projects the patch length P to `d_model`.
    """

    def __init__(self, patch_size: int, d_model: int):
        """
        Initialize patch embedding layer.

        Args:
            patch_size: Token length (number of time steps per patch).
            d_model: Dimension of the token embeddings.
        """
        super().__init__()
        self.proj = nn.Linear(patch_size, d_model)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Project patch tokens to embeddings.

        Args:
            tokens: Tensor of shape (B*, L, P).

        Returns:
            Tensor of shape (B*, L, d_model).
        """
        return self.proj(tokens)


class TSTEncoderLayer(nn.Module):
    """
    Transformer-style encoder layer used by PatchTST.

    Consists of:
        - LayerNorm + Multi-head Self-Attention (+ residual)
        - LayerNorm + 1x1 Conv FFN (+ residual)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        attn_dropout: float,
        ffn_dropout: float,
        residual_dropout: float,
    ):
        """
        Initialize a TST encoder layer.

        Args:
            d_model: Token embedding dimension.
            n_heads: Number of attention heads.
            d_ff: Hidden dimension of the FFN block.
            attn_dropout: Dropout within multi-head attention.
            ffn_dropout: Dropout within the FFN block.
            residual_dropout: Dropout applied to residual connections.
        """
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=attn_dropout,
            batch_first=True,
        )
        self.drop_attn = nn.Dropout(residual_dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Conv1d(d_model, d_ff, kernel_size=1),
            nn.GELU(),
            nn.Dropout(ffn_dropout),
            nn.Conv1d(d_ff, d_model, kernel_size=1),
        )
        self.drop_ffn = nn.Dropout(residual_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply self-attention + FFN with residual connections.

        Args:
            x: Tensor of shape (B*, L, d_model).

        Returns:
            Tensor of shape (B*, L, d_model).
        """
        # Self-attention block
        h = self.norm1(x)
        h, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop_attn(h)

        # FFN block (implemented with 1x1 convs)
        h = self.norm2(x).transpose(1, 2)  # (B*, d_model, L)
        h = self.ffn(h).transpose(1, 2)  # (B*, L, d_model)
        x = x + self.drop_ffn(h)

        return x


class TSTEncoder(nn.Module):
    """
    Stacked Transformer encoder layers (no decoder).

    Applies `num_layers` of `TSTEncoderLayer` sequentially.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        num_layers: int,
        attn_dropout: float,
        ffn_dropout: float,
        residual_dropout: float,
    ):
        """
        Initialize the Transformer encoder stack.

        Args:
            d_model: Token embedding dimension.
            n_heads: Number of attention heads in each layer.
            d_ff: Hidden dimension of FFN in each layer.
            num_layers: Number of encoder layers.
            attn_dropout: Dropout within attention.
            ffn_dropout: Dropout within the FFN.
            residual_dropout: Dropout for residual paths.
        """
        super().__init__()
        self.layers = nn.ModuleList(
            [
                TSTEncoderLayer(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    attn_dropout=attn_dropout,
                    ffn_dropout=ffn_dropout,
                    residual_dropout=residual_dropout,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode token embeddings through the stack.

        Args:
            x: Tensor of shape (B*, L, d_model).

        Returns:
            Tensor of shape (B*, L, d_model).
        """
        for layer in self.layers:
            x = layer(x)

        return x


class FlattenHead(nn.Module):
    """
    Aggregation head: global average over tokens, then Linear to output_window.

    Pools across the token length L, drops out, and projects to horizon H.
    """

    def __init__(self, d_model: int, output_window: int, dropout: float = 0.0):
        """
        Initialize the flatten-and-project head.

        Args:
            d_model: Token embedding dimension.
            output_window: Forecast horizon H.
            dropout: Dropout probability before projection.
        """
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Linear(d_model, output_window)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Pool encoded tokens and project to horizon.

        Args:
            x: Tensor of shape (B*, L, d_model).

        Returns:
            Tensor of shape (B*, H).
        """
        x = x.transpose(1, 2)  # (B*, d_model, L)
        x = self.pool(x).squeeze(-1)  # (B*, d_model)
        x = self.drop(x)
        x = self.proj(x)  # (B*, H)

        return x


# ---------------------------- PatchTST Module ---------------------------- #
class PatchTSTModel(BaseModel):
    """
    PatchTST forecaster (channel-independent backbone).

    IO (unified with BaseModel & NLinear):
        Input:  (B, T, C)
        Output: (B, H, C)

    Modes:
        - feature_mode='M': multivariate in/out (predict all C channels)
        - feature_mode='S': univariate   in/out (only target channel)

    Optional:
        - `revin`: RevIN normalization (applied only in 'M')
        - `decomposition`: moving-average series decomposition (res/trend)
    """

    def __init__(
        self,
        date_nm: str,
        target_nm: str,
        feature_nms: List[str],
        feature_mode: str = "M",
        freq: Optional[str] = None,
        input_window: int = 336,
        output_window: int = 96,
        patch_size: int = 16,
        patch_stride: Optional[int] = 8,
        d_model: int = 512,
        n_heads: int = 8,
        num_layers: int = 2,
        d_ff: int = 2048,
        dropout: float = 0.05,
        attn_dropout: float = 0.05,
        ffn_dropout: float = 0.05,
        residual_dropout: float = 0.05,
        decomposition: bool = False,
        kernel_size: int = 25,
        revin: bool = True,
        affine: bool = False,
        subtract_last: bool = False,
        pos_type: str = "learnable",
        head_dropout: float = 0.0,
        epochs: int = 100,
        batch_size: int = 128,
        lr: float = 0.0001,
        device: Optional[str] = None,
        seed: int = 2025,
        logger: logging.Logger = None,
    ) -> None:
        """
        Initialize the PatchTSTModel and build its submodules.

        Args:
            date_nm: Name of the date column in the dataset (metadata).
            target_nm: Name of the target column.
            feature_nms: Feature (channel) names used as inputs.
            feature_mode: 'M' for multivariate, 'S' for univariate.
            freq: Optional frequency string for time features (handled externally).
            input_window: Input sequence length T.
            output_window: Forecast horizon H.
            patch_size: Patch length P for tokenization.
            patch_stride: Step size between adjacent patches; defaults to `patch_size` if None.
            d_model: Token embedding size.
            n_heads: Number of attention heads.
            num_layers: Number of encoder layers.
            d_ff: FFN hidden dimension.
            dropout: Global dropout (not all blocks use this directly).
            attn_dropout: Dropout probability in attention layers.
            ffn_dropout: Dropout probability in FFN layers.
            residual_dropout: Dropout on residual connections.
            decomposition: Whether to apply simple series decomposition.
            kernel_size: Window size for the moving average in decomposition.
            revin: Whether to apply RevIN normalization (only in multivariate mode).
            affine: RevIN affine flag.
            subtract_last: RevIN subtract_last flag.
            pos_type: 'learnable' or 'sinusoidal' positional encodings.
            head_dropout: Dropout before the final projection head.
            epochs: Training epochs (stored for consistency with BaseModel API).
            batch_size: Batch size (stored for consistency).
            lr: Learning rate for optimizer.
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

        # Mode & channels
        if len(feature_nms) == 1:
            feature_mode = "S"
        self.feature_mode = feature_mode
        self.target_idx = self.feature_nms.index(self.target_nm)

        # Total channels including optional time features (handled by dataloader)
        self.channels = len(self.feature_nms) + _time_feature_count(self.freq)

        # Architecture params
        self.patch_size = patch_size
        self.patch_stride = patch_stride if patch_stride is not None else patch_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.num_layers = num_layers
        self.d_ff = d_ff
        self.dropout = dropout
        self.attn_dropout = attn_dropout
        self.ffn_dropout = ffn_dropout
        self.residual_dropout = residual_dropout

        self.decomposition = decomposition
        self.kernel_size = kernel_size
        self.revin = revin
        self.affine = affine
        self.subtract_last = subtract_last
        self.pos_type = pos_type.lower()
        self.head_dropout = head_dropout

        if self.decomposition:
            self.decomp_module = series_decomp(self.kernel_size)
        if self.revin:
            # RevIN expects (B, L, C)
            self.revin_layer = RevIN(self.channels, affine=self.affine, subtract_last=self.subtract_last)

        self._build_model()

    # --------------------------- Build / Rebuild --------------------------- #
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
        (Re)build submodules and optimizer (initial call and after hyperparameter search).

        Args:
            input_window: Optional override for input sequence length T.
            output_window: Optional override for forecast horizon H.
            batch_size: Optional override for batch size (stored only).
            epochs: Optional override for number of epochs (stored only).
            lr: Optional override for learning rate.
            **params: Additional overrides (e.g., patch_size, d_model, pos_type, etc.).
        """
        self.input_window = input_window or self.input_window
        self.output_window = output_window or self.output_window
        self.batch_size = batch_size or self.batch_size
        self.epochs = epochs or self.epochs
        self.lr = lr or self.lr

        # Override architecture parameters if provided
        self.patch_size = params.get("patch_size", self.patch_size)
        self.patch_stride = params.get("patch_stride", self.patch_stride)
        self.d_model = params.get("d_model", self.d_model)
        self.n_heads = params.get("n_heads", self.n_heads)
        self.num_layers = params.get("num_layers", self.num_layers)
        self.d_ff = params.get("d_ff", self.d_ff)
        self.dropout = params.get("dropout", self.dropout)
        self.attn_dropout = params.get("attn_dropout", self.attn_dropout)
        self.ffn_dropout = params.get("ffn_dropout", self.ffn_dropout)
        self.residual_dropout = params.get("residual_dropout", self.residual_dropout)
        self.pos_type = params.get("pos_type", self.pos_type)
        self.head_dropout = params.get("head_dropout", self.head_dropout)

        # Embedding
        self.patch_embed = PatchEmbedding(self.patch_size, self.d_model).to(self.device)
        self.pos_layer = (
            SinusoidalPositionalEncoding(self.d_model, dropout=0.0).to(self.device)
            if self.pos_type == "sinusoidal"
            else LearnablePositionalEmbedding(self.d_model).to(self.device)
        )

        # Encoder
        self.encoder = TSTEncoder(
            d_model=self.d_model,
            n_heads=self.n_heads,
            d_ff=self.d_ff,
            num_layers=self.num_layers,
            attn_dropout=self.attn_dropout,
            ffn_dropout=self.ffn_dropout,
            residual_dropout=self.residual_dropout,
        ).to(self.device)

        # Prediction head
        self.head = FlattenHead(
            d_model=self.d_model,
            output_window=self.output_window,
            dropout=self.head_dropout,
        ).to(self.device)

        # Optimizer
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)

    # ------------------------------- Forward ------------------------------- #
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Tensor of shape (batch_size, seq_len, channels).

        Returns:
            Tensor of shape (batch_size, pred_len, channels).
        """
        x = x.float()
        B, T, C_all = x.shape  # C_all may include exogenous/time features (pre-appended in dataloader)

        # Select channels by mode
        if self.feature_mode == "S":
            x = x[:, :, self.target_idx : self.target_idx + 1]  # (B, T, 1)
        C = x.size(2)

        # RevIN (only meaningful in multivariate mode)
        if self.revin and self.feature_mode != "S":
            # RevIN expects (B, L, C)
            x = self.revin_layer(x, "norm")

        # Optional series decomposition (expects (B, C, T))
        if self.decomposition and self.feature_mode != "S":
            xbct = x.transpose(1, 2)  # (B, C, T)
            res, trend = self.decomp_module(xbct)
            x = (res + trend).transpose(1, 2)  # back to (B, T, C)

        # Patchify along time: convert to (B, C, T) then unfold
        xbct = x.transpose(1, 2)  # (B, C, T)
        patches = xbct.unfold(dimension=2, size=self.patch_size, step=self.patch_stride)  # (B, C, L, P)
        B2, C2, L, P = patches.size()
        assert B2 == B and C2 == C, "Unexpected patch shape after unfold."

        # Merge batch & channel for channel-independent processing
        tokens = patches.reshape(B * C, L, P)  # (B*C, L, P)

        # Embed + positional encoding + encoder
        h = self.patch_embed(tokens)  # (B*C, L, d_model)
        h = self.pos_layer(h)  # (B*C, L, d_model)
        h = self.encoder(h)  # (B*C, L, d_model)

        # Head to predictions per channel, then restore shape
        pred = self.head(h)  # (B*C, H)
        y = pred.view(B, C, self.output_window).transpose(1, 2)  # (B, H, C)

        # RevIN denorm on outputs (multivariate only)
        if self.revin and self.feature_mode != "S":
            y = self.revin_layer(y, "denorm")  # RevIN handles (B, L, C)

        return y
