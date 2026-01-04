import torch
import torch.nn as nn


class FeedForward(nn.Module):
    """
    Simple 2-layer MLP with dropout and activation.
    """

    def __init__(self, dim_in: int, dim_hidden: int, dim_out: int, dropout: float = 0.0, activation: str = "gelu"):
        super().__init__()

        self.dim_in = dim_in
        self.dim_hidden = dim_hidden
        self.dim_out = dim_out

        act = nn.GELU() if activation.lower() == "gelu" else nn.ReLU()
        self.net = nn.Sequential(
            nn.Linear(dim_in, dim_hidden),
            act,
            nn.Dropout(dropout),
            nn.Linear(dim_hidden, dim_out),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MixerLayer(nn.Module):
    """
    One Mixer block consisting of:
        1) Token/Temporal mixing (mix along sequence length)
        2) Channel mixing (mix along feature/channel dimension)

    Expect input of shape: (B, L, C)
    """

    def __init__(
        self,
        seq_len: int,
        n_channels: int,
        expansion_factor: int = 4,
        dropout: float = 0.0,
        activation: str = "gelu",
        prenorm: bool = True,
    ):
        super().__init__()
        self.prenorm = prenorm

        hidden_t = int(seq_len * expansion_factor)
        hidden_c = int(n_channels * expansion_factor)

        ## Token mixing: operate on transposed so that "token dim" becomes last
        self.token_norm = nn.LayerNorm(n_channels) if prenorm else nn.Identity()
        self.token_ff = FeedForward(seq_len, hidden_t, seq_len, dropout, activation)

        ## Channel mixing
        self.channel_norm = nn.LayerNorm(n_channels) if prenorm else nn.Identity()
        self.channel_ff = FeedForward(n_channels, hidden_c, n_channels, dropout, activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, C)

        Returns:
            (B, L, C)
        """
        ## Token mixing
        if self.prenorm:
            y = self.token_norm(x)
        else:
            y = x
        y = y.transpose(1, 2)  # (B, C, L)
        y = self.token_ff(y).transpose(1, 2)  # back to (B, L, C)
        x = x + y

        ## Channel mixing
        if self.prenorm:
            z = self.channel_norm(x)
        else:
            z = x
        z = self.channel_ff(z)
        x = x + z

        return x
