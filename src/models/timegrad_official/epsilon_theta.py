import math
from typing import Tuple

import torch
import torch.nn.functional as F
from torch import nn


class DiffusionEmbedding(nn.Module):
    """
    Diffusion embedding module used in the TimeGrad architecture.

    This module builds a Fourier-based embedding table for a range of diffusion
    timesteps and applies two linear projections with SiLU activations to
    produce a fixed-size embedding for a given diffusion step.

    Args:
        dim: The base dimension of the sinusoidal embedding (before doubling).
        proj_dim: The dimension of the output projection.
        max_steps: The maximum number of diffusion steps supported.
    """

    def __init__(self, dim: int, proj_dim: int, max_steps: int = 500) -> None:
        super().__init__()
        # Precompute a lookup table of sinusoidal embeddings and register it as
        # a buffer so it moves with the module across devices. We mark it
        # non-persistent since it's derived data.
        self.register_buffer("embedding", self._build_embedding(dim, max_steps), persistent=False)
        self.projection1 = nn.Linear(dim * 2, proj_dim)
        self.projection2 = nn.Linear(proj_dim, proj_dim)

    def forward(self, diffusion_step: torch.Tensor) -> torch.Tensor:
        """Return the projected embedding for a given diffusion step."""
        x = self.embedding[diffusion_step]
        x = self.projection1(x)
        x = F.silu(x)
        x = self.projection2(x)
        x = F.silu(x)
        return x

    def _build_embedding(self, dim: int, max_steps: int) -> torch.Tensor:
        """
        Construct a (max_steps, dim*2) sinusoidal table used for the
        diffusion embedding.
        """
        steps = torch.arange(max_steps).unsqueeze(1)  # [T,1]
        dims = torch.arange(dim).unsqueeze(0)  # [1,dim]
        table = steps * 10.0 ** (dims * 4.0 / dim)  # [T,dim]
        table = torch.cat([torch.sin(table), torch.cos(table)], dim=1)
        return table


class ResidualBlock(nn.Module):
    """
    Dilated convolutional residual block used in EpsilonTheta.

    Args:
        hidden_size: Size of the diffusion embedding projection.
        residual_channels: Number of channels in the residual pathway.
        dilation: Dilation factor for the causal convolution.
    """

    def __init__(self, hidden_size: int, residual_channels: int, dilation: int) -> None:
        super().__init__()
        # Dilated convolution splits into gate and filter channels (2x)
        self.dilated_conv = nn.Conv1d(
            residual_channels,
            2 * residual_channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
            padding_mode="circular",
        )
        # Linear projection for diffusion embedding
        self.diffusion_projection = nn.Linear(hidden_size, residual_channels)
        # Projection for conditioning features
        self.conditioner_projection = nn.Conv1d(
            1,
            2 * residual_channels,
            kernel_size=1,
            padding=2,
            padding_mode="circular",
        )
        # Projection after gated activation
        self.output_projection = nn.Conv1d(residual_channels, 2 * residual_channels, kernel_size=1)

        # Initialize convolution weights to avoid zero gradients
        nn.init.kaiming_normal_(self.conditioner_projection.weight)
        nn.init.kaiming_normal_(self.output_projection.weight)

    def forward(
        self,
        x: torch.Tensor,
        conditioner: torch.Tensor,
        diffusion_step: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through the residual block.

        Args:
            x: Input tensor of shape (batch, channels, length).
            conditioner: Conditioning tensor to be added.
            diffusion_step: Diffusion step embedding of shape (batch, hidden_size).

        Returns:
            A tuple of (residual output, skip connection) both with shape like `x`.
        """
        # Apply diffusion embedding
        diffusion_step = self.diffusion_projection(diffusion_step).unsqueeze(-1)
        # Project conditioner
        conditioner = self.conditioner_projection(conditioner)

        # Add diffusion embedding and apply dilated convolution with conditioning
        y = x + diffusion_step
        y = self.dilated_conv(y) + conditioner

        # Gated activation
        gate, filter = torch.chunk(y, 2, dim=1)
        y = torch.sigmoid(gate) * torch.tanh(filter)

        # Output projection and leaky ReLU
        y = self.output_projection(y)
        y = F.leaky_relu(y, 0.4)
        # Split into residual and skip connection
        residual, skip = torch.chunk(y, 2, dim=1)
        return (x + residual) / math.sqrt(2.0), skip


class CondUpsampler(nn.Module):
    """
    Upsamples the conditioning vector to match the residual channels dimension.

    Args:
        cond_length: Length of the conditioning vector.
        target_dim: Dimension of the target series.
    """

    def __init__(self, cond_length: int, target_dim: int) -> None:
        super().__init__()
        self.linear1 = nn.Linear(cond_length, target_dim // 2)
        self.linear2 = nn.Linear(target_dim // 2, target_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear1(x)
        x = F.leaky_relu(x, 0.4)
        x = self.linear2(x)
        x = F.leaky_relu(x, 0.4)
        return x


class EpsilonTheta(nn.Module):
    """
    Denoising function for the diffusion model in TimeGrad.

    Predicts the score (noise) for each timestep of the target given diffusion
    embeddings and conditioning on an encoded history.

    Args:
        target_dim: Dimensionality of the target series (number of variables).
        cond_length: Length of the conditioning vector from the RNN encoder.
        time_emb_dim: Dimensionality of the diffusion embedding.
        residual_layers: Number of residual blocks to stack.
        residual_channels: Number of channels in the residual pathway.
        dilation_cycle_length: Cycle length for increasing dilations.
        residual_hidden: Dimensionality of the hidden projection for diffusion embedding.
    """

    def __init__(
        self,
        target_dim: int,
        cond_length: int,
        time_emb_dim: int = 16,
        residual_layers: int = 8,
        residual_channels: int = 8,
        dilation_cycle_length: int = 2,
        residual_hidden: int = 64,
    ) -> None:
        super().__init__()
        # Project the 1D input series to residual_channels
        self.input_projection = nn.Conv1d(1, residual_channels, kernel_size=1, padding=2, padding_mode="circular")
        # Diffusion embedding module
        self.diffusion_embedding = DiffusionEmbedding(time_emb_dim, proj_dim=residual_hidden)
        # Upsample the conditioning vector to match target_dim
        self.cond_upsampler = CondUpsampler(target_dim=target_dim, cond_length=cond_length)
        # Stack residual blocks
        self.residual_layers = nn.ModuleList(
            [
                ResidualBlock(
                    residual_channels=residual_channels,
                    dilation=2 ** (i % dilation_cycle_length),
                    hidden_size=residual_hidden,
                )
                for i in range(residual_layers)
            ]
        )
        # Projection for skip connections
        self.skip_projection = nn.Conv1d(residual_channels, residual_channels, kernel_size=3)
        # Final projection to a single channel
        self.output_projection = nn.Conv1d(residual_channels, 1, kernel_size=3)

        # Initialize weights
        nn.init.kaiming_normal_(self.input_projection.weight)
        nn.init.kaiming_normal_(self.skip_projection.weight)
        nn.init.zeros_(self.output_projection.weight)

    def forward(self, inputs: torch.Tensor, time: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Compute the noise prediction for the current diffusion step.

        Args:
            inputs: Input tensor of shape (batch, 1, length).
            time: Diffusion timesteps (batch,) used to lookup embeddings.
            cond: Conditioning tensor of shape (batch, cond_length).

        Returns:
            A tensor of shape (batch, 1, length) with the predicted noise.
        """
        # Project input
        x = self.input_projection(inputs)
        x = F.leaky_relu(x, 0.4)

        # Embed the diffusion step and upsample conditioning
        diffusion_step = self.diffusion_embedding(time)
        cond_up = self.cond_upsampler(cond)

        # Collect skip connections
        skip = []
        for layer in self.residual_layers:
            x, skip_connection = layer(x, cond_up, diffusion_step)
            skip.append(skip_connection)

        # Combine skip connections
        x = torch.sum(torch.stack(skip), dim=0) / math.sqrt(len(self.residual_layers))
        x = self.skip_projection(x)
        x = F.leaky_relu(x, 0.4)
        x = self.output_projection(x)
        return x
