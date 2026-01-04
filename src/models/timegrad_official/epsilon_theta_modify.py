import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .epsilon_theta import EpsilonTheta as OriginalEpsilonTheta


class WrappedEpsilonTheta(nn.Module):
    """
    Official EpsilonTheta를 래핑하여 cond_up 모양을 (B, 1, length)로 맞춰주는 클래스.
    """

    def __init__(self, *args, **kwargs):
        super().__init__()

        self.inner = OriginalEpsilonTheta(*args, **kwargs)

        self.input_projection = self.inner.input_projection
        self.diffusion_embedding = self.inner.diffusion_embedding
        self.cond_upsampler = self.inner.cond_upsampler
        self.residual_layers = self.inner.residual_layers
        self.skip_projection = self.inner.skip_projection
        self.output_projection = self.inner.output_projection

    def forward(self, inputs: torch.Tensor, time: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        공식 EpsilonTheta의 forward 로직을 그대로 따르되,
        cond_up = cond_upsampler(cond) 이후에 채널 차원을 추가해 (B, 1, length) 형태로 변환합니다.
        """
        # inputs: (B,1,length)
        x = self.input_projection(inputs)
        x = F.leaky_relu(x, 0.4)

        diffusion_step = self.diffusion_embedding(time)  # (B, residual_hidden)
        cond_up = self.cond_upsampler(cond)  # (B, length)
        cond_up = cond_up.unsqueeze(1)  # (B, 1, length)  <-- 채널 차원 추가

        skip = []
        for layer in self.residual_layers:
            x, skip_connection = layer(x, cond_up, diffusion_step)
            skip.append(skip_connection)

        x = torch.sum(torch.stack(skip), dim=0) / math.sqrt(len(self.residual_layers))
        x = self.skip_projection(x)
        x = F.leaky_relu(x, 0.4)
        x = self.output_projection(x)
        return x
