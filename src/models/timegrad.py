# src/models/timegrad.py
import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.base_model import BaseModel
from models.timegrad_official.epsilon_theta_modify import WrappedEpsilonTheta
from models.timegrad_official.gaussian_diffusion import GaussianDiffusion
from models.timegrad_official.scaler import MeanScaler


class GRUContext(nn.Module):
    """
    간단한 GRU 인코더: 입력 이력 (B,T,C) -> 컨텍스트 (B,d_ctx)
    """

    def __init__(self, in_channels: int, d_ctx: int):
        super().__init__()
        self.gru = nn.GRU(input_size=in_channels, hidden_size=d_ctx, num_layers=1, batch_first=True)

    def forward(self, x_hist: torch.Tensor) -> torch.Tensor:
        # x_hist: (B, T, C)
        _, h = self.gru(x_hist)  # (1,B,d_ctx)
        return h.squeeze(0)  # (B,d_ctx)


class TimeGradModel(BaseModel):
    """
    TimeGrad (공식 구현 철학 준수):
        - 학습: ε-예측 손실 (p_losses)
        - 추론: 역확산 샘플링 (p_sample_loop)
        - 스케일링: 과거 컨텍스트에서 scale만 추출하여 표준화/복원 (평균 제거 없음)
    입력  : (B, T, C)
    출력  : (B, H, C)
    """

    def __init__(
        self,
        date_nm: str,
        target_nm: str,
        feature_nms: List[str],
        freq: Optional[str] = None,
        input_window: int = 96,
        output_window: int = 24,
        # 확산 하이퍼파라미터
        num_diffusion_steps: int = 100,
        beta_schedule: str = "cosine",
        beta_end: float = 0.1,
        loss_type: str = "l2",
        # 인코더/노이즈 네트워크 차원
        d_ctx: int = 40,
        d_n: int = 64,
        d_hidden: int = 256,
        residual_layers: int = 8,
        residual_channels: int = 8,
        dilation_cycle_length: int = 2,
        residual_hidden: Optional[int] = None,
        # 학습/최적화
        epochs: int = 100,
        batch_size: int = 16,
        lr: float = 1e-3,
        # 안정화 옵션
        clip_std: float = 5.0,  # 표준공간/복원공간 클리핑(≈ 5σ)
        context_length: Optional[int] = None,  # scale 산출용 컨텍스트 길이 (기본=output_window)
        device: Optional[str] = None,
        seed: int = 2025,
        logger: Optional[logging.Logger] = None,
    ) -> None:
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
        # 모델 속성
        self.input_window = input_window
        self.output_window = output_window
        self.batch_size = batch_size
        self.epochs = epochs
        self.lr = lr
        self.channels = len(feature_nms)

        # 공식 철학과 맞춘 스케일링/안정화 설정
        self.clip_std = float(clip_std)
        # 공식은 기본적으로 prediction_length를 context로 쓰므로 그에 맞춤
        self.context_length = int(context_length) if context_length is not None else int(self.output_window)

        # 컨텍스트 인코더 (공식은 RNN 인코더 사용)
        self.ctx_enc = GRUContext(in_channels=self.channels, d_ctx=d_ctx)

        # 공식 EpsilonTheta를 래핑(Conv1d 입력 채널 문제 해결)
        self.eps_net = WrappedEpsilonTheta(
            target_dim=self.channels,
            cond_length=d_ctx,
            time_emb_dim=d_n,
            residual_layers=residual_layers,
            residual_channels=residual_channels,
            dilation_cycle_length=dilation_cycle_length,
            residual_hidden=residual_hidden if residual_hidden is not None else d_hidden,
        )

        # 공식 GaussianDiffusion
        self.diffusion = GaussianDiffusion(
            denoise_fn=self.eps_net,
            input_size=self.channels,
            diff_steps=num_diffusion_steps,
            beta_end=beta_end,
            loss_type=loss_type,
            beta_schedule=beta_schedule,
        )

        # Scaler
        self.scaler = MeanScaler(keepdim=False)

        # 옵티마이저
        self._build_model()

    # --------------------- 빌드/옵티마이저 --------------------- #
    def _build_model(
        self,
        input_window: Optional[int] = None,
        output_window: Optional[int] = None,
        batch_size: Optional[int] = None,
        epochs: Optional[int] = None,
        lr: Optional[float] = None,
        **kwargs: Any,
    ) -> None:
        self.input_window = input_window or self.input_window
        self.output_window = output_window or self.output_window
        self.batch_size = batch_size or self.batch_size
        self.epochs = epochs or self.epochs
        self.lr = lr or self.lr
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)

    # --------------------- 스케일 유틸 (공식 MeanScaler 의미와 동일) --------------------- #
    def _mean_abs_scale(self, x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        """
        공식 MeanScaler와 같은 의미의 scale(평균 절댓값 기반)을 컨텍스트 구간에서 산출.
        Args:
            x: (B, L, C) - 컨텍스트 구간
        Return:
            scale: (B, C)  (eps 하한 보정)
        """
        # 관측마스크가 없으니 전부 1로 가정
        observed = torch.ones_like(x)
        # MeanScaler는 (scaled, scale) 반환이므로 두 번째를 받음
        _, scale = self.scaler(x, observed)
        scale = torch.nan_to_num(scale, nan=1.0, posinf=1e6, neginf=1.0).clamp(min=eps, max=1e6)

        return scale

    # --------------------- 안정성 체크 --------------------- #
    @staticmethod
    def _assert_finite(name: str, t: torch.Tensor):
        if not torch.isfinite(t).all():
            bad = t[~torch.isfinite(t)]
            raise ValueError(f"[NaN/Inf] {name}: sample={bad.flatten()[0].item()}")

    def _parse_batch(
        self, batch: Union[Tuple[torch.Tensor, torch.Tensor], Dict[str, torch.Tensor]]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if isinstance(batch, dict):
            return batch["x"], batch["y"]
        return batch

    # --------------------- 학습 단계 (공식: ε-예측) --------------------- #
    def training_step(
        self,
        batch: Union[Tuple[torch.Tensor, torch.Tensor], Dict[str, torch.Tensor]],
        device: torch.device,
    ) -> torch.Tensor:
        """
        공식 TimeGrad 스타일 학습:
            - 무작위 예측시점 k, 무작위 확산스텝 t
            - 과거 컨텍스트에서 scale 산출 (평균 절댓값 기반)
            - 표준화된 타깃 y0_scaled = y0 / scale
            - ε-예측 손실 p_losses
        """
        x_hist, y_future = self._parse_batch(batch)  # x_hist: (B,T,C), y_future: (B,H,C)
        x_hist = x_hist.to(device=device, dtype=torch.float32)
        y_future = y_future.to(device=device, dtype=torch.float32)

        B, H, C = y_future.shape
        # 무작위 예측시점
        k = torch.randint(low=0, high=H, size=(B,), device=device)
        y0 = y_future[torch.arange(B, device=device), k, :]  # (B,C)

        # 컨텍스트 길이만큼만 사용해 scale 산출 (공식 MeanScaler와 동일 의미)
        ctx_len = min(self.context_length, x_hist.shape[1])
        scale = self._mean_abs_scale(x_hist[:, -ctx_len:, :])  # (B,C)

        # 수치 체크
        self._assert_finite("x_hist", x_hist)
        self._assert_finite("y_future", y_future)
        self._assert_finite("scale", scale)

        # 표준화(평균 제거 없이 scale만 나눔)
        y0_scaled = y0 / scale
        y0_scaled = torch.nan_to_num(y0_scaled, nan=0.0, posinf=self.clip_std, neginf=-self.clip_std)
        self._assert_finite("y0_scaled", y0_scaled)

        # 컨텍스트 인코딩
        cond = self.ctx_enc(x_hist)  # (B,d_ctx)
        self._assert_finite("cond", cond)

        # 무작위 확산 스텝
        t = torch.randint(low=0, high=self.diffusion.num_timesteps, size=(B,), device=device, dtype=torch.long)

        # ε-예측 손실
        loss = self.diffusion.p_losses(
            x_start=y0_scaled.unsqueeze(1),  # (B,1,C)
            cond=cond,
            t=t,
        )
        self._assert_finite("train_loss", loss)

        return loss

    def validation_step(
        self,
        batch: Union[Tuple[torch.Tensor, torch.Tensor], Dict[str, torch.Tensor]],
        device: torch.device,
        val_loss_type: str = "epsilon",
    ) -> torch.Tensor:
        """
        검증도 학습과 동일한 ε-예측 손실 or 추론 경로
        """
        self.eval()
        with torch.no_grad():
            # ε-예측 손실(diffusion이 예측한 노이즈 vs. 실제 노이즈의 MSE)
            if val_loss_type == "epsilon":
                return self.training_step(batch, device)

            # Prediction error
            else:
                x, y = self._parse_batch(batch)
                x = x.to(device=device, dtype=torch.float32)
                y = y.to(device=device, dtype=torch.float32)
                y_hat = self.forward(x)

                return F.mse_loss(y_hat, y)

    # --------------------- 추론 (공식: p_sample_loop + scale 복원) --------------------- #
    def forward(self, x: Union[torch.Tensor, Dict[str, torch.Tensor]]) -> torch.Tensor:
        """
        Args:
            x: (B, T, C)
        Returns:
            (B, H, C)
        """
        self.eval()
        if isinstance(x, dict):
            x = x["x"]
        B, T, C = x.shape
        x_hist = x.float()

        # diffusion 버퍼/디바이스 정합성 보장(실사용 환경에선 동일일 가능성이 높음)
        if hasattr(self.diffusion, "to"):
            self.diffusion.to(x_hist.device)

        # 컨텍스트 기반 고정 scale 산출
        ctx_len = min(self.context_length, x_hist.shape[1])
        scale0 = self._mean_abs_scale(x_hist[:, -ctx_len:, :])  # (B,C)
        scale0 = torch.nan_to_num(scale0, nan=1.0, posinf=1e6, neginf=1.0).clamp(1e-5, 1e6)

        outs = []
        with torch.no_grad():
            for _ in range(self.output_window):
                cond = self.ctx_enc(x_hist)  # (B,d_ctx)

                # 표준공간에서 1-step 샘플
                sample = self.diffusion.p_sample_loop(
                    shape=(B, 1, self.channels),
                    cond=cond,
                )  # (B,1,C)
                sample = torch.nan_to_num(sample, nan=0.0, posinf=1e6, neginf=-1e6)
                sample = sample.clamp(-self.clip_std, self.clip_std)

                # 복원 (평균 추가 없음: 공식 MeanScaler 의미)
                y_k = sample.squeeze(1) * scale0  # (B,C)
                y_k = torch.nan_to_num(y_k, nan=0.0, posinf=1e6, neginf=-1e6)
                # 복원 후 과도값 가드 (scale0 기준)
                y_k = torch.max(torch.min(y_k, self.clip_std * scale0), -self.clip_std * scale0)

                outs.append(y_k.unsqueeze(1))
                x_hist = torch.cat([x_hist, y_k.unsqueeze(1)], dim=1)

        return torch.cat(outs, dim=1)  # (B,H,C)
