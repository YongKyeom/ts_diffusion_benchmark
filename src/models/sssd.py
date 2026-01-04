# src/models/sssd.py
import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .base_model import BaseModel
from .sssd_official.s4model import S4 as OfficialBackbone
from .timegrad_official.gaussian_diffusion import GaussianDiffusion  # as-is 사용


# =========================
# 유틸: 안정성 체크
# =========================
def _assert_finite(name: str, x: Tensor):
    if not torch.isfinite(x).all():
        bad = x[~torch.isfinite(x)]
        raise ValueError(f"[NaN/Inf] {name}: sample={bad.flatten()[0].item()}")


# =========================
# 공식 SSSD식 조건부 입력을 받는 S4 래퍼(denoiser)
#   - 입력 x_noisy: (B, C, L)
#   - cond: (B, 2C, L)  = cat([ (x ⊙ mask), mask ], dim=1)   # 공식 로직
#   - 출력: (B, C, L)   = 예측 노이즈(ε_θ)
# =========================
class _S4DenoiserAdapter(nn.Module):
    def __init__(
        self,
        in_channels: int,  # C (피처 수)
        d_model: Optional[int] = None,  # S4 hidden width H
        d_state: int = 64,
        l_max: int = 1,  # 처리 길이(L = T+P)
        channels: int = 1,
        dropout: float = 0.0,
        bidirectional: bool = False,
        cond_channels: Optional[int] = None,  # 기본 2C (x⊙mask, mask)
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.h = in_channels if d_model is None else d_model
        self.cond_channels = (2 * in_channels) if cond_channels is None else cond_channels

        # (C->H) / (H->C) 채널 정합
        self.in_proj = nn.Identity() if self.in_channels == self.h else nn.Conv1d(self.in_channels, self.h, kernel_size=1)
        self.out_proj = nn.Identity() if self.in_channels == self.h else nn.Conv1d(self.h, self.in_channels, kernel_size=1)

        # cond: (B, 2C, L) -> (B, H, L) 로 투영하여 x에 더함
        self.cond_proj = nn.Conv1d(self.cond_channels, self.h, kernel_size=1, bias=True)

        # 공식 S4 백본
        self.backbone = OfficialBackbone(
            d_model=self.h,
            d_state=d_state,
            l_max=l_max,
            channels=channels,
            bidirectional=bidirectional,
            dropout=dropout,
            transposed=True,  # (B, H, L)
        )

    def forward(self, x_noisy: Tensor, t: Tensor, cond: Optional[Tensor] = None) -> Tensor:
        """
        x_noisy : (B, C, L)
        t       : (B,) 확산 스텝(여기선 사용하지 않지만 시그니처 일치)
        cond    : (B, 2C, L) = cat([x⊙mask, mask], dim=1)
        return  : (B, C, L)  = 예측 노이즈 ε_θ
        """
        x_h = self.in_proj(x_noisy)  # (B,H,L)

        if cond is not None:
            cond = cond.to(x_h.dtype).to(x_h.device)  # (B,2C,L)
            cond_h = self.cond_proj(cond)  # (B,H,L)
            x_h = x_h + cond_h

        y_h, _ = self.backbone(x_h)  # (B, H, L)
        y = self.out_proj(y_h)  # (B, C, L)
        return y


# =========================
# SSSD 본체 (BaseModel 래핑)
#   - 입력:  dict 배치(SSSD는 마스크/스케일 등 부가정보를 사용)
#   - 출력:  (B, P, C)
#   - 학습:  예측구간(P)만 노이즈/손실, cond=[x⊙mask, mask]
# =========================
class S4Model(BaseModel):
    """
    SSSD(S4 기반 확산) 예측 모델 래퍼
      - 공식 로직: cond에 (x⊙mask, mask) 넣고,
                   결측구간(여기선 마지막 P)만 확산/손실
    """

    # DataLoader가 dict 배치를 돌려주도록 신호
    requires_batch_dict = True

    def __init__(
        self,
        date_nm: str,
        target_nm: str,
        feature_nms: List[str],
        freq: Optional[str] = None,
        input_window: int = 336,
        output_window: int = 96,
        # ---- S4 / 모델 폭 ----
        d_model: int = 64,
        d_hidden: int = 256,  # (공식 하이퍼: 사용 X, 보관만)
        residual_hidden: Optional[int] = 64,  # S4 내부 상태 차원
        dilation_cycle_length: int = 2,  # (미사용 placeholder)
        # ---- diffusion 설정 ----
        timesteps: int = 1000,
        objective: str = "pred_eps",  # ε복원(표준 DDPM)
        # ---- 학습 공통 ----
        epochs: int = 100,
        batch_size: int = 32,
        lr: float = 1e-3,
        device: Optional[str] = None,
        seed: int = 2025,
        logger: Optional[logging.Logger] = None,
        # ---- 정규화 옵션 ----
        use_norm: bool = True,
        eps: float = 1e-5,
        clip_std: Optional[float] = None,
        dropout: float = 0.0,
        **kwargs: Any,
    ) -> None:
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

        # 하이퍼 저장
        self.channels = len(self.feature_nms)
        self.d_model = d_model
        self.d_hidden = d_hidden
        self.residual_hidden = residual_hidden
        self.dilation_cycle_length = dilation_cycle_length
        self.timesteps = timesteps
        self.objective = objective
        self.use_norm = use_norm
        self.eps_small = eps
        self.clip_std = clip_std
        self.dropout = dropout

        # 길이
        self.Tc = self.input_window
        self.P = self.output_window
        self.L = self.Tc + self.P  # SSSD는 전체 길이(L=T+P) 관점에서 cond/연산

        self._build_model(**kwargs)

    # -------------------------
    # 내부: 배치 파서
    # -------------------------
    def _parse_batch(self, batch: Union[Tuple[Tensor, Tensor], Dict[str, Tensor]]) -> Tuple[Tensor, Tensor, Dict[str, Tensor]]:
        extras: Dict[str, Tensor] = {}
        if isinstance(batch, dict):
            x = batch["x"]  # (B, T, C)
            y = batch["y"]  # (B, P, C)
            for k in ("x_mark", "y_mark", "observed_mask", "scale"):
                if k in batch:
                    extras[k] = batch[k]
        else:
            x, y = batch
        return x, y, extras

    # -------------------------
    # cond 구성 유틸: 공식식 cat([x⊙mask, mask], dim=channel)
    #   x_full:   (B, L, C)
    #   m_full:   (B, L, C)   (관측=1, 결측=0)  ← 여기선 [1...1, 0...0]
    # return cond:(B, 2C, L)
    # -------------------------
    def _build_cond(self, x_full: Tensor, m_full: Tensor) -> Tensor:
        xcm = (x_full * m_full).permute(0, 2, 1).contiguous()  # (B, C, L)
        m_ch = m_full.permute(0, 2, 1).contiguous()  # (B, C, L)
        cond = torch.cat([xcm, m_ch], dim=1)  # (B, 2C, L)
        return cond

    # -------------------------
    # 모델 구성
    # -------------------------
    def _build_model(self, **kwargs: Any) -> None:
        # S4 기반 denoiser (공식 cond=2C 채널)
        self.epsilon_theta = _S4DenoiserAdapter(
            in_channels=self.channels,  # C
            d_model=self.d_model,  # H
            d_state=self.residual_hidden,  # S4 state
            l_max=self.L,  # L = T + P
            channels=1,
            dropout=self.dropout,
            bidirectional=False,
            cond_channels=2 * self.channels,  # [x⊙mask, mask]
        ).to(self.device)

        # GaussianDiffusion (변경 없이 그대로 사용)
        self.diffusion = GaussianDiffusion(
            denoise_fn=self.epsilon_theta,
            input_size=self.L,  # 전체 길이 기준
            diff_steps=self.timesteps,
            loss_type="l2",
            beta_schedule="linear",
            beta_end=0.1,
        ).to(self.device)

        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay=1e-5)

    # -------------------------
    # 정규화 도우미 (컨텍스트 기반)
    # -------------------------
    def _compute_scale(self, ctx: Tensor) -> Tuple[Tensor, Tensor]:
        """
        ctx: (B, T, C)
        return:
            - mu   : (B, 1, C)
            - sigma: (B, 1, C), clamp_min
        """
        mu = ctx.mean(dim=1, keepdim=True)
        sigma = ctx.std(dim=1, keepdim=True).clamp_min(self.eps_small)
        return mu, sigma

    # -------------------------
    # 학습 스텝 (공식 SSSD: 예측구간만 확산/손실)
    # -------------------------
    def training_step(self, batch: Union[Tuple[Tensor, Tensor], Dict[str, Tensor]], device: torch.device) -> Tensor:
        self.train()
        x, y, extras = self._parse_batch(batch)
        x = x.to(dtype=torch.float32, device=device)  # (B,T,C)
        y = y.to(dtype=torch.float32, device=device)  # (B,P,C)

        B, T, C = x.shape
        P, _ = self.P, self.L

        # --- 스케일 설정 (있으면 그걸 우선 사용) ---
        scale = extras.get("scale", None)
        if self.use_norm and scale is not None:
            sigma = torch.clamp(scale.to(device), min=self.eps_small)  # (B,1,C)
            mu = torch.zeros_like(sigma)  # (B,1,C) - 평균 0 가정
        elif self.use_norm:
            mu, sigma = self._compute_scale(x)  # (B,1,C)
        else:
            mu = torch.zeros((B, 1, C), device=device)
            sigma = torch.ones((B, 1, C), device=device)

        # --- full 시퀀스 구성 (관측 + 타깃) ---
        x_full = torch.cat([x, y], dim=1)  # (B, L, C) = (B, T+P, C)

        # --- 정규화 ---
        x_full_n = (x_full - mu) / sigma  # (B, L, C)

        # --- 마스크: 관측=1, 결측=0  => [1...1 (T개), 0...0 (P개)]
        m_ctx = torch.ones((B, T, C), device=device)
        m_tgt = torch.zeros((B, P, C), device=device)
        m_full = torch.cat([m_ctx, m_tgt], dim=1)  # (B, L, C)

        # --- cond = cat([x⊙mask, mask], ch) ---
        cond_full = self._build_cond(x_full_n, m_full)  # (B, 2C, L)

        # --- 예측구간(P)만 확산 ---
        x0_miss = x_full_n[:, T:, :]  # (B, P, C)
        x0_miss_ch = x0_miss.permute(0, 2, 1).contiguous()  # (B, C, P)

        # 타임스텝 (배치별 동일)
        t = torch.randint(0, self.diffusion.num_timesteps, (B,), device=device, dtype=torch.long)

        # 노이즈 샘플
        noise = torch.randn_like(x0_miss_ch)  # (B, C, P)

        # q_sample은 miss 부분(P)에만 적용
        x_noisy_miss = self.diffusion.q_sample(x_start=x0_miss_ch, t=t, noise=noise)  # (B, C, P)

        # full 입력(노이즈는 P만, T는 관측값 그대로)
        x_ctx_ch = x_full_n[:, :T, :].permute(0, 2, 1).contiguous()  # (B, C, T)
        x_noisy_full = torch.cat([x_ctx_ch, x_noisy_miss], dim=2)  # (B, C, L)

        # denoiser 예측 (full 길이로 출력되지만, 손실은 P만)
        eps_pred_full = self.epsilon_theta(x_noisy_full, t, cond=cond_full)  # (B, C, L)
        eps_pred_miss = eps_pred_full[:, :, -P:]  # (B, C, P)

        # 손실은 예측구간(P)만 (공식: 마스크 기반 손실)
        loss = F.mse_loss(eps_pred_miss, noise)

        _assert_finite("train_loss", loss.detach())
        return loss

    def validation_step(self, batch: Union[Tuple[Tensor, Tensor], Dict[str, Tensor]], device: torch.device) -> Tensor:
        self.eval()
        with torch.no_grad():
            return self.training_step(batch, device)

    # -------------------------
    # 추론(forward): (B,T,C) dict 배치를 받아 (B,P,C) 예측
    #   - 역과정 샘플링을 P 구간에만 적용(관측 구간은 그대로 고정)
    # -------------------------
    def forward(self, x_or_batch: Union[Tensor, Dict[str, Tensor]]) -> Tensor:
        """
        Args:
            x_or_batch: dict 배치(키: 'x', 'scale' 권장)
        Returns:
            (B, P, C)
        """
        self.eval()
        assert isinstance(x_or_batch, dict), "SSSD는 dict 배치가 필요합니다. (return_dict=True)"

        x_ctx = x_or_batch["x"].to(self.device).float()  # (B,T,C)
        scale = x_or_batch.get("scale", None)
        B, T, C = x_ctx.shape
        P, _ = self.P, self.L

        # --- 스케일 ---
        if self.use_norm and scale is not None:
            sigma = torch.clamp(scale.to(self.device).float(), min=self.eps_small)  # (B,1,C)
            mu = torch.zeros_like(sigma)
        elif self.use_norm:
            mu, sigma = self._compute_scale(x_ctx)
        else:
            mu = torch.zeros((B, 1, C), device=self.device)
            sigma = torch.ones((B, 1, C), device=self.device)

        # --- full 입력/마스크 ---
        zeros_tgt = torch.zeros((B, P, C), device=self.device)
        x_full = torch.cat([x_ctx, zeros_tgt], dim=1)  # (B, L, C)  (타깃 초기 0)
        x_full_n = (x_full - mu) / sigma  # (B, L, C)

        m_ctx = torch.ones((B, T, C), device=self.device)
        m_tgt = torch.zeros((B, P, C), device=self.device)
        m_full = torch.cat([m_ctx, m_tgt], dim=1)  # (B, L, C)

        cond_full = self._build_cond(x_full_n, m_full)  # (B, 2C, L)

        # --- 샘플 초기값: 관측은 고정, 타깃은 가우시안 노이즈 ---
        x_ctx_ch = x_full_n[:, :T, :].permute(0, 2, 1).contiguous()  # (B, C, T)
        x_miss_ch = torch.randn((B, C, P), device=self.device)  # (B, C, P)
        x_curr = torch.cat([x_ctx_ch, x_miss_ch], dim=2)  # (B, C, L)

        # --- 역과정 루프: P 구간만 업데이트 ---
        with torch.no_grad():
            for i in reversed(range(0, self.diffusion.num_timesteps)):
                t_i = torch.full((B,), i, device=self.device, dtype=torch.long)
                model_mean, _, model_log_var = self.diffusion.p_mean_variance(
                    x=x_curr, cond=cond_full, t=t_i, clip_denoised=False
                )  # (B, C, L) each

                noise = torch.randn_like(x_miss_ch) if i > 0 else torch.zeros_like(x_miss_ch)
                # 관측 구간은 그대로 두고, 타깃(P)만 업데이트
                mean_miss = model_mean[:, :, -P:]  # (B,C,P)
                std_miss = (0.5 * model_log_var[:, :, -P:]).exp()  # (B,C,P)
                x_miss_ch = mean_miss + std_miss * noise  # (B,C,P)
                x_curr = torch.cat([x_ctx_ch, x_miss_ch], dim=2)  # (B,C,L)

        # 최종 복원
        x_hat_full = x_curr  # (B,C,L)
        y_hat_n = x_hat_full[:, :, -P:].permute(0, 2, 1).contiguous()  # (B,P,C)

        # 역정규화
        if self.use_norm:
            y_hat = y_hat_n * sigma + mu
        else:
            y_hat = y_hat_n

        if self.clip_std is not None:
            y_hat = torch.clamp(y_hat, -self.clip_std, self.clip_std)

        return y_hat
