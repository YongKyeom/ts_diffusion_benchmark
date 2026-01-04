import copy
import datetime
import logging
import os
import sys
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union, overload

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from hyperopt import STATUS_OK, Trials, fmin, space_eval, tpe
from hyperopt.early_stop import no_progress_loss
from torch import Tensor
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader as TorchDataLoader

current_path = os.path.dirname(__file__)
sys.path.append(os.path.join(current_path, "../.."))

from utils.metric import compute_metrics


def _time_feature_count(freq: Optional[str]) -> int:
    """
    Return number of additional time features to generate based on frequency.

    Args:
        freq: Frequency string (e.g. 'D', 'H', 'T' for day/hour/minute) or None.

    Returns:
        Number of sine/cosine or calendar-based time features to append.
    """
    if not freq:
        return 0
    f = freq.upper()
    count = 0
    if f.startswith(("D", "W", "M")):
        count += 3  # weekday, day-of-month, month
    elif f.startswith(("H", "T")):
        count += 2  # hour, minute
    count += 2  # sin_month, cos_month by default
    return count


def _to_tensor(x: Union[np.ndarray, Tensor], device: torch.device) -> Tensor:
    """
    Convert numpy array or torch.Tensor to a float32 tensor on the given device.
    """
    if not isinstance(x, torch.Tensor):
        x = torch.tensor(x, dtype=torch.float32)
    return x.to(device)


def _move_to_device(obj: Any, device: torch.device) -> Any:
    """
    Recursively move tensors in nested structures (dict/list/tuple) to device.
    Keeps original dtype (int/long 등 손대지 않음).
    """
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        t = [_move_to_device(v, device) for v in obj]
        return type(obj)(t)  # same container type
    return obj


class BaseModel(nn.Module, ABC):
    """
    Base class for time-series forecasting models.

    Provides generic functionality:
        - Combines observed features and time features if frequency is provided.
        - Generates sliding-window tensors for input X and target Y.
        - Supports hyperparameter tuning (optional).
        - Implements a basic training loop with optional early stopping.
        - Evaluates model performance over a DataLoader, computing MSE/MAE/MAPE.

    Subclasses must implement `_build_model()` to construct the model layers
    and set `self.optimizer`, as well as `forward()` to define the
    forward pass producing `(batch, pred_len, channels)` outputs.

    Args:
        date_nm: Name of the date column in DataFrame.
        target_nm: Name of the target column.
        feature_nms: List of feature column names to use as input.
        freq: Optional frequency for generating time features (e.g. 'D', 'H').
        input_window: Length of input window (seq_len).
        output_window: Length of output window (pred_len).
        stride: Step size for moving the sliding windows.
        epochs: Number of training epochs.
        batch_size: Batch size for training and evaluation.
        lr: Learning rate for the optimizer.
        device: 'cpu' or 'cuda'. If None, will auto-detect.
        seed: Random seed for reproducibility.
        logger: Optional logger for progress messages.

    NOTE on tensor shapes:
        We standardize **inputs** as (B, T, C) and **outputs** as (B, P, C).
        If a subclass returns (B, C, P), `evaluate_metric()` will auto-transpose.
    """

    def __init__(
        self,
        date_nm: str,
        target_nm: str,
        feature_nms: List[str],
        freq: Optional[str] = None,
        input_window: int = 30,
        output_window: int = 8,
        stride: int = 1,
        epochs: int = 100,
        batch_size: int = 16,
        lr: float = 1e-3,
        device: Optional[str] = None,
        seed: int = 2025,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        super().__init__()
        self.date_nm = date_nm
        self.target_nm = target_nm
        self.feature_nms = feature_nms
        self.freq = freq
        self.input_window = input_window
        self.output_window = output_window
        self.stride = stride
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.device = (
            torch.device(device) if isinstance(device, str) else torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
        self.loss_fn: nn.Module = nn.MSELoss()
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.seed = seed
        self.logger = logger

    def training_step(self, batch: Tuple[Tensor, Tensor], device: torch.device) -> Tensor:
        """
        Compute and return the training loss for a single batch.

        Subclasses can override this to implement custom objectives (e.g., diffusion
        noise prediction / score matching). The default is MSE between model output
        and target.

        Args:
            batch: Tuple of (x, y) tensors or dict with keys {"x","y",...}.
            device: Torch device.

        Returns:
            A scalar tensor loss.
        """
        if isinstance(batch, dict):
            x, y = batch["x"], batch["y"]
        else:
            x, y = batch

        x = x.to(dtype=torch.float32, device=device)
        y = y.to(dtype=torch.float32, device=device)
        preds = self(x)
        return torch.nn.functional.mse_loss(preds, y)

    def validation_step(self, batch: Tuple[Tensor, Tensor], device: torch.device) -> Tensor:
        """
        Compute and return the validation/test loss for a single batch.

        Subclasses can override this to align with `training_step`. The default
        mirrors the training_step (MSE).
        """
        if isinstance(batch, dict):
            x, y = batch["x"], batch["y"]
        else:
            x, y = batch

        x = x.to(dtype=torch.float32, device=device)
        y = y.to(dtype=torch.float32, device=device)
        preds = self(x)
        return torch.nn.functional.mse_loss(preds, y)

    def _modify_para(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Convert hyperopt parameters to integer where appropriate.
        """
        for key, value in params.items():
            if key not in ["lr", "dropout", "expansion_factor", "prenorm", "activation"]:
                try:
                    params[key] = int(round(value))
                except Exception:
                    pass

        ## PatchTST
        if "patch_stride" in params.keys():
            if params["patch_stride"] == "same":
                params["patch_stride"] = params["patch_size"]
            else:
                params["patch_stride"] = max(1, params["patch_size"] // 2)

        ## PatchTST
        if "dropout" in params.keys():
            for key_candi in ["attn_dropout", "ffn_dropout", "residual_dropout", "head_dropout"]:
                if key_candi in params.keys():
                    params[key_candi] = max(float(params["dropout"] / 2), 0)

        ## Transformer-based
        if "d_ff_mul" in params.keys():
            params["d_ff"] = int(params["d_ff_mul"] * params["d_model"])
            del params["d_ff_mul"]

        ## Transformer-based
        if all(x in params.keys() for x in ["d_model", "n_heads"]):
            if params["d_model"] % params["n_heads"] != 0:
                # Refined: the smallest divisor
                for h in [2, 4, 8]:
                    if params["d_model"] % h == 0:
                        params["n_heads"] = h
                        break

        return params

    def fit(
        self,
        train_loader: TorchDataLoader,
        val_loader: Optional[TorchDataLoader] = None,
        patience: int = 30,
        is_early_stopping: bool = True,
        hyperopt_space: Optional[Dict[str, Any]] = None,
        max_evals: int = 100,
        opt_early_stop: int = 30,
        best_model_path: str = "./model_weight.pth",
    ) -> "BaseModel":
        """
        Train the model using data loaders.  Optionally perform hyperparameter tuning
        via hyperopt; after tuning, train the final model on the provided loaders.
        """
        start_time = datetime.datetime.now()

        # Hyper-parameter
        best_para: Dict[str, Any] = {}

        # Hyperparameter optimization (optional)
        if hyperopt_space:
            opt_start = datetime.datetime.now()
            trials = Trials()

            def objective(params: Dict[str, Any]) -> Dict[str, Any]:
                # Cast hyperopt parameters to int when needed
                params = self._modify_para(params)
                # Rebuild model with candidate hyperparameters
                self._build_model(output_window=self.output_window, **params)
                # Training
                self.train_model(
                    train_loader=train_loader,
                    val_loader=val_loader,
                    device=self.device,
                    epochs=self.epochs,
                    lr=self.lr,
                    patience=patience,
                    is_early_stopping=is_early_stopping,
                    best_model_path=None,
                    verbose=False,
                )
                # Validation loss
                if val_loader:
                    val_mse, _, _ = self.evaluate_metric(val_loader, self.device)
                    loss = val_mse
                else:
                    train_mse, _, _ = self.evaluate_metric(train_loader, self.device)
                    loss = train_mse
                return {"loss": loss, "status": STATUS_OK}

            best = fmin(
                fn=objective,
                space=hyperopt_space,
                algo=tpe.suggest,
                max_evals=max_evals,
                trials=trials,
                rstate=np.random.Generator(np.random.PCG64(self.seed)),
                early_stop_fn=no_progress_loss(opt_early_stop if is_early_stopping is True else max_evals),
            )
            best_para = space_eval(hyperopt_space, best)
            best_para = self._modify_para(best_para)
            if self.logger is not None:
                self.logger.info("Best parameter: %s", best_para)
                self.logger.info("Optimizing Hyper-parameter Elapsed time: %s", datetime.datetime.now() - opt_start)

        # Build final model with best hyperparameters (or defaults if none)
        self._build_model(**best_para)

        # Final training with provided loaders
        self.train_model(
            train_loader=train_loader,
            val_loader=val_loader,
            device=self.device,
            epochs=self.epochs,
            lr=self.lr,
            patience=patience,
            is_early_stopping=is_early_stopping,
            best_model_path=best_model_path,
        )
        self.logger.debug("Training Model Elapsed time: %s", datetime.datetime.now() - start_time)

        return self

    def train_model(
        self,
        train_loader: TorchDataLoader,
        val_loader: Optional[TorchDataLoader],
        device: torch.device,
        epochs: int = 100,
        lr: float = 1e-3,
        patience: int = 30,
        is_early_stopping: bool = True,
        best_model_path: Optional[str] = None,
        verbose: bool = True,
    ) -> None:
        """
        Train the model using DataLoader-based batches with optional custom loss.

        - 학습 루프: 배치를 있는 그대로 training_step에 전달 (tuple/dict 모두 지원)
        - 검증 루프: 배치 타입을 자동 인식해 (x,y) 튜플로 표준화하여 validation_step에 전달
          * dict 배치인 경우 {'x','y'}를 꺼내서 튜플로 전달
          * tuple/list 배치인 경우 (x,y) 사용
          * 그 외에는 배치를 그대로 validation_step에 전달 (모델이 오버라이드한 경우 대비)
        """
        optimizer = optim.Adam(
            self.parameters(),
            lr=lr,
            weight_decay=1e-5,
        )
        scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

        best_val_loss = float("inf")
        patience_counter = 0

        for epoch in range(epochs):
            # -----------------------
            # Train
            # -----------------------
            self.train()
            total_train_loss = 0.0
            for batch in train_loader:
                optimizer.zero_grad()
                loss = self.training_step(batch, device)  # dict/tuple 모두 허용
                loss.backward()
                optimizer.step()
                total_train_loss += loss.item()

            avg_train_loss = total_train_loss / max(1, len(train_loader))

            # -----------------------
            # Validate + Early Stop
            # -----------------------
            if val_loader:
                self.eval()
                total_val_loss = 0.0
                with torch.no_grad():
                    for batch in val_loader:
                        # 배치 표준화: (x,y) 형태가 필요한 기본 validation_step 호환
                        if isinstance(batch, dict) and ("x" in batch and "y" in batch):
                            bx, by = batch["x"], batch["y"]
                            val_loss = self.validation_step((bx, by), device)
                        elif isinstance(batch, (tuple, list)) and len(batch) >= 2:
                            val_loss = self.validation_step((batch[0], batch[1]), device)
                        else:
                            # 모델이 validation_step을 오버라이드해 dict를 직접 처리하는 경우
                            val_loss = self.validation_step(batch, device)

                        total_val_loss += float(val_loss.item())

                avg_val_loss = total_val_loss / max(1, len(val_loader))

                # LR scheduler
                scheduler.step(avg_val_loss)

                if (self.logger) and verbose:
                    self.logger.info(f"Epoch [{epoch+1}/{epochs}] Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")

                # Early stopping
                improved = avg_val_loss < best_val_loss
                if improved:
                    best_val_loss = avg_val_loss
                    patience_counter = 0
                    if best_model_path is not None:
                        torch.save(self.state_dict(), best_model_path)
                elif is_early_stopping:
                    patience_counter += 1
                    if patience_counter >= patience:
                        if (self.logger) and verbose:
                            self.logger.info("Early stopping triggered.")
                        break
            else:
                # Validation 없음: 마지막 에폭에 저장
                if (self.logger) and verbose:
                    self.logger.info(f"Epoch [{epoch+1}/{epochs}] Train Loss: {avg_train_loss:.4f}")
                if epoch + 1 == epochs and best_model_path is not None:
                    torch.save(self.state_dict(), best_model_path)

        # 가장 좋은 가중치 로드
        if best_model_path is not None and os.path.exists(best_model_path):
            self.load_state_dict(torch.load(best_model_path))

        return None

    def evaluate(self, x_array: np.ndarray, y_array: np.ndarray) -> float:
        """
        Compute validation loss on a batch of arrays.
        """
        self.eval()
        with torch.no_grad():
            pred = self.forward(_to_tensor(x_array, self.device))
            return self.loss_fn(pred, _to_tensor(y_array, self.device)).item()

    def evaluate_metric(
        self,
        pred_loader: TorchDataLoader,
        device: torch.device,
        sample_n: Optional[int] = None,
        model_name: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
    ) -> Tuple[float, float, float]:
        """
        Evaluate the model over a DataLoader, computing MSE, MAE, MAPE.

        - 배치 형태가 (x, y) 튜플이든, {"x":..., "y":...} 딕셔너리든 모두 지원
        - 모델 출력이 (B, T, C) 또는 (B, C, T) 여도 자동 정렬하여 마지막 self.output_window 길이만 사용
        - Diffusion 계열 등 확률모델은 sample_n > 0이면 동일 배치에서 평균 앙상블
        - requires_batch_dict = True 인 모델(TimeGrad/SSSD)은 dict 배치를 그대로 forward로 전달
        """

        def _unpack_batch(batch):
            """(x, y, batch_dict_or_none)를 반환."""
            if isinstance(batch, (tuple, list)):
                if len(batch) < 2:
                    raise ValueError("Batch tuple/list must contain at least (x, y).")
                return batch[0], batch[1], None
            elif isinstance(batch, dict):
                if "x" not in batch or "y" not in batch:
                    raise ValueError("Dict batch must contain keys 'x' and 'y'.")
                return batch["x"], batch["y"], batch
            else:
                raise ValueError(f"Unsupported batch type: {type(batch)}")

        def _to_output(t: Tensor, y_ref: Tensor) -> Tensor:
            """
            출력 텐서를 (B, T, C)로 정렬.
            - 보통은 이미 (B, T, C).
            - (B, C, T)면 transpose(1,2).
            - 그 외엔 가능한 한 y_ref의 channel 크기를 기준으로 추정.
            """
            if t.dim() != 3:
                return t  # 예외적으로 다른 모양이면 그대로 두되 아래에서 슬라이스 시도

            B, D1, D2 = t.shape
            C_ref = y_ref.shape[-1] if y_ref.dim() == 3 else None

            # (B, T, C)
            if C_ref is not None and D2 == C_ref:
                return t
            # (B, C, T)
            if C_ref is not None and D1 == C_ref:
                return t.transpose(1, 2)
            # T가 output_window와 같으면 그대로
            if D1 == self.output_window:
                return t
            # 마지막 수단: (B, C, T) 가정
            return t.transpose(1, 2)

        preds: List[np.ndarray] = []
        trues: List[np.ndarray] = []

        self.eval()
        with torch.no_grad():
            for batch in pred_loader:
                x, y, batch_dict = _unpack_batch(batch)

                # 장치 이동
                x = x.to(dtype=torch.float32, device=device)
                y = y.to(dtype=torch.float32, device=device)
                if batch_dict is not None:
                    batch_dict = _move_to_device(batch_dict, device)

                # 모델 입력 준비: dict 모델이면 dict, 아니면 x 텐서
                use_dict = bool(self.requires_batch_dict and isinstance(batch_dict, dict))
                input_to_model = batch_dict if use_dict else x

                # 추론 (샘플링 앙상블 옵션)
                if sample_n is None or sample_n <= 1:
                    outputs = self.forward(input_to_model)
                else:
                    outs = []
                    for i0 in range(sample_n):
                        torch.manual_seed(i0)
                        outs.append(self.forward(input_to_model))
                    outputs = torch.stack(outs, dim=0).mean(dim=0)

                # (B, T, C)로 정렬
                outputs = _to_output(outputs, y)
                y_ref = y

                # 시간축 마지막 output_window만 사용
                try:
                    pred_seg = outputs[:, -self.output_window :, :]
                except Exception:
                    if outputs.dim() == 3 and outputs.shape[1] == y_ref.shape[-1]:
                        pred_seg = outputs.transpose(1, 2)[:, -self.output_window :, :]
                    else:
                        raise

                true_seg = y_ref[:, -self.output_window :, :]

                preds.append(pred_seg.detach().cpu().numpy())
                trues.append(true_seg.detach().cpu().numpy())

        preds_concat = np.concatenate(preds, axis=0)
        trues_concat = np.concatenate(trues, axis=0)
        metrics = compute_metrics(trues_concat, preds_concat)

        if logger is not None:
            name = model_name or self.__class__.__name__
            logger.info(
                "[%s Score] MSE: %.4f, MAE: %.4f, MAPE: %.4f",
                name,
                metrics["mse"],
                metrics["mae"],
                metrics["mape"],
            )
        return metrics["mse"], metrics["mae"], metrics["mape"]

    @abstractmethod
    def _build_model(self, **kwargs: Any) -> None:
        """
        Define layers and set optimizer.

        This method must set up network layers and initialize the optimizer.
        """
        raise NotImplementedError

    @abstractmethod
    def forward(self, x: Any) -> torch.Tensor:
        """
        Forward pass.

        Inputs
        -------
        x :
            - Tensor of shape (B, T, C), or
            - Dict[str, Tensor] when `requires_batch_dict=True`

        Returns
        -------
        Tensor of shape (B, P, C)
        """
        raise NotImplementedError
