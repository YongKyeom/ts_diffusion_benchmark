import logging
from typing import Any, Union

from .dlinear import DLinearModel
from .itransformer import ITransformerModel
from .nlinear import NLinearModel
from .patchtst import PatchTSTModel
from .sssd import S4Model
from .timegrad import TimeGradModel
from .tsmixer import TSMixerModel


def get_model(
    name: str,
    date_nm: str,
    target_nm: str,
    feature_nms: list[str],
    freq: Any = None,
    seed: int = 2025,
    logger: logging.Logger = None,
    **kwargs: Any,
) -> Union[
    NLinearModel,
    DLinearModel,
    PatchTSTModel,
    ITransformerModel,
    TSMixerModel,
    TimeGradModel,
    S4Model,
]:
    """
    문자열 name에 해당하는 모델 클래스를 반환

    Args:
        name: 모델 클래스 이름
        date_nm: 날짜 컬럼명
        target_nm: 예측 대상 컬럼명
        feature_nms: 내생 변수 리스트
        freq: time feature 주기
        kwargs: 각 모델별 추가 파라미터

    Returns:
        Union[NLinearModel, PatchTSTModel, ITransformerModel, ...]: 초기화된 모델 인스턴스
    """
    logger = logger or logging.getLogger(__name__)

    name_map = {
        "NLinear": NLinearModel,
        "DLinear": DLinearModel,
        "PatchTST": PatchTSTModel,
        "ITransformer": ITransformerModel,
        "TSMixer": TSMixerModel,
        "TimeGrad": TimeGradModel,
        "SSSD": S4Model,
    }
    if name not in name_map:
        raise ValueError(f"Unknown model: {name}")

    model_cls = name_map[name]
    model = model_cls(
        date_nm=date_nm,
        target_nm=target_nm,
        feature_nms=feature_nms,
        freq=freq,
        seed=seed,
        logger=logger,
        device="mps",
        **kwargs,
    )

    # dataloader format
    if name in {"TimeGrad", "SSSD"}:
        model.requires_batch_dict = True
    else:
        model.requires_batch_dict = False

    return model
