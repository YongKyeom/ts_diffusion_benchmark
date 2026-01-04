# 시계열 예측 모델 비교 벤치마크 (Linear · Transformer · Diffusion)

동일한 Wrapper 파이프라인으로 전통적인 시계열 모델과 Diffusion 기반 모델을 **공정하게 비교**하기 위한 프로젝트입니다. 데이터 로딩 → 학습 → 평가 → 결과 저장까지 하나의 흐름으로 묶어 실험 재현성과 관리 편의성을 높였습니다.

## 주요 기능

- 공통 `TrainRunner`로 실험 절차 표준화
- Linear / Transformer / Diffusion 모델을 동일 프로토콜로 비교
- 단변량/다변량 실험을 같은 구조로 수행
- Hyperopt 기반 하이퍼파라미터 탐색 옵션 제공
- 결과(지표/가중치/로그) 자동 저장

## 지원 모델

- Linear: `NLinear`, `DLinear`
- Transformer: `PatchTST`, `ITransformer`
- MLP Mixer: `TSMixer`
- Diffusion: `TimeGrad`, `SSSD`

## 데이터셋

- 기본 데이터: `dataset/*.csv` (ETT, traffic, electricity 등)
- 컬럼 구성: 날짜 컬럼(`date`) + 타깃(`OT`) + 기타 변수
- 타깃/주기는 `config/settings_*.yaml`에서 설정

## 환경 설정

```bash
pip install -r requirements.txt
```

## 실행 방법

```bash
python src/train.py
```

모델/데이터 변경은 `src/train.py` 상단 상수를 수정합니다.

```python
DATASET_NM = "ETTh1"
MODEL_NM = "SSSD"
```

모델별 세부 파라미터는 `config/settings_ETTh1.yaml`에서 관리합니다.

## 결과물

- 평가 지표: `result/*__prediction_metric.csv`
- 모델 가중치: `result/model/*__model.pth`
- 로그 파일: `logs/*.log`

## 프로젝트 구조

- `src/train.py`: 공통 실험 Wrapper (`TrainRunner`)
- `src/models/`: 모델 구현 및 팩토리
- `src/data/`: DataLoader 및 시계열 윈도우 생성
- `src/utils/`: 시드 고정, 평가 지표, 로깅 유틸
- `config/`: 실험 설정 파일
- `dataset/`: CSV 데이터셋

## 설계 의도

- 모델군 간 **공정 비교**를 위해 동일한 입력/평가 구조 사용
- Diffusion 계열과 기존 모델을 하나의 루프로 묶어 **대조 실험** 가능
- 결과 파일명을 모델/변량 기준으로 통일해 **실험 관리 자동화**

## 모듈 아키텍처

```mermaid
flowchart TD
  CFG["Config (config/settings_*.yaml)"] --> TR["TrainRunner (src/train.py)"]
  DATA["Dataset CSV (dataset/*.csv)"] --> DR["DataReader / Dataloader (src/data)"]
  DR --> TR

  TR --> MF["Model Factory (src/models/model_factory.py)"]
  MF --> MDS["Models (Linear/Transformer/Diffusion)"]
  MDS --> BM["BaseModel Train/Eval (src/models/base_model.py)"]

  BM --> MET["Metrics (src/utils/metric.py)"]
  BM --> LOG["Logger (src/utils/logger.py)"]
  MET --> OUT["Result CSV (result/)"]
  LOG --> OUT
  BM --> OUT
```
