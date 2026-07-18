# PaliGemma 양자화 및 성능 검증

> **두 가지로 보기:** 정량 분석과 해석은
> [`docs/EXPERIMENT_REPORT.md`](docs/EXPERIMENT_REPORT.md), 그래프 dashboard와
> 선택적 모델 데모는 [`apps/`](apps/README.md)에서 확인할 수 있습니다.

PaliGemma의 구조를 PyTorch로 직접 구현한 학습용 코드와, Apple Silicon에서
재현 가능한 추론·양자화·평가 파이프라인을 함께 제공합니다. 기존의
`bitsandbytes` 폴백 방식은 양자화를 보장하지 않았기 때문에, 현재는
Hugging Face의 fused Metal weight-only quantization을 사용합니다.

## 핵심 설계

- `bf16`: 품질 기준선(reference)
- `metal8-mixed`(권장): 품질 보존형 8-bit 운영 프로필
- `metal4-mixed`: 메모리 절감을 우선한 공격적 4-bit 프로필
- `AWMP-4`: 캘리브레이션 활성값으로 민감 decoder 모듈을 BF16 보존하는 4-bit 연구 프로필
- `metal4-all`: `lm_head`를 제외한 전체 `Linear`를 4-bit로 양자화

권장안은 시각 특징 손상을 줄이기 위해 `vision_tower`,
`multi_modal_projector`, `lm_head`를 BF16으로 유지합니다. 기본 group size는
64이며, BF16 기준선과 동일한 이미지·프롬프트로 top-1 일치, logit cosine,
KL divergence, 생성문 유사도, 저장 메모리, 처리량을 비교합니다.

> `google/paligemma-3b-pt-224`는 추가 파인튜닝용입니다. 바로 이미지 질의
> 성능을 확인할 때는 기본값인 `google/paligemma-3b-mix-224`를 사용합니다.

## 설치

```bash
brew install python@3.11
/opt/homebrew/bin/python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install --no-deps -e .
```

PaliGemma는 gated model입니다. Hugging Face의 모델 페이지에서 Gemma
이용약관에 동의한 다음 인증합니다.

```bash
.venv/bin/hf auth login
.venv/bin/paligemma-download
```

직접 Hub에서 스트리밍 로드할 경우 다운로드 명령은 생략할 수 있습니다.

## 추론

일반 macOS Terminal에서 실행합니다.

```bash
./scripts/run_inference.sh
```

또는 옵션을 직접 지정합니다.

```bash
.venv/bin/paligemma-infer \
  --model artifacts/models/paligemma-3b-mix-224 \
  --image data/samples/sample.jpg \
  --prompt "caption en" \
  --precision metal8-mixed \
  --json-output artifacts/results/latest_inference.json
```

## BF16 대비 양자화 평가

```bash
.venv/bin/paligemma-evaluate \
  --model artifacts/models/paligemma-3b-mix-224 \
  --candidate metal8-mixed \
  --group-size 64 \
  --output artifacts/results/quantization_comparison.json
```

품질 gate는 다음과 같습니다.

- next-token top-1 일치
- logit cosine similarity ≥ 0.99
- KL divergence ≤ 0.05
- 생성문 문자 유사도 ≥ 0.90

단일 샘플 결과는 기능 검증용입니다. 현재 연구 결과는 COCO 30장을 8장
calibration과 22장 holdout으로 분리해 측정했으며, 대외 성능 수치로 확장할
때는 VQA accuracy와 공식 CIDEr/SPICE를 추가해야 합니다.

Apple M5 16GB, COCO holdout 22장 실측에서 INT8 mixed는 BF16 대비 tensor
저장량을 31.78% 줄이면서 생성 완전일치 95.45%, cosine 0.99904로 품질 gate를
통과했습니다. 제안한 AWMP-4는 저장량을 41.23% 줄였고 균일 INT4 대비 생성
완전일치를 36.36%에서 45.45%로, 문자 유사도를 0.8127에서 0.8827로 높였으나
운영 gate에는 미달했습니다. 따라서 INT8은 메모리 제약용, BF16은 latency
우선용, AWMP-4는 강한 메모리 제약의 연구 후보로 구분합니다. 상세 결과는
`docs/EXPERIMENT_REPORT.md`에 기록했습니다.

## AWMP-4 논문형 실험 재현

```bash
.venv/bin/python scripts/prepare_coco_subset.py \
  --count 30 --calibration-count 8 --output-dir data/benchmarks/coco30

.venv/bin/paligemma-calibrate \
  --model artifacts/models/paligemma-3b-mix-224 \
  --manifest data/benchmarks/coco30/calibration_manifest.json \
  --device mps --group-size 64 --preserve-fraction 0.15 \
  --output artifacts/calibration/awmp_profile.json

.venv/bin/paligemma-benchmark \
  --model artifacts/models/paligemma-3b-mix-224 \
  --manifest data/benchmarks/coco30/evaluation_manifest.json \
  --awmp-profile artifacts/calibration/awmp_profile.json \
  --device mps --group-size 64 --max-new-tokens 32
```

## 공개 경량 VLM 비교와 그래프

동일 COCO holdout에서 SmolVLM2 2.2B와 Qwen2.5-VL 3B를 비교할 수 있습니다.

```bash
.venv/bin/python scripts/download_comparison_models.py

.venv/bin/paligemma-compare-models \
  --config configs/model_comparison.json \
  --manifest data/benchmarks/coco30/evaluation_manifest.json \
  --device mps --max-new-tokens 32 \
  --output artifacts/results/compact_vlm_comparison.json

MPLBACKEND=Agg .venv/bin/python scripts/plot_research_results.py \
  --quant-results artifacts/results/coco22_paper_benchmark.json \
  --model-results artifacts/results/compact_vlm_comparison.json \
  --output-dir docs/figures
```

현재 22장 실측에서는 Qwen2.5-VL이 token-F1 0.6284로 가장 높았지만 저장량은
6.994GiB였습니다. AWMP-4는 token-F1 0.5863, 저장량 3.200GiB로 더 작은
메모리–품질 Pareto 후보였고, INT8 mixed는 BF16 출력 충실도 기준 운영안입니다.

## 프로젝트 구조

```text
Paligemma/
├── src/paligemma/
│   ├── runtime.py          # 검증된 BF16/Metal 추론 runtime
│   ├── evaluation.py       # 품질·메모리·속도 비교
│   ├── sensitivity.py      # AWMP-4 활성값 민감도 calibration
│   ├── benchmark.py        # 다중 이미지 논문형 비교 실험
│   ├── model_comparison.py # 외부 경량 VLM 공통 benchmark
│   ├── download.py         # 체크포인트 다운로드
│   └── custom/             # 직접 구현한 PaliGemma/SigLIP 코드
├── configs/                # 양자화 정책과 quality gate
├── data/
│   ├── samples/            # smoke-test 입력
│   └── benchmarks/         # calibration/evaluation 분리 데이터
├── artifacts/
│   ├── models/             # 대용량 가중치(git 제외)
│   └── results/            # 재현 가능한 실험 JSON
├── scripts/                # 실행 자동화
├── notebooks/              # 과거 실험/탐색용 notebook
├── tests/                  # 단위·정책 검증
├── apps/
│   ├── api/                # 결과 API + lazy-loaded PaliGemma backend
│   └── web/                # 연구 dashboard + 이미지 caption frontend
├── integrations/
│   └── project-web         # 초기 웹 프로토타입 원본 submodule
└── docs/
    ├── figures/            # 재생성 가능한 PNG/PDF 연구 그래프
    └── ...                 # 보고서와 작무역량기술서
```

`src/paligemma/custom/`은 구조를 직접 구현한 연구·학습 코드이고,
`src/paligemma/runtime.py`는 양자화 성능 비교 시 구현 오차가 섞이지 않도록
공식 Transformers 구현을 oracle로 사용하는 실행 코드입니다.

각 파일의 책임은 [`docs/FILE_GUIDE.md`](docs/FILE_GUIDE.md)에 표로 정리했습니다.

## 보고서 dashboard 실행

웹 서버는 저장된 실험 JSON과 그래프만 읽기 때문에 모델을 로드하지 않습니다.
이미지 캡션 버튼을 눌렀을 때만 PaliGemma가 최초 1회 lazy-load됩니다.

```bash
.venv/bin/pip install -r apps/api/requirements.txt
./apps/api/run.sh
```

브라우저에서 <http://localhost:8000>을 열면 연구 결과와 그래프를 볼 수 있고,
<http://localhost:8000/docs>에서 backend API 명세를 확인할 수 있습니다.

## 알려진 실행 환경 주의사항

Codex의 macOS sandbox 안에서는 PyTorch가 MPS를 숨겨 `is_available=False`로
보고할 수 있습니다. 이 경우 코드 결함이 아니므로 Metal 실험은 일반 Terminal에서
실행해야 합니다. CPU에서는 BF16 기준선 기능 확인만 지원합니다.
