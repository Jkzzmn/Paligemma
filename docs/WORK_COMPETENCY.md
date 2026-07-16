# PaliGemma 경량화 프로젝트 작무역량기술서 초안

## 1. 프로젝트 개요

3B 규모 Vision-Language Model인 PaliGemma의 핵심 구조를 PyTorch로 직접
구현하고, Apple Silicon 16GB 환경에서 모델을 안정적으로 구동하기 위한
성능 보존형 양자화 및 정량 검증 파이프라인을 구축했다. 단순히 모델이
로드되는 수준이 아니라, BF16 원본과 양자화 모델을 동일 조건에서 비교해
품질 저하와 자원 절감 효과를 수치로 판단할 수 있도록 하는 것을 목표로 했다.

## 2. 담당 업무 및 기여

### 모델 구조 직접 구현

- SigLIP vision encoder와 Gemma decoder를 분석해 patch embedding, multi-head
  attention, GQA, RoPE, gated MLP, RMSNorm, KV cache를 PyTorch로 구현했다.
- 이미지 토큰과 텍스트 임베딩을 결합하는 multimodal projector 및 merge
  로직을 구현해 VLM의 end-to-end 데이터 흐름을 구성했다.
- safetensors shard를 직접 읽는 로딩 경로를 구현하며 Hugging Face 체크포인트
  구조와 로컬 모듈 간 weight mapping 문제를 분석했다.

### 비표준 하드웨어 문제 진단

- CUDA 중심인 bitsandbytes가 Apple Silicon에서 실제 INT8/INT4 실행을
  보장하지 않으며, 기존 코드는 실패 시 BF16으로 폴백해도 성공처럼 보일 수
  있음을 규명했다.
- 기존 `inference.py`에 CLI와 생성 루프가 없고 실행 스크립트의 인자가
  연결되지 않는 문제, 다운로드 경로의 `Document/Documents` 오타를 발견해
  실행 경로를 재구성했다.
- 샌드박스 환경에서 MPS가 false negative로 감지될 수 있는 실행 환경 문제와
  모델 코드 문제를 분리하고, 일반 Terminal 검증 절차를 문서화했다.

### 성능 보존형 혼합 정밀도 양자화 설계

- Apple Metal fused kernel 기반 weight-only quantization을 적용해 CPU 왕복과
  매 forward 시점의 전체 dequantization을 피했다.
- 언어 decoder의 대형 Linear layer만 INT8/INT4로 변환하고, 시각 인코더,
  multimodal projector, 출력 head는 BF16으로 유지하는 selective mixed
  precision 전략을 설계했다.
- INT8 mixed, INT4 mixed, INT4 all을 같은 인터페이스로 비교할 수 있게 해
  품질과 메모리 사이의 Pareto point를 선택할 수 있도록 했다.

### 활성값 기반 AWMP-4 제안 및 구현

- 균일 INT4가 모듈별 민감도 차이를 무시한다는 문제를 정의하고,
  `AWMP-4(Activation-Weighted Module Preservation)`를 프로젝트 고유 개선안으로
  설계했다.
- 캘리브레이션 이미지에서 126개 decoder Linear의 입력 `E[x²]`를 hook으로
  수집하고, 실제 Metal group-wise INT4를 모사한 weight 복원 오차와 결합해
  모듈별 정규화 민감도를 계산했다.
- 파라미터 예산 15% 안에서 민감도가 높은 42개 모듈을 BF16으로 자동 승격하고,
  나머지만 INT4로 변환하는 데이터 기반 혼합 정밀도 정책을 구현했다.
- 캘리브레이션 8장과 평가 22장을 완전히 분리해, 평가 데이터에 맞춘 모듈
  선택으로 결과가 부풀려지지 않도록 실험을 통제했다.

### 재현 가능한 평가 체계 구축

- BF16을 reference oracle로 두고 양자화 모델과 동일 입력을 비교하는 자동화
  평가기를 구현했다.
- 모델 저장 메모리, 로딩 시간, tokens/s뿐 아니라 next-token top-1 agreement,
  logit cosine similarity, KL divergence, 생성문 유사도를 JSON으로 기록한다.
- `top1=true`, `cosine>=0.99`, `KL<=0.05`, `text similarity>=0.90`의 품질
  gate를 정의해 “정상 출력”이라는 주관적 판단을 정량 기준으로 전환했다.
- COCO 30장 수집·manifest 생성을 자동화하고, BF16/INT8/INT4/AWMP-4를 22장
  동일 조건에서 순차 실행하는 논문형 벤치마크를 추가했다. 각 이미지별 원문,
  분포 지표, 사람 캡션 token-F1/ROUGE-L, 처리량을 JSON으로 남겼다.
- 자체 모델 안의 양자화 비교에 그치지 않고 SmolVLM2 2.2B와 Qwen2.5-VL 3B를
  같은 Apple M5·COCO holdout 조건에서 실행하는 cross-model 평가기를 구현했다.
  모델별 chat template 차이를 흡수하고 저장량·어휘 품질·처리량을 공통 schema로
  기록해 외부 경량 VLM 대비 경쟁력을 검증했다.
- 원시 JSON에서 메모리–품질 Pareto, caption 품질, 저장량, 처리량, 양자화
  충실도, AWMP-4 순수 개선량을 PNG/PDF로 자동 생성하는 논문용 시각화
  파이프라인을 구축했다.

## 3. 문제 해결 과정

초기 구현은 주석상 4-bit/8-bit였지만 실제 layer는 `nn.Linear`였고,
bitsandbytes 로딩 실패 시 BF16 모델로 전환됐다. 따라서 현재 양자화 여부와
성능 보존 정도를 증명할 수 없었다. 이를 해결하기 위해 먼저 실행 가능한
BF16 기준선을 확립하고, 하드웨어에 맞는 Metal packed-weight kernel로
양자화 backend를 교체했다. 이후 민감도가 높은 vision/projector/output
모듈은 고정밀로 보존하는 mixed precision 정책과 정량 quality gate를 추가했다.

이 접근으로 모델 구현 정확도, 양자화 오차, 하드웨어 실행 문제를 각각
분리해 진단할 수 있게 됐고, 추후 데이터셋이나 양자화 bit/group size가
바뀌어도 동일 평가 절차를 재사용할 수 있도록 했다.

## 4. 실험 결과

아래 값은 Apple M5 16GB와 COCO holdout 22장에서 실제 측정한 결과다.

| 항목 | BF16 | INT8 mixed | 균일 INT4 | AWMP-4 |
|---|---:|---:|---:|---:|
| 모델 tensor 저장량 (GiB) | 5.445 | 3.715 | 2.792 | 3.200 |
| 저장량 절감률 | 기준 | **31.78%** | 48.72% | **41.23%** |
| BF16 생성 완전일치율 | 기준 | **95.45%** | 36.36% | **45.45%** |
| 평균 문자 유사도 | 1.0000 | **0.9927** | 0.8127 | **0.8827** |
| 평균 logit cosine | 1.0000 | **0.99904** | 0.98403 | **0.99093** |
| 평균 KL divergence | 0 | **0.00062** | 0.01479 | **0.00762** |
| 사람 캡션 token-F1 | 0.5848 | 0.5825 | 0.5525 | **0.5863** |
| 처리량 (tokens/s) | 16.45 | 11.62 | 12.33 | **12.67** |
| 품질 gate | 기준 | **통과** | 실패 | 실패 |

AWMP-4는 같은 INT4 계열 대조군보다 생성 완전일치율을 9.09%p, 문자 유사도를
상대 8.62%, token-F1을 상대 6.12% 높였고 KL divergence를 48.47% 낮췄다.
대신 저장량 절감폭은 7.49%p 감소했다. 개선 방법의 효과와 비용을 모두
수치화했으며, gate 미통과 결과도 숨기지 않고 INT8을 운영안으로 유지했다.

외부 경량 VLM 비교에서는 Qwen2.5-VL 3B가 token-F1 0.6284로 가장 높았지만
6.994GiB와 5.94 tokens/s를 기록했다. AWMP-4는 3.200GiB와 12.67 tokens/s에서
token-F1 0.5863을 기록해, Qwen보다 절대 품질은 낮지만 메모리와 처리량을
포함한 Pareto 후보임을 입증했다. SmolVLM2 2.2B는 token-F1 0.5838로 비슷했으나
MPS 안정 경로에서 1.23 tokens/s에 그쳤다.

## 5. 성과 서술 예시

> PaliGemma 3B의 SigLIP-Gemma 멀티모달 추론 구조를 PyTorch로 직접 구현하고,
> Apple Silicon 환경의 bitsandbytes 비호환 및 메모리 제약을 분석했습니다.
> 이후 vision tower와 multimodal projector는 BF16으로 보존하고 decoder의
> 대형 선형층만 Metal INT8/INT4로 변환하는 혼합 정밀도 전략을 설계했습니다.
> BF16 대비 logit KL divergence, cosine similarity, 생성문 일치율과 처리량을
> 자동 측정하는 평가 체계를 구축했습니다. 추가로 캘리브레이션 활성값과 INT4
> 복원 오차로 민감 모듈을 자동 선별하는 AWMP-4를 제안·구현했습니다. COCO
> 30장을 8장 calibration/22장 holdout으로 분리해 검증한 결과, AWMP-4는 균일
> INT4 대비 생성 완전일치율을 36.36%에서 45.45%로 높이고 KL divergence를
> 48.47% 줄이면서 BF16 대비 저장량 41.23%를 절감했습니다. 다만 엄격한 운영
> gate에는 미달했음을 확인했고, INT8 mixed는 31.78% 저장량 절감과 95.45%
> 완전일치로 gate를 통과해 운영 기본안으로 선정했습니다. 이를 통해 새로운
> 방법의 개선 효과뿐 아니라 적용 한계까지 정량적으로 제시했습니다. 또한
> SmolVLM2 2.2B와 Qwen2.5-VL 3B를 동일 COCO 22장과 Apple M5 환경에서 직접
> 실행해 모델 간 메모리·품질·처리량 Pareto를 비교하고, 6종의 논문용 그래프를
> 자동 생성하는 재현 파이프라인을 구축했습니다.

## 6. 추가 성능 향상 로드맵

1. 현재 COCO 30장을 업무 데이터 100~500건으로 확장하고 task별 VQA accuracy
   또는 공식 CIDEr/SPICE를 추가한다.
2. AWMP-4 보존 예산 5/10/15/20%와 INT4 group size 32/64/128을 sweep해 Pareto
   최적점을 선택한다.
3. 현재 모듈 단위 BF16 승격을 channel 단위 scaling 또는 4/8-bit 혼합으로
   세분화해 41.23% 이상의 절감률에서 품질을 회복한다.
4. 반복 이미지 질의에서는 vision feature를 캐시하고, static KV cache와
   고정 max sequence length로 allocation overhead를 줄인다.
5. 샘플 수를 늘린 뒤 평균뿐 아니라 p50/p95 latency와 peak memory를 함께
   보고해 실서비스 변동성을 검증한다.

## 7. 정직한 결과 해석 기준

- 현재 저장소의 과거 코드는 실제 양자화 적용을 증명하지 못하므로 “4-bit
  달성”으로 서술하지 않는다.
- 단일 이미지 smoke test와 COCO 22장 홀드아웃 benchmark를 구분해 기록한다.
- Metal 실험은 일반 macOS Terminal에서 수행한 JSON만 최종 실측치로 사용한다.
- 품질 gate를 통과하지 못하면 INT8 또는 더 작은 group size로 자동 승격하고,
  실패 결과도 비교 근거로 보존한다.
