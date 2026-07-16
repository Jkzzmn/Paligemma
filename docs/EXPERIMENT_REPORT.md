# PaliGemma 3B 양자화 연구 보고서

## 초록

Apple M5 16GB 환경에서 PaliGemma 3B의 메모리를 줄이되 생성 품질을 보존하는
post-training quantization을 연구했다. 기존의 decoder INT8/INT4 일괄 양자화에
더해, 캘리브레이션 입력의 활성값과 INT4 복원 오차로 민감 모듈을 찾는
`AWMP-4`(Activation-Weighted Module Preservation)를 구현했다. COCO Caption
30장을 8장 캘리브레이션과 22장 홀드아웃 평가로 완전히 분리했다.

AWMP-4는 균일 INT4 대비 저장량 절감폭을 48.72%에서 41.23%로 일부 양보하는
대신 BF16 생성 완전일치율을 36.36%에서 45.45%로, 평균 문자 유사도를
0.8127에서 0.8827로 높였다. KL divergence는 0.01479에서 0.00762로 48.47%
감소했다. 하지만 90% 완전일치라는 엄격한 운영 gate에는 미달했으며, 최종
운영 권장안은 95.45% 완전일치와 31.78% 저장량 절감을 달성한 INT8 mixed다.

## 연구 질문과 가설

- RQ1: 균일 INT4에서 모든 decoder 모듈을 동일하게 취급하는 것이 품질 저하의
  원인인가?
- RQ2: 실제 이미지 활성값에 민감한 모듈만 BF16으로 보존하면 같은 INT4
  계열에서 품질을 회복할 수 있는가?
- 가설: activation-weighted quantization error가 큰 모듈을 보존하면 균일
  INT4보다 생성 및 분포 충실도가 개선된다.

이 아이디어는 소수의 salient weight/channel을 보호하는
[AWQ](https://arxiv.org/abs/2306.00978)와 캘리브레이션 기반 오차 보정을 수행하는
[GPTQ](https://arxiv.org/abs/2210.17323)에서 착안했다. 다만 AWMP-4는 두 논문의
알고리즘을 그대로 재현한 것이 아니라, Apple Metal의 모듈 단위 제외 정책에
맞춰 설계한 이 프로젝트의 실용적 변형이다.

## 제안 방법: AWMP-4

1. BF16 모델에 8장 캘리브레이션 이미지를 입력한다.
2. 126개 decoder `Linear` 입력에서 대각 2차 모멘트 `E[x²]`를 수집한다.
3. Metal과 같은 group-wise affine INT4를 각 weight에 모사한다.
4. 모듈 민감도를 다음 정규화 오차로 계산한다.

   `S(W) = Σ E[x_j²](W-Q4(W))² / Σ E[x_j²]W²`

5. 민감도 내림차순으로 파라미터 예산 15%까지 BF16 보존한다.
6. vision tower, multimodal projector, LM head는 모든 mixed 설정에서 BF16으로
   고정한다.

실제 선택 결과는 decoder 126개 중 42개, quantizable parameter의 15.37%였다.
나머지 decoder 모듈에는 group size 64의 INT4를 적용했다. 활성값을 보지 않는
균일 INT4를 직접 대조군으로 둬 방법 자체의 효과를 분리했다.

## 실험 설계

- Hardware: Apple M5, unified memory 16GB
- Runtime: Python 3.11, PyTorch 2.10.0, Transformers 5.14.1
- Model: `google/paligemma-3b-mix-224`
- Dataset: [COCO Caption 2017 validation](https://huggingface.co/datasets/lmms-lab/COCO-Caption2017)
- Split: calibration 8장 / holdout evaluation 22장, 중복 없음
- Reference captions: 이미지당 5개
- Prompt: `caption en`
- Decoding: greedy, 최대 32 tokens, static KV cache
- 비교군: BF16, Metal INT8 mixed G64, Metal INT4 mixed G64, AWMP-4 G64

사람 캡션 대비 max token-F1과 max ROUGE-L은 방향성 확인용 어휘 지표이며,
공식 COCO CIDEr가 아니다. 양자화 충실도는 동일 BF16 모델 대비 완전일치,
문자 유사도, 첫 생성 위치의 top-1/cosine/KL로 측정했다.

## 홀드아웃 22장 결과

| 설정 | 저장량 | 절감률 | BF16 완전일치 | 문자 유사도 | Cosine | KL | Token-F1 | tokens/s | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| BF16 | 5.445 GiB | 기준 | 기준 | 1.0000 | 1.0000 | 0 | 0.5848 | 16.45 | 기준 |
| INT8 mixed | 3.715 GiB | 31.78% | **95.45%** | **0.9927** | **0.99904** | **0.00062** | 0.5825 | 11.62 | **통과** |
| 균일 INT4 | 2.792 GiB | 48.72% | 36.36% | 0.8127 | 0.98403 | 0.01479 | 0.5525 | 12.33 | 실패 |
| **AWMP-4** | 3.200 GiB | **41.23%** | **45.45%** | **0.8827** | **0.99093** | **0.00762** | **0.5863** | **12.67** | 실패 |

모든 양자화 설정의 첫 생성 위치 top-1은 22/22 일치했다. 그러나 autoregressive
생성에서는 이후의 작은 분포 오차가 누적되므로 INT4의 최종 문장은 자주
분기했다. 따라서 단일 next-token top-1만으로 품질 보존을 주장할 수 없다.

## 공개 경량 VLM 비교

양자화한 PaliGemma가 다른 공개 경량 VLM과 비교해 어느 위치에 있는지 확인하기
위해 동일한 COCO 22장에 다음 모델을 추가 실행했다.

- [SmolVLM2-2.2B-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct):
  이미지·비디오용 2.2B 경량 VLM
- [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct):
  문서·OCR·일반 시각 이해에 강한 3B급 VLM

두 모델은 BF16, greedy decoding, 최대 32 tokens로 실행했다. PaliGemma의
`caption en`과 instruct 모델의 `Describe this image in one concise sentence.`는
각 모델이 학습한 공식 입력 형식에 맞춘 동등 목적 프롬프트다. SmolVLM2는 MPS
기본 attention에서 문장이 깨져 eager attention으로 고정했으며, 이 때문에
속도 수치는 해당 안정 실행 경로의 결과다.

| 모델/설정 | 파라미터 | 저장량 | Token-F1 | ROUGE-L | tokens/s |
|---|---:|---:|---:|---:|---:|
| PaliGemma BF16 | 약 3B | 5.445 GiB | 0.5848 | 0.5340 | **16.45** |
| PaliGemma INT8 | 약 3B | 3.715 GiB | 0.5825 | 0.5317 | 11.62 |
| PaliGemma INT4 | 약 3B | **2.792 GiB** | 0.5525 | 0.5011 | 12.33 |
| **PaliGemma AWMP-4** | 약 3B | **3.200 GiB** | 0.5863 | 0.5337 | 12.67 |
| SmolVLM2 2.2B BF16 | 2.247B | 4.185 GiB | 0.5838 | 0.5483 | 1.23 |
| **Qwen2.5-VL 3B BF16** | 3.755B | 6.994 GiB | **0.6284** | **0.5845** | 5.94 |

Qwen2.5-VL은 가장 높은 어휘 품질을 기록했지만 PaliGemma BF16보다 저장량이
28.43% 크고 처리량은 63.91% 낮았다. SmolVLM2는 저장량이 23.15% 작고
ROUGE-L이 2.69% 높았지만, 안정성을 위해 사용한 eager attention과 많은 vision
crop 때문에 처리량이 92.52% 낮았다. AWMP-4는 외부 BF16 경량 모델보다 작은
3.2GiB에서 SmolVLM2와 PaliGemma BF16 수준의 token-F1을 유지해 메모리–품질
Pareto 관점의 의미가 확인됐다. 다만 이 어휘 지표만으로 범용 VLM 우열을
주장하지 않으며, Qwen의 OCR·추론 강점은 별도 benchmark가 필요하다.

![Memory-quality Pareto](figures/memory-quality-pareto.png)

![Caption lexical quality](figures/caption-quality-comparison.png)

![Runtime parameter storage](figures/model-storage-comparison.png)

![Generation throughput](figures/throughput-comparison.png)

### 제안 방법의 순수 개선량: AWMP-4 대 균일 INT4

- 생성 완전일치: **+9.09%p** (36.36% → 45.45%)
- 평균 문자 유사도: **+0.0701**, 상대 **+8.62%**
- 평균 logit cosine: **+0.00689**
- 평균 KL divergence: **48.47% 감소**
- 사람 캡션 token-F1: **+0.0338**, 상대 **+6.12%**
- 처리량: **+2.76%**
- 비용: 저장량 절감폭 **-7.49%p** (48.72% → 41.23%)

즉, 제안 방법은 “INT4의 품질 회복”이라는 가설을 지지하지만 INT8의 품질과
메모리 절감 균형을 역전하지는 못했다. 연구 후보로는 의미가 있으나 현재
운영 기본값으로 승격할 근거는 부족하다.

![Quantization fidelity](figures/quantization-fidelity.png)

![AWMP improvement](figures/awmp-improvement.png)

## 결론과 운영 의사결정

- 품질 보존과 메모리 여유: **INT8 mixed G64**
- 최저 latency: **BF16**
- 약 3.2GiB가 상한인 환경: **AWMP-4**, 단 출력 분기 허용 시에만 사용
- 약 2.8GiB가 절대 상한인 환경: 균일 INT4, 품질 위험을 명시

INT8은 BF16보다 처리량이 29.37% 낮았고 AWMP-4도 22.98% 낮았다. 이 장비와
짧은 caption에서는 quantized kernel 비용이 메모리 bandwidth 이득보다 컸다.
따라서 “양자화=속도 향상”이 아니라 메모리와 latency를 별도 목표로 관리한다.

## 재현 명령과 근거 파일

```bash
.venv/bin/paligemma-calibrate \
  --model artifacts/models/paligemma-3b-mix-224 \
  --manifest data/benchmarks/coco30/calibration_manifest.json \
  --device mps --group-size 64 --preserve-fraction 0.15 \
  --output artifacts/calibration/awmp_profile.json

.venv/bin/paligemma-benchmark \
  --model artifacts/models/paligemma-3b-mix-224 \
  --manifest data/benchmarks/coco30/evaluation_manifest.json \
  --awmp-profile artifacts/calibration/awmp_profile.json \
  --device mps --group-size 64 --max-new-tokens 32 \
  --output artifacts/results/coco22_paper_benchmark.json
```

- `artifacts/calibration/awmp_profile.json`: 126개 민감도와 선택 모듈
- `artifacts/results/coco22_paper_benchmark.json`: 4개 설정, 22장 원시 결과
- `artifacts/results/compact_vlm_comparison.json`: 외부 경량 VLM 2종 원시 결과
- `data/benchmarks/coco30/`: 이미지와 분리 manifest
- `docs/figures/`: PNG/PDF 그래프 6종과 비교 CSV

## 한계와 후속 연구

- 22장은 단일 이미지보다 강하지만 통계적 일반화에는 여전히 작다.
- COCO caption만 평가했으므로 VQA, OCR, localization 성능은 별도 검증해야 한다.
- 공식 CIDEr/SPICE와 bootstrap confidence interval을 추가해야 한다.
- 보존 비율 5/10/15/20%와 group size 32/64/128을 sweep하면 더 나은 Pareto
  point를 찾을 수 있다.
- 모듈 전체 BF16 보존 대신 channel 단위 scaling 또는 mixed 4/8-bit를 Metal
  kernel이 지원하면 저장량을 더 줄일 여지가 있다.
