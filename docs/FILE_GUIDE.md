# 파일별 역할 안내

## 연구·모델 코드

| 경로 | 담당 역할 |
|---|---|
| `src/paligemma/runtime.py` | 공식 Transformers 기반 BF16/Metal 추론과 CLI |
| `src/paligemma/evaluation.py` | BF16 대비 양자화 fidelity, 메모리, 속도 평가 |
| `src/paligemma/sensitivity.py` | 활성값 기반 AWMP-4 민감도 계산과 보존 모듈 선택 |
| `src/paligemma/benchmark.py` | COCO calibration/holdout 다중 이미지 benchmark |
| `src/paligemma/model_comparison.py` | SmolVLM2·Qwen2.5-VL 공통 비교 실행기 |
| `src/paligemma/download.py` | gated Hugging Face checkpoint 다운로드 |
| `src/paligemma/custom/` | PaliGemma, Gemma, SigLIP 구조를 직접 구현한 학습용 코드 |

## 설정·데이터·결과

| 경로 | 담당 역할 |
|---|---|
| `configs/quantization.json` | 정밀도 정책과 quality gate 기준 |
| `configs/model_comparison.json` | 외부 VLM 비교 대상과 실행 옵션 |
| `data/benchmarks/coco30/` | calibration 8장, holdout 22장과 manifest |
| `artifacts/calibration/awmp_profile.json` | 모듈 126개의 민감도와 AWMP 선택 결과 |
| `artifacts/results/coco22_paper_benchmark.json` | 논문형 양자화 benchmark 원시 결과 |
| `artifacts/results/compact_vlm_comparison.json` | 외부 경량 VLM 비교 원시 결과 |
| `docs/figures/` | 원시 JSON에서 재생성한 PNG/PDF/CSV 그래프 |

## 문서·웹

| 경로 | 담당 역할 |
|---|---|
| `README.md` | 프로젝트 소개와 가장 짧은 재현 경로 |
| `docs/EXPERIMENT_REPORT.md` | 실험 설계, 결과, 해석, 한계를 담은 본 보고서 |
| `docs/BASELINE_AUDIT.md` | 구현 기준선과 수정 전 문제점 감사 기록 |
| `docs/WORK_COMPETENCY.md` | 수행 업무와 기술 역량 정리 |
| `apps/api/` | 결과 조회 및 선택적 모델 추론 FastAPI backend |
| `apps/web/` | 그래프 기반 연구 dashboard와 이미지 데모 frontend |
| `integrations/project-web` | 초기 웹 프로토타입 원본 저장소 submodule |

