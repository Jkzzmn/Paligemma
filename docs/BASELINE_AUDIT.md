# 초기 저장소 양자화 상태 점검

점검 기준: 작업 시작 시점의 `main` (`b9e0158`)

## 결론

초기 저장소에서 **실제 INT4/INT8 양자화가 적용됐다는 결과는 확인할 수
없었다.** 파일의 주석에는 4-bit/8-bit라고 적혀 있었지만 Gemma와 SigLIP의
projection/MLP/head는 모두 일반 `torch.nn.Linear`였다. 따라서 모델 tensor
저장량은 정밀도에 따라 FP32 약 4 byte/parameter 또는 BF16 약
2 byte/parameter이며, INT4의 0.5 byte/parameter 상태가 아니었다.

## 확인된 문제

| 구분 | 초기 상태 | 영향 |
|---|---|---|
| 양자화 layer | 주석만 4/8-bit, 구현은 `nn.Linear` | INT4/INT8 메모리 절감 없음 |
| bitsandbytes 경로 | 실패 시 BF16으로 폴백 | 로그만 보고 양자화 성공으로 오인 가능 |
| 커스텀 model loader | custom class에 없는 `from_pretrained` 호출 | 초기 로더 실행 불가 |
| 추론 CLI | `inference.py`에 로더 함수만 존재 | shell 인자를 받을 parser/생성 loop 없음 |
| 실행 script | 존재하지 않는 CLI 인자를 전달 | `launch_inference.sh` 실행 실패 |
| 가중치 경로 | `~/Document/...` 사용 | 실제 `~/Documents/...` 프로젝트와 불일치 |
| 모델 checkpoint | `paligemma-3b-pt-224` | 바로 쓰는 질의응답보다 추가 fine-tuning 용도 |
| 평가 | 출력/속도/메모리 비교 없음 | 성능 보존 여부를 증명할 수 없음 |

## 개선 후 판정 방법

개선된 loader는 Metal INT4/INT8 요청 시 MPS가 없으면 즉시 실패하므로 BF16
폴백을 양자화 성공으로 기록하지 않는다. 로드 후에는 packed tensor를 포함한
고유 storage byte를 계산하고, BF16 기준과 동일 입력에 대해 logit 및 생성문
품질을 비교한다. 최종 실측치는 `artifacts/results/quantization_comparison.json`에
기록하며, 해당 파일이 생성되기 전까지 수치를 임의로 성과에 기재하지 않는다.
