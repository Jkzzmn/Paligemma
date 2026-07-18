# Web application

`project` 저장소에서 시도한 FastAPI/React 프로토타입을 연구 저장소의 실제
runtime과 결과물에 맞춰 다시 구성한 통합 웹 애플리케이션이다.

## 폴더 역할

- `api/app/main.py`: 연구 JSON 조회, 그래프 제공, PaliGemma lazy loading 및 이미지 캡션 API
- `api/requirements.txt`: 웹 서버에만 필요한 가벼운 추가 의존성
- `api/run.sh`: 저장소 루트와 `src/`를 자동으로 연결하는 개발 서버 실행기
- `web/index.html`: 연구 요약, 그래프 갤러리, 추론 데모 화면
- `web/assets/styles.css`: 반응형 UI 디자인
- `web/assets/app.js`: API 상태 확인, 이미지 미리보기, 캡션 요청

MongoDB, Cloudinary, OpenAI는 핵심 PaliGemma 데모에 필요하지 않아 제거했다.
따라서 API key 없이 보고서와 웹을 바로 열 수 있으며, 모델도 실제 캡션 요청
전까지 메모리에 올리지 않는다.

## 실행

```bash
.venv/bin/pip install -r requirements.txt -r apps/api/requirements.txt
chmod +x apps/api/run.sh
./apps/api/run.sh
```

- 통합 웹: <http://localhost:8000>
- API 문서: <http://localhost:8000/docs>
- 상태 확인: <http://localhost:8000/api/health>

모델 위치나 정밀도를 바꾸려면 실행 전에 설정한다.

```bash
PALIGEMMA_MODEL=artifacts/models/paligemma-3b-mix-224 \
PALIGEMMA_PRECISION=metal8-mixed ./apps/api/run.sh
```

