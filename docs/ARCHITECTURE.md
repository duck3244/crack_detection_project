# 아키텍처

콘크리트 균열 탐지 시스템의 구조를 설명한다. 시스템은 크게 두 축으로 구성된다.

- **ML 코어 (기존, CLI)** — TensorFlow/Keras 기반 훈련·평가·예측 파이프라인
- **웹 추론 서비스 (신규)** — FastAPI 백엔드 + React(Vite) 프론트엔드, 배치 추론 전용

훈련은 기존 CLI(`python main.py train`)로 수행하고, 학습된 `.h5` 모델을 웹 서비스가 읽어 추론만 제공한다.

---

## 1. 전체 구성

```mermaid
flowchart LR
  subgraph Browser["브라우저"]
    UI["React SPA<br/>(Vite + TS + Tailwind)"]
  end

  subgraph Backend["FastAPI 앱 (backend/app)"]
    API["REST API<br/>/api/*"]
    Static["StaticFiles<br/>(prod)"]
  end

  subgraph ML["ML 코어 (backend/*.py)"]
    Pred["CrackPredictor"]
    Model[("Keras 모델<br/>crack_detection_model.h5")]
  end

  subgraph CLI["CLI 워크플로우 (훈련·평가)"]
    Train["main.py train"]
    Eval["ModelEvaluator"]
    Data["DataProcessor"]
  end

  UI -- "업로드/결과 조회" --> API
  API -- "함수 호출" --> Pred
  Pred -- "predict" --> Model
  Static -.prod serves.-> UI

  Train --> Data
  Train --> Model
  Eval --> Model
```

---

## 2. 기술 스택

| 레이어 | 선택 | 근거 |
|---|---|---|
| ML 프레임워크 | TensorFlow/Keras 2.10 (GPU) | 기존 코드 및 모델 자산과의 호환성 |
| 백엔드 런타임 | Python 3.9 + FastAPI + uvicorn | 비동기 I/O, Pydantic 스키마 자동 검증, `/docs` 자동 문서 |
| 업로드 파서 | python-multipart | `UploadFile` 다중 파일 지원 |
| 프론트 번들러 | Vite 5 | HMR 빠름, 환경변수 `VITE_API_TARGET`로 프록시 대상 설정 |
| UI 프레임워크 | React 18 + TypeScript 5.6 | 정적 타입으로 계약 불일치 조기 탐지 |
| 스타일 | Tailwind CSS v3 | 안정적·광범위한 생태계 지원 |
| 서버 상태 | @tanstack/react-query | mutation 상태(로딩/에러) 관리 |
| HTTP 클라이언트 | axios | `onUploadProgress`로 업로드 진행률 지원 |
| 런타임 검증 | zod | 서버 응답 스키마를 TS 타입과 동시 검증 |
| 드래그앤드롭 | react-dropzone | MIME 화이트리스트·파일 수 제한 |

---

## 3. 디렉터리 구조

```
crack_detection_project/
├── backend/
│   ├── app/                    FastAPI 웹 레이어
│   │   ├── main.py             엔트리·라우팅·lifespan·CORS·SPA fallback
│   │   ├── inference.py        모델 싱글톤 로드 + warmup
│   │   └── schemas.py          Pydantic 응답 모델
│   ├── model.py                CrackDetectionModel (CNN 아키텍처)
│   ├── predictor.py            CrackPredictor (예측·시각화·배치)
│   ├── evaluator.py            ModelEvaluator (성능 평가)
│   ├── trainer.py              ModelTrainer (훈련·파인튜닝)
│   ├── data_processor.py       DataProcessor (전처리·데이터 증강)
│   ├── utils.py                GPU/설정/로그 유틸
│   ├── main.py                 훈련·예측 CLI 엔트리
│   ├── config.json             모델/훈련 하이퍼파라미터
│   ├── requirements.txt
│   ├── dataset/                train/validation/test (런타임)
│   ├── models/                 학습된 .h5 (런타임)
│   └── logs/                   TensorBoard 로그 (런타임)
├── frontend/
│   ├── src/
│   │   ├── App.tsx             레이아웃·상태 컨테이너
│   │   ├── main.tsx            엔트리 + QueryClient
│   │   ├── components/
│   │   │   ├── BatchUpload.tsx 드롭존·업로드·mutation
│   │   │   └── ResultsTable.tsx 썸네일·확대 모달·필터·정렬
│   │   ├── api/client.ts       axios + zod 스키마
│   │   └── index.css           Tailwind 진입
│   ├── vite.config.ts          /api → 백엔드 프록시
│   ├── tailwind.config.js
│   └── tsconfig*.json
├── docs/                       문서 (본 파일)
├── README.md
└── LICENSE
```

---

## 4. 요청 처리 흐름 (배치 추론)

1. 사용자가 브라우저에서 이미지를 드롭존에 놓음
2. `BatchUpload`가 클라이언트 검증(50장·10MB·JPG/PNG) 수행 후 `FormData`로 `POST /api/predict/batch`
3. **dev**: Vite 개발 서버가 `/api/*`를 `http://localhost:8000`(또는 `VITE_API_TARGET`)으로 프록시
4. FastAPI가 파일마다 MIME·크기·비어있음 여부 검증 → 실패 항목은 `pre_errors`에 누적
5. 유효 항목을 `predict_bytes_batch`로 전달 (단일 모델에 대한 동시 추론을 막기 위해 `asyncio.Lock`으로 직렬화, `run_in_executor`로 스레드풀에서 실행)
6. `CrackPredictor`가 Pillow로 디코드 → numpy RGB → `cv2.resize` → 정규화 → `np.stack`으로 배치 텐서 → `model.predict`
7. 실패 항목 + 성공 항목을 원본 `index` 기준으로 병합·정렬해 `BatchPredictResponse` 반환
8. 프론트는 zod로 응답 검증 후 상태에 저장 → `ResultsTable`이 썸네일·필터·정렬과 함께 렌더링

---

## 5. 배포 토폴로지

### 개발 모드 (두 프로세스)

```mermaid
flowchart LR
  Browser["브라우저<br/>:5173"] -->|HTML/JS/CSS + HMR| Vite["Vite dev server"]
  Browser -->|/api/*| Vite
  Vite -. proxy .-> API["FastAPI<br/>:8000"]
  API --> Model[("Keras 모델")]
```

- 프론트: `cd frontend && npm run dev`
- 백엔드: `cd backend && uvicorn app.main:app --port 8000`
- Vite의 `server.proxy`가 `/api/*`를 백엔드로 전달 → CORS 이슈 없음

### 프로덕션 모드 (단일 프로세스)

```mermaid
flowchart LR
  Browser["브라우저"] -->|모든 요청| API["FastAPI<br/>:8000"]
  API -->|/api/*| Logic["라우트 핸들러"]
  API -->|/, /assets/*, 기타 경로| Dist[("frontend/dist")]
  Logic --> Model[("Keras 모델")]
```

- 빌드: `cd frontend && npm run build` → `frontend/dist/`
- 실행: `uvicorn app.main:app --port 8000`
- FastAPI가 `/assets/*`를 `StaticFiles`로 서빙하고, 그 외 경로는 SPA catch-all이 `index.html` 반환 (React Router 호환)

---

## 6. 핵심 설계 결정

| 결정 | 이유 |
|---|---|
| 모델을 lifespan에서 **1회 로드 + warmup** | 첫 요청의 cold start(수 초) 제거, 프로세스당 단일 인스턴스 |
| 추론 호출을 `asyncio.Lock`으로 **직렬화** | Keras `predict`가 스레드 세이프하지 않음 (GPU 1대 전제) |
| `load_model(compile=False)` | 훈련 전용 커스텀 메트릭 의존성 우회 (추론에는 불필요) |
| `matplotlib.use("Agg")`를 import 최상단에 선행 | `predictor.py`가 pyplot을 import하므로, 서버 환경에서 GUI backend 진입 방지 |
| 응답 라벨을 영문 enum(`crack`/`no_crack`)로 **표준화** | 프론트가 한글 문자열로 분기하지 않도록, i18n·UI 변경에 독립 |
| 파일 바이트 기반 `predict_bytes_batch` 신규 메서드 | 임시 파일 경유의 I/O·동시성 위험 제거, 기존 경로 기반 메서드는 CLI용으로 유지 |
| 업로드 검증을 API 계층에서 수행 | MIME·크기·파일 수를 predictor에 떠넘기지 않음(책임 분리) |
| Zod로 프론트에서 **런타임 응답 검증** | 서버 모델이 바뀌어 계약이 깨지면 프론트가 조기에 실패 |
| 단일 배포 시 SPA fallback 라우트를 API·assets 뒤에 등록 | 라우팅 충돌 방지 (React Router 새로고침 404 회피) |

---

## 7. 보안·안정성 가드

- 업로드: MIME 화이트리스트(`image/jpeg`, `image/png`), 파일당 ≤ 10 MB, 배치당 ≤ 50장, 빈 파일 거부
- 이미지 디코드: Pillow `verify()` 후 재오픈하여 bomb/손상 파일 조기 실패
- 경로 주입 방지: API는 사용자 경로를 predictor에 절대 전달하지 않고, 바이트만 전달
- 에러 격리: 한 파일의 전처리 실패가 배치 전체를 실패시키지 않음 (`status: "error"`로 개별 표시)
- 스레드 안전성: TF 모델에 대한 모든 호출이 단일 락 아래에서 수행

---

## 8. 확장 포인트 (향후)

현재 범위에서는 제외했지만, 기반이 준비된 기능들:

- **Grad-CAM 시각화 API** — `predictor.class_activation_mapping`을 `/api/predict/gradcam`로 노출
- **임계값 조정 API** — `CrackPredictor.set_threshold` + 프론트 슬라이더
- **비디오/웹캠 스트리밍** — `process_video`, `real_time_webcam_detection` → WebSocket 스트림
- **모델 선택** — `backend/models/`의 여러 `.h5` 중 런타임 선택
- **CSV 다운로드** — 배치 결과 일괄 내보내기 (프론트 Blob 또는 서버 `FileResponse`)
- **비동기 작업 큐** — 대규모 배치(100장+)를 위한 `/jobs/{id}` 폴링 또는 SSE 진행률
