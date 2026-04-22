# 콘크리트 균열 탐지 시스템

TensorFlow/Keras 기반 CNN으로 콘크리트 표면의 균열을 자동 탐지한다. 훈련·평가·예측을 제공하는 **CLI 도구**와, 학습된 모델을 이용해 배치 추론을 제공하는 **웹 애플리케이션**(FastAPI + React)으로 구성된다.

- 훈련: `backend/` 안의 기존 CLI (TensorFlow 2.10, GPU 지원)
- 웹 추론: `backend/app/` FastAPI + `frontend/` React(Vite + TS + Tailwind v3) — 배치 업로드, 썸네일 미리보기, 필터/정렬 UI

상세 설계는 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), 클래스·시퀀스 다이어그램은 [`docs/UML.md`](docs/UML.md) 참고.

---

## 목차

- [주요 기능](#주요-기능)
- [프로젝트 구조](#프로젝트-구조)
- [요구 환경](#요구-환경)
- [설치](#설치)
- [실행](#실행)
- [데이터셋 준비](#데이터셋-준비)
- [모델](#모델)
- [설정](#설정)
- [문제 해결](#문제-해결)
- [문서](#문서)

---

## 주요 기능

**웹 애플리케이션 (신규)**
- 배치 업로드 (최대 50장, 각 10 MB 이하, JPG/PNG)
- 업로드 진행률 표시 + 서버 추론 직렬화(TF 스레드 세이프티 보장)
- 결과 표에 썸네일, 클릭 시 원본 확대 모달
- 필터 (전체/균열/정상/오류) + 정렬 (업로드 순서·신뢰도·파일명)
- 실패 파일을 개별 항목으로 표시 (MIME 거부, 깨진 이미지 등)

**ML 파이프라인 (기존)**
- CNN 모델 3종: 기본 CNN, 고급 CNN, 전이학습(VGG16/ResNet50/MobileNetV2)
- 데이터 증강, 조기 종료, 체크포인트
- 평가: confusion matrix, ROC, 임계값 분석, Grad-CAM
- 비디오 프레임별 탐지, 실시간 웹캠 탐지 (CLI)

---

## 프로젝트 구조

```
crack_detection_project/
├── backend/
│   ├── app/                    FastAPI 웹 레이어 (main · schemas · inference)
│   ├── model.py                CNN 아키텍처 (CrackDetectionModel)
│   ├── predictor.py            예측·시각화 (CrackPredictor)
│   ├── evaluator.py            성능 평가 (ModelEvaluator)
│   ├── trainer.py              훈련·파인튜닝 (ModelTrainer)
│   ├── data_processor.py       전처리·증강 (DataProcessor)
│   ├── utils.py                GPU/설정/로그 유틸
│   ├── main.py                 훈련·예측 CLI 엔트리
│   ├── setup_dataset.py        데이터셋 분할 도구
│   ├── config.json             훈련/모델 하이퍼파라미터
│   ├── requirements.txt
│   ├── dataset/                train/validation/test (런타임)
│   ├── models/                 학습된 .h5 (런타임)
│   └── logs/                   TensorBoard 로그 (런타임)
├── frontend/
│   ├── src/
│   │   ├── App.tsx
│   │   ├── main.tsx
│   │   ├── components/         BatchUpload, ResultsTable
│   │   ├── api/client.ts       axios + zod
│   │   └── index.css
│   ├── vite.config.ts          /api 프록시
│   ├── tailwind.config.js
│   ├── tsconfig*.json
│   └── package.json
├── docs/
│   ├── ARCHITECTURE.md
│   └── UML.md
├── README.md
└── LICENSE
```

---

## 요구 환경

| 항목 | 버전 | 비고 |
|---|---|---|
| Python | 3.9 (권장 3.9.16+) | 백엔드·ML |
| TensorFlow | 2.10.x (GPU 권장) | 기존 모델 자산과의 호환성 |
| CUDA / cuDNN | 11.2 + cuDNN 8.1 | GPU 사용 시 |
| Node.js | 18+ | 프론트엔드 빌드 |
| npm | 10+ | |

GPU가 없어도 CPU 모드로 실행 가능(추론 속도는 느려짐).

---

## 설치

### 1. 백엔드

```bash
# 가상환경 (예: conda)
conda create -n crack python=3.9 -y
conda activate crack

# 의존성 설치
cd backend
pip install -r requirements.txt
# TensorFlow는 환경에 맞게 별도 설치 권장
# pip install tensorflow==2.10.*          # CPU
# pip install tensorflow-gpu==2.10.*      # GPU
```

`requirements.txt`에는 FastAPI 스택(`fastapi`, `uvicorn[standard]`, `python-multipart`, `pydantic` v2)이 포함되어 있다.

### 2. 프론트엔드

```bash
cd frontend
npm install
```

---

## 실행

### 개발 모드 (두 프로세스)

백엔드:
```bash
cd backend
uvicorn app.main:app --port 8000 --reload
```

프론트엔드 (다른 터미널):
```bash
cd frontend
npm run dev
# http://localhost:5173
```

- Vite 개발 서버가 `/api/*` 요청을 백엔드(`localhost:8000`)로 프록시한다.
- 백엔드 포트가 다르면 `VITE_API_TARGET=http://localhost:8001 npm run dev`.
- API 스펙 문서: http://localhost:8000/docs (Swagger UI)

### 프로덕션 — 단일 배포

```bash
# 1) 프론트 정적 빌드
cd frontend
npm run build

# 2) 동일 uvicorn 프로세스가 정적 자산 + API 모두 서빙
cd ../backend
uvicorn app.main:app --host 0.0.0.0 --port 8000
# http://<서버>:8000
```

FastAPI가 `/assets/*`는 `frontend/dist/assets/`로, 그 외 경로는 SPA catch-all로 `index.html`을 반환한다 (React Router 호환).

### CLI — 훈련·예측

```bash
cd backend

# 데모
python main.py demo

# 훈련
python main.py train --data-dir dataset
python main.py train --config config.json

# 단일 이미지 예측
python main.py predict --model models/crack_detection_model.h5 --input test.jpg

# 디렉터리 일괄 예측
python main.py predict --model models/crack_detection_model.h5 --input test_images/
```

---

## 데이터셋 준비

### 권장 공개 데이터셋
- [Mendeley Data — Concrete Crack Images](https://data.mendeley.com/datasets/5y9wdsg2zt/2) : 40,000장, 227×227, RGB
- [Kaggle — Surface Crack Detection](https://www.kaggle.com/arunrk7/surface-crack-detection)

### 디렉터리 구조
```
backend/dataset/
├── train/      (Negative/ Positive/)
├── validation/ (Negative/ Positive/)
└── test/       (Negative/ Positive/)
```

### 유틸리티
```bash
cd backend
python setup_dataset.py --create-samples --samples 50   # 샘플 생성
python setup_dataset.py --organize-data raw_data/       # 자동 분할
python setup_dataset.py --check                         # 구조 검증
```

---

## 모델

### 기본 CNN 구조
```
Input (227×227×3)
├── Conv2D(32)  + BN + MaxPool + Dropout(0.25)
├── Conv2D(64)  + BN + MaxPool + Dropout(0.25)
├── Conv2D(128) + BN + MaxPool + Dropout(0.25)
├── Conv2D(256) + BN + MaxPool + Dropout(0.5)
├── Flatten
├── Dense(512) + BN + Dropout(0.5)
├── Dense(256) + Dropout(0.5)
└── Dense(1, sigmoid)
```

### 지원 모델 타입
- **basic**: 경량 4층 CNN (~19M params)
- **advanced**: VGG 스타일 심층 CNN (~45M params)
- **transfer**: VGG16 / ResNet50 / MobileNetV2 백본 + 커스텀 헤드

### 참고 벤치마크 (동일 데이터 기준)
| 모델 | 정확도 | 추론 속도 (GPU) | 파라미터 |
|---|---|---|---|
| basic CNN | 95.2% | ~50ms | ~19M |
| advanced CNN | 96.8% | ~80ms | ~45M |
| VGG16 transfer | 97.5% | ~100ms | ~134M |

---

## 설정

훈련·평가 설정은 `backend/config.json`에서 관리한다.

```json
{
  "img_height": 227,
  "img_width": 227,
  "batch_size": 32,
  "epochs": 50,
  "learning_rate": 0.001,
  "threshold": 0.5,
  "train_dir": "dataset/train",
  "validation_dir": "dataset/validation",
  "test_dir": "dataset/test",
  "model_save_path": "models",
  "log_dir": "logs"
}
```

웹 API의 업로드 제한은 `backend/app/main.py`에서 조정한다.

```python
MAX_FILES_PER_BATCH = 50
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024
ALLOWED_MIME = {"image/jpeg", "image/jpg", "image/png"}
```

---

## 문제 해결

### GPU 메모리 부족
```python
import tensorflow as tf
for gpu in tf.config.experimental.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)
```

### 포트 충돌
다른 프로세스가 8000 또는 5173을 사용 중이면 다음과 같이 포트를 변경한다.
```bash
# 백엔드
uvicorn app.main:app --port 8001
# 프론트 (백엔드 포트에 맞춰 프록시 타깃 설정)
VITE_API_TARGET=http://localhost:8001 npm run dev
```

### 메트릭 호환성 오류 (`Unknown metric function: precision`)
추론 경로는 `load_model(compile=False)`로 우회된다. 훈련 시에는 `main.py`가 `accuracy`만 사용하도록 구성되어 있다.

### `libnvinfer.so.7` 등 TensorRT 경고
추론에는 무관한 경고. GPU 연산 자체는 cuDNN 경로로 정상 동작한다.

### 파이썬 캐시 문제로 import 오류
```bash
find backend -name __pycache__ -type d -exec rm -rf {} +
```

---

## 문서

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — 시스템 구성, 기술 스택, 요청 흐름, 배포 토폴로지, 설계 결정
- [`docs/UML.md`](docs/UML.md) — 클래스/컴포넌트/시퀀스/상태/배포 다이어그램 (Mermaid)

---

## 라이선스

MIT — [LICENSE](LICENSE) 참고.
