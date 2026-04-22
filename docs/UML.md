# UML

콘크리트 균열 탐지 시스템의 구조를 UML 관점에서 표현한다. 모든 다이어그램은 Mermaid로 작성되어 GitHub·VS Code·대부분 마크다운 뷰어에서 렌더링된다.

- [1. 클래스 다이어그램 — ML 코어](#1-클래스-다이어그램--ml-코어)
- [2. 클래스 다이어그램 — 웹 레이어 (Pydantic)](#2-클래스-다이어그램--웹-레이어-pydantic)
- [3. 컴포넌트 다이어그램](#3-컴포넌트-다이어그램)
- [4. 시퀀스 다이어그램 — 배치 추론](#4-시퀀스-다이어그램--배치-추론)
- [5. 시퀀스 다이어그램 — 앱 기동](#5-시퀀스-다이어그램--앱-기동)
- [6. 상태 다이어그램 — 프론트 배치 업로드](#6-상태-다이어그램--프론트-배치-업로드)
- [7. 배포 다이어그램](#7-배포-다이어그램)

---

## 1. 클래스 다이어그램 — ML 코어

`backend/` 루트의 Python 클래스 관계. `CrackPredictor`는 서빙(API)과 CLI가 공유한다.

```mermaid
classDiagram
  class CrackDetectionModel {
    +int img_height
    +int img_width
    -Model model
    +create_cnn_model() Model
    +create_advanced_cnn_model() Model
    +create_transfer_learning_model(base_model_name) Model
    +compile_model(learning_rate, optimizer_type)
    +save_model(filepath)
    +load_model(filepath)
    +get_model() Model
    +get_model_summary()
  }

  class DataProcessor {
    +int img_height
    +int img_width
    -ImageDataGenerator train_datagen
    -ImageDataGenerator val_datagen
    +create_data_generators(train_dir, validation_dir, batch_size)
    +create_test_generator(test_dir, batch_size)
    +preprocess_single_image(image_path) ndarray
    +preprocess_image_array(img_array) ndarray
    +split_dataset(source_dir, output_dir, ...)
    +get_dataset_info(data_dir) dict
    +visualize_data_samples(data_generator, num_samples)
    +create_balanced_dataset(source_dir, output_dir, max_samples_per_class)
  }

  class ModelTrainer {
    -Model model
    -History history
    -list callbacks
    +setup_callbacks(model_save_path, log_dir, ...)
    +train(train_generator, validation_generator, epochs) History
    +train_with_fine_tuning(...) History
    +resume_training(...)
    +save_training_results(save_dir)
    +get_training_history() History
  }

  class ModelEvaluator {
    -Model model
    +evaluate_model(test_generator, plot_results, threshold) dict
    +plot_training_history(history)
    +analyze_misclassified_samples(test_generator, num_samples, threshold)
    +threshold_analysis(test_generator, thresholds) dict
    +class_activation_mapping(image_path, target_layer_name) ndarray
    -_calculate_metrics(y_true, y_pred, y_pred_prob) dict
    -_plot_evaluation_results(y_true, y_pred, y_pred_prob, results)
  }

  class CrackPredictor {
    -Model model
    +int img_height
    +int img_width
    +float threshold
    +predict_single_image(image_path) dict
    +predict_batch_images(image_paths, batch_size) list~dict~
    +predict_from_directory(directory_path, file_extensions) list~dict~
    +predict_bytes_batch(items, batch_size) list~dict~
    +preprocess_image(image_path) ndarray
    -_preprocess_ndarray(rgb_array) ndarray
    +visualize_single_prediction(image_path, save_path)
    +visualize_batch_predictions(image_paths, max_display)
    +create_detection_report(results, save_path) str
    +set_threshold(new_threshold)
    +compare_thresholds(image_paths, thresholds) dict
    +process_video(video_path, output_path, skip_frames) list~dict~
    +real_time_webcam_detection()
    +save_predictions_to_csv(results, csv_path) DataFrame
  }

  CrackDetectionModel ..> ModelTrainer : provides compiled Model
  CrackDetectionModel ..> ModelEvaluator : provides Model
  CrackDetectionModel ..> CrackPredictor : provides Model
  DataProcessor ..> ModelTrainer : generators
  DataProcessor ..> ModelEvaluator : test generator
```

**관계 해설**
- `CrackDetectionModel`은 Keras `Model`을 생성·저장·로드하는 팩토리. 다른 클래스들은 이 모델 인스턴스를 주입받는다.
- `ModelTrainer`·`ModelEvaluator`·`CrackPredictor`는 서로 독립적이며 모두 `Model`에 의존한다.
- `DataProcessor`는 `tf.keras.preprocessing.image.ImageDataGenerator`를 감싸 훈련/평가용 제너레이터를 제공한다.
- `CrackPredictor.predict_bytes_batch`는 웹 API용 인메모리 진입점(신규). 기존 경로 기반 메서드는 CLI에서 그대로 사용.

---

## 2. 클래스 다이어그램 — 웹 레이어 (Pydantic)

FastAPI 응답 스키마. Pydantic v2 `BaseModel`을 상속하며 Literal·Optional로 타입을 엄격히 제한한다.

```mermaid
classDiagram
  class BaseModel {
    <<pydantic>>
  }

  class PredictionData {
    +Literal label : "crack" | "no_crack"
    +bool has_crack
    +float raw_score
    +float confidence
    +float threshold_used
  }

  class BatchItemResult {
    +int index
    +str filename
    +Literal status : "ok" | "error"
    +Optional~PredictionData~ data
    +Optional~str~ error
  }

  class BatchPredictResponse {
    +list~BatchItemResult~ results
  }

  class ModelInfoResponse {
    +float threshold
    +int img_height
    +int img_width
  }

  BaseModel <|-- PredictionData
  BaseModel <|-- BatchItemResult
  BaseModel <|-- BatchPredictResponse
  BaseModel <|-- ModelInfoResponse
  BatchItemResult o-- PredictionData : data (성공 시)
  BatchPredictResponse o-- BatchItemResult : results[*]
```

**불변식**
- `status == "ok"`이면 `data`는 반드시 존재하고 `error`는 null.
- `status == "error"`이면 `error`는 반드시 존재하고 `data`는 null.
- `index`는 원본 업로드 순서를 보존한다.

---

## 3. 컴포넌트 다이어그램

시스템 전체를 외부 경계로 관찰한 뷰. 각 컴포넌트의 제공 인터페이스를 함께 표시한다.

```mermaid
flowchart TB
  subgraph Frontend["Frontend (frontend/src)"]
    direction TB
    App["App.tsx<br/>레이아웃 · batch 상태"]
    Upload["BatchUpload.tsx<br/>드롭존 · mutation"]
    Table["ResultsTable.tsx<br/>썸네일 · 모달 · 필터 · 정렬"]
    APIClient["api/client.ts<br/>axios + zod"]
    App --> Upload
    App --> Table
    Upload --> APIClient
  end

  subgraph API["Web API (backend/app)"]
    direction TB
    Main["main.py<br/>lifespan · routes · SPA fallback"]
    Schemas["schemas.py<br/>Pydantic 응답"]
    Infer["inference.py<br/>predictor 싱글톤"]
    Main --> Schemas
    Main --> Infer
  end

  subgraph ML["ML 코어 (backend)"]
    direction TB
    Predictor["CrackPredictor"]
    Model[("Keras Model<br/>crack_detection_model.h5")]
    Predictor --> Model
  end

  subgraph CLI["CLI 도구"]
    direction TB
    MainCLI["main.py (train/predict)"]
    Trainer["ModelTrainer"]
    Evaluator["ModelEvaluator"]
    DataProc["DataProcessor"]
    MainCLI --> Trainer
    MainCLI --> Evaluator
    MainCLI --> DataProc
  end

  APIClient -- "HTTP /api" --> Main
  Infer --> Predictor
  Trainer -. shares .-> Model
  Evaluator -. shares .-> Model
```

---

## 4. 시퀀스 다이어그램 — 배치 추론

`POST /api/predict/batch`의 요청-응답 수명.

```mermaid
sequenceDiagram
  autonumber
  actor U as 사용자
  participant B as 브라우저<br/>(React)
  participant V as Vite proxy<br/>(dev only)
  participant F as FastAPI<br/>(app/main.py)
  participant P as CrackPredictor
  participant K as Keras Model

  U->>B: 이미지 드롭(최대 50장)
  B->>B: 클라이언트 검증<br/>(50장·10MB·JPG/PNG)
  B->>V: POST /api/predict/batch<br/>(multipart)
  V->>F: forward (dev) 또는 직접 (prod)

  F->>F: 파일 수 한도 검사
  loop 각 UploadFile
    F->>F: MIME·크기·비어있음 검증
    alt 실패
      F->>F: pre_errors에 기록
    else 성공
      F->>F: valid_items에 (index, name, bytes)
    end
  end

  Note over F: asyncio.Lock 획득 (추론 직렬화)
  F->>P: run_in_executor<br/>predict_bytes_batch(items)

  loop 각 bytes
    P->>P: Pillow verify → RGB → resize → /255
    alt 디코드 실패
      P->>P: error: "unidentified_image" 기록
    end
  end

  loop batch_size 단위
    P->>K: model.predict(batch_array)
    K-->>P: probs[]
  end
  P-->>F: per-index results

  F->>F: pre_errors + results 병합 + index 정렬
  Note over F: Lock 해제

  F-->>V: BatchPredictResponse (JSON)
  V-->>B: (proxy)
  B->>B: zod parse (스키마 검증)
  B->>B: setBatch({ data, files })
  B-->>U: 썸네일 + 결과 표 렌더
```

---

## 5. 시퀀스 다이어그램 — 앱 기동

uvicorn 시작부터 첫 요청 수신 직전까지.

```mermaid
sequenceDiagram
  autonumber
  participant O as OS
  participant U as uvicorn
  participant M as app/main.py
  participant I as app/inference.py
  participant P as CrackPredictor
  participant K as TF/Keras

  O->>U: uvicorn app.main:app --port 8000
  U->>M: import app.main
  Note over M: matplotlib.use("Agg") (모든 pyplot import 이전)
  U->>M: enter lifespan()
  M->>I: init_predictor(MODEL_PATH)
  I->>K: tf.keras.models.load_model(..., compile=False)
  K-->>I: Model instance
  I->>P: new CrackPredictor(model, threshold=0.5)
  I-->>M: predictor (singleton)
  M->>I: warmup(predictor)
  I->>P: model.predict(zeros(1,227,227,3))
  P->>K: forward pass
  K-->>P: probability
  M->>M: mount StaticFiles (dist 존재 시)
  U-->>O: "Application startup complete"
```

---

## 6. 상태 다이어그램 — 프론트 배치 업로드

`BatchUpload` + `mutation`의 상태 흐름.

```mermaid
stateDiagram-v2
  [*] --> Idle
  Idle --> FilesSelected : onDrop (파일 ≤ 50, 각 ≤ 10MB)
  Idle --> ClientError : 크기 초과 or 형식 거부
  ClientError --> Idle : 다시 드롭
  FilesSelected --> Uploading : "배치 추론 실행" 클릭
  FilesSelected --> Idle : 초기화
  Uploading --> ServerProcessing : 업로드 100%
  ServerProcessing --> Success : 응답 200 + zod 검증 통과
  ServerProcessing --> RequestFailed : 4xx/5xx or 네트워크
  Uploading --> RequestFailed : 업로드 중 에러
  Success --> Idle : 새 파일 드롭
  RequestFailed --> FilesSelected : 같은 파일로 재시도
  RequestFailed --> Idle : 초기화
```

---

## 7. 배포 다이어그램

### 7.1 개발 환경

```mermaid
flowchart LR
  subgraph Dev["개발자 머신"]
    direction TB
    B["브라우저"]
    Vite["Vite dev server<br/>node_modules<br/>:5173"]
    Uvicorn["uvicorn (py39_tf env)<br/>:8000"]
    GPU["NVIDIA GPU<br/>(RTX 4060)"]
    HFS[("backend/models/<br/>*.h5")]
    B <--> Vite
    Vite <--> Uvicorn
    Uvicorn --> GPU
    Uvicorn --> HFS
  end
```

### 7.2 프로덕션 (단일 배포)

```mermaid
flowchart LR
  subgraph Host["서버 호스트"]
    direction TB
    U["uvicorn :8000<br/>(FastAPI)"]
    D[("frontend/dist/<br/>index.html · assets/*")]
    M[("backend/models/<br/>*.h5")]
    G["GPU (선택)"]
    U --> D
    U --> M
    U -.uses.-> G
  end

  Client["원격 클라이언트"] <-->|HTTP| U
```

프론트를 `npm run build`로 생성한 정적 자산을 동일한 uvicorn이 서빙하므로 CORS·역방향 프록시 없이 단일 포트로 운영 가능하다.
