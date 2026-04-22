import matplotlib

matplotlib.use("Agg")  # headless backend — must run before any pyplot import elsewhere

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.inference import get_predictor, init_predictor, warmup
from app.schemas import BatchPredictResponse, ModelInfoResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("crack_api")

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
MODEL_PATH = BACKEND_DIR / "models" / "crack_detection_model.h5"
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

MAX_FILES_PER_BATCH = 50
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024
ALLOWED_MIME = {"image/jpeg", "image/jpg", "image/png"}

inference_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model file not found: {MODEL_PATH}")
    predictor = init_predictor(str(MODEL_PATH))
    warmup(predictor)
    yield


app = FastAPI(title="Crack Detection API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/model/info", response_model=ModelInfoResponse)
async def model_info() -> ModelInfoResponse:
    predictor = get_predictor()
    return ModelInfoResponse(
        threshold=float(predictor.threshold),
        img_height=predictor.img_height,
        img_width=predictor.img_width,
    )


@app.post("/api/predict/batch", response_model=BatchPredictResponse)
async def predict_batch(files: List[UploadFile] = File(...)) -> BatchPredictResponse:
    if not files:
        raise HTTPException(status_code=400, detail="no_files")
    if len(files) > MAX_FILES_PER_BATCH:
        raise HTTPException(
            status_code=413,
            detail=f"too_many_files: max {MAX_FILES_PER_BATCH}",
        )

    pre_errors: list[dict] = []
    valid: list[tuple[int, str, bytes]] = []  # (original_index, filename, bytes)

    for idx, f in enumerate(files):
        name = f.filename or f"file_{idx}"
        if f.content_type not in ALLOWED_MIME:
            pre_errors.append({
                "index": idx,
                "filename": name,
                "status": "error",
                "error": f"invalid_mime:{f.content_type}",
            })
            continue
        data = await f.read()
        if len(data) == 0:
            pre_errors.append({
                "index": idx,
                "filename": name,
                "status": "error",
                "error": "empty_file",
            })
            continue
        if len(data) > MAX_FILE_SIZE_BYTES:
            pre_errors.append({
                "index": idx,
                "filename": name,
                "status": "error",
                "error": "file_too_large",
            })
            continue
        valid.append((idx, name, data))

    predictor = get_predictor()
    items = [(name, data) for _, name, data in valid]

    loop = asyncio.get_running_loop()
    async with inference_lock:
        predict_results = await loop.run_in_executor(
            None, predictor.predict_bytes_batch, items
        )

    for (orig_idx, _, _), result in zip(valid, predict_results):
        result["index"] = orig_idx

    combined = pre_errors + list(predict_results)
    combined.sort(key=lambda r: r["index"])
    return BatchPredictResponse(results=combined)


if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def spa_fallback(full_path: str):
        if full_path.startswith(("api/", "docs", "openapi.json", "redoc")):
            raise HTTPException(status_code=404)
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        index = FRONTEND_DIST / "index.html"
        if index.exists():
            return FileResponse(index)
        raise HTTPException(status_code=404)
else:
    logger.warning("frontend/dist not found — SPA will not be served. Run `npm run build` in frontend/.")
