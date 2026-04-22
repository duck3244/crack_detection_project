from typing import Literal, Optional

from pydantic import BaseModel


class PredictionData(BaseModel):
    label: Literal["crack", "no_crack"]
    has_crack: bool
    raw_score: float
    confidence: float
    threshold_used: float


class BatchItemResult(BaseModel):
    index: int
    filename: str
    status: Literal["ok", "error"]
    data: Optional[PredictionData] = None
    error: Optional[str] = None


class BatchPredictResponse(BaseModel):
    results: list[BatchItemResult]


class ModelInfoResponse(BaseModel):
    threshold: float
    img_height: int
    img_width: int
