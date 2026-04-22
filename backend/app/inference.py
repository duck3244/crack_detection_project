import logging
from typing import Optional

import numpy as np
import tensorflow as tf

from predictor import CrackPredictor

logger = logging.getLogger(__name__)

_predictor: Optional[CrackPredictor] = None


def init_predictor(model_path: str, threshold: float = 0.5) -> CrackPredictor:
    global _predictor
    if _predictor is not None:
        return _predictor
    logger.info("Loading Keras model from %s", model_path)
    model = tf.keras.models.load_model(model_path, compile=False)
    _predictor = CrackPredictor(model, threshold=threshold)
    return _predictor


def get_predictor() -> CrackPredictor:
    if _predictor is None:
        raise RuntimeError("Predictor not initialized. Call init_predictor first.")
    return _predictor


def warmup(predictor: CrackPredictor) -> None:
    dummy = np.zeros((1, predictor.img_height, predictor.img_width, 3), dtype=np.float32)
    predictor.model.predict(dummy, verbose=0)
    logger.info("Warmup prediction completed")
