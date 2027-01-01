from functools import lru_cache
import json
import os
from pathlib import Path

import numpy as np


class OCR:
    def __init__(self, config):
        self.config = config
        for key in ("detector", "recognizer"):
            if not Path(config[key]).is_dir():
                raise FileNotFoundError(f"Missing local OCR model: {config[key]}")
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        from paddleocr import PaddleOCR

        self.pipeline = PaddleOCR(
            text_detection_model_name="PP-OCRv5_mobile_det",
            text_detection_model_dir=config["detector"],
            text_recognition_model_name="latin_PP-OCRv5_mobile_rec",
            text_recognition_model_dir=config["recognizer"],
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            device="cpu",
            enable_mkldnn=False,
        )

    def __call__(self, image):
        result = next(iter(self.pipeline.predict(np.asarray(image)[:, :, ::-1].copy())))
        regions = []
        for text, score, box in zip(result["rec_texts"], result["rec_scores"], result["rec_boxes"]):
            x1, y1, x2, y2 = map(int, box)
            bbox = [max(0, x1), max(0, y1), min(image.width, x2), min(image.height, y2)]
            if (text.strip() and score >= self.config["confidence"]
                    and bbox[0] < bbox[2] and bbox[1] < bbox[3]):
                regions.append({"text": text, "confidence": float(score), "bbox": bbox})
        return regions


def cache_manifest(rows, target, config):
    from PIL import Image

    engine = OCR(config)
    @lru_cache(maxsize=128)
    def cached_regions(path):
        with Image.open(path) as image:
            return engine(image.convert("RGB"))

    target = Path(target).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_suffix(target.suffix + ".tmp")
    try:
        with pending.open("w") as output:
            for row in rows:
                image_path = Path(row["image"])
                row["image"] = os.path.relpath(image_path, target.parent)
                row["ocr"] = cached_regions(image_path)
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)
