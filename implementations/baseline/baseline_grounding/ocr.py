from functools import lru_cache
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path

import numpy as np

from .dataset_io import atomic_file, stable_hash, write_json, write_row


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


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cache_manifest(rows, target, config, cache_dir=None):
    from PIL import Image

    target = Path(target).resolve()
    cache_dir = Path(cache_dir) if cache_dir else target.parent / "ocr-cache"
    signatures = {}
    for role in ("detector", "recognizer"):
        directory = Path(config[role])
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        signatures[role] = [(str(path.relative_to(directory)), file_hash(path))
                            for path in sorted(directory.rglob("*")) if path.is_file()]
    profile = stable_hash("ocr-v1", signatures, config["confidence"],
                          {package: version(package) for package in ("paddleocr", "paddlepaddle", "paddlex")})
    engine = None

    @lru_cache(maxsize=128)
    def cached_regions(path):
        nonlocal engine
        image_hash = file_hash(path)
        key = stable_hash(image_hash, profile)
        entry = cache_dir / "entries" / f"{key}.json"
        if entry.is_file():
            return json.loads(entry.read_text(encoding="utf-8"))
        if engine is None:
            engine = OCR(config)
        try:
            with Image.open(path) as image:
                regions = engine(image.convert("RGB"))
            error = None
        except (ValueError, RuntimeError, OSError, StopIteration) as exception:
            regions = []
            error = f"{type(exception).__name__}: {exception}"
        result = {"key": key, "image_hash": image_hash, "profile": profile, "ocr": regions, "error": error}
        write_json(entry, result)
        return result

    seen = set()
    covered = failed = count = 0
    with atomic_file(target) as output, atomic_file(target.with_suffix(".coverage.jsonl")) as report:
        for row in rows:
            image_path = Path(row["image"])
            cached = cached_regions(image_path)
            row["image"] = os.path.relpath(image_path, target.parent)
            row["ocr"] = cached["ocr"]
            row["ocr_status"] = "failed" if cached["error"] else "ok"
            write_row(output, row)
            count += 1
            if cached["key"] not in seen:
                seen.add(cached["key"])
                covered += bool(cached["ocr"])
                failed += bool(cached["error"])
                write_row(report, cached)
    write_json(target.with_suffix(".coverage.json"), {
        "profile": profile, "samples": count, "screenshots": len(seen),
        "screenshots_with_text": covered, "ocr_failures": failed,
    })
