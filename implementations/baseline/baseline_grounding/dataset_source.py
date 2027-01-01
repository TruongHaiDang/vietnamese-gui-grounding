"""Read source shards incrementally and stage validated screenshot annotations."""

import hashlib
from io import BytesIO
import itertools
import json
import math
from pathlib import Path

from PIL import Image
import pyarrow.parquet as pq

from .dataset_io import atomic_file, stable_hash, write_row


PLATFORMS = {"desktop", "mobile", "web"}
UPSTREAM = {"train": "train", "validation": "val", "val": "val", "test": "test"}
COORDINATES = ("x_center", "y_center", "width", "height")


def batches(path, columns):
    file = pq.ParquetFile(path)
    for batch in file.iter_batches(batch_size=8, columns=columns):
        yield from batch.to_pylist()


def source_shards(root):
    shards = []
    for path in sorted(root.glob("*/*.parquet")) + sorted(root.glob("*/*/*.parquet")):
        relative = path.relative_to(root)
        platform = relative.parts[0]
        split = relative.parts[1] if len(relative.parts) == 3 else path.name.split("-")[0]
        if platform in PLATFORMS and split in UPSTREAM:
            shards.append((relative, platform, split))
    if not shards:
        raise ValueError(f"No MolmoPoint-GUISyn Parquet shards in {root}")
    return shards


def coordinate_box(region, width, height):
    values = [region.get(key) for key in COORDINATES]
    if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in values):
        return None, "nonfinite_coordinates"
    x, y, w, h = values
    if w <= 0 or h <= 0:
        return None, "nonpositive_size"
    if not (0 <= x < width and 0 <= y < height):
        return None, "center_outside_image"
    raw = [x - w / 2, y - h / 2, x + w / 2, y + h / 2]
    box = [max(0, raw[0]), max(0, raw[1]), min(width, raw[2]), min(height, raw[3])]
    if box[0] >= box[2] or box[1] >= box[3]:
        return None, "empty_intersection"
    return (box, [x, y]), "clipped_box" if box != raw else None


class InvalidScreenshot(ValueError):
    pass


def decode_screenshot(row, platform, output):
    try:
        with Image.open(BytesIO(row["image"]["bytes"])) as source:
            image = source.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError, KeyError, TypeError) as error:
        raise InvalidScreenshot(str(error)) from error
    width, height = image.size
    digest = hashlib.sha256(f"{width}x{height}:".encode())
    digest.update(image.tobytes())
    image_hash = digest.hexdigest()
    pixels = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
    perceptual = sum((pixels[row * 9 + col] > pixels[row * 9 + col + 1]) << (row * 8 + col)
                     for row in range(8) for col in range(8))
    relative = Path("images") / platform / f"{image_hash}.png"
    # The global deduplication pass chooses one path. Only write one copy even across subsets.
    for other in sorted(PLATFORMS):
        candidate = Path("images") / other / relative.name
        if (output / candidate).is_file():
            relative = candidate
            break
    else:
        with atomic_file(output / relative, binary=True) as stream:
            image.save(stream, format="PNG")
    return relative.as_posix(), image_hash, f"{perceptual:016x}", width, height


def stage_shard(path, translated, output, relative, platform, split, revision):
    source = path / relative
    paired = translated / relative if translated else None
    if not source.is_file() or (paired is not None and not paired.is_file()):
        raise FileNotFoundError(paired or source)
    fingerprint = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns)
                   for p in (source, paired) if p is not None]
    stage = output / "cache" / "shards" / (stable_hash("stage-v2", fingerprint, revision) + ".jsonl")
    if stage.is_file():
        return stage
    columns = pq.ParquetFile(source).schema_arrow.names
    originals = batches(source, ["id", "image", "annotation"] + (["metadata"] if "metadata" in columns else []))
    translations = batches(paired, ["id", "annotation"]) if paired is not None else None
    pairs = itertools.zip_longest(originals, translations) if translations else ((row, None) for row in originals)
    with atomic_file(stage) as stream:
        for row, vi in pairs:
            if row is None or (paired is not None and (vi is None or vi["id"] != row["id"])):
                raise ValueError(f"Screenshot/translation ID mismatch in {relative}")
            annotations = row["annotation"] or []
            item = {"image_id": f"{platform}:{row['id']}", "platform": platform, "source_split": split,
                    "source_shard": str(relative), "raw_elements": len(annotations),
                    "raw_intents": sum(len(region.get("intent") or []) for region in annotations)}
            try:
                image, image_hash, dhash, width, height = decode_screenshot(row, platform, output)
            except InvalidScreenshot:
                write_row(stream, {**item, "error": "invalid_screenshot"})
                continue
            try:
                metadata = json.loads(row.get("metadata") or "{}")
                context = metadata.get("context") if isinstance(metadata, dict) else None
            except (ValueError, TypeError):
                context = None
            if not isinstance(context, str) or not context.strip():
                context = None
            if vi is not None and len(vi["annotation"] or []) != len(annotations):
                raise ValueError(f"Element count mismatch for {item['image_id']}")
            elements, issues = [], []
            for index, region in enumerate(annotations):
                coords, reason = coordinate_box(region, width, height)
                if reason:
                    issues.append({"element_index": index, "reason": reason})
                if coords is None:
                    continue
                source_intents = region.get("intent") or []
                vi_intents = None
                if vi is not None:
                    other = vi["annotation"][index]
                    vi_intents = other.get("intent") or []
                    if (any(region.get(key) != other.get(key) for key in COORDINATES)
                            or len(vi_intents) != len(source_intents)):
                        raise ValueError(f"Annotation alignment mismatch for {item['image_id']}:{index}")
                elements.append({"index": index, "name": region.get("name"), "box": coords[0],
                                 "point": coords[1], "en": source_intents, "vi": vi_intents})
            write_row(stream, {**item, "image": image, "image_hash": image_hash, "dhash": dhash,
                               "image_width": width, "image_height": height, "context": context,
                               "elements": elements, "issues": issues})
    return stage

