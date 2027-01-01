"""Convert paired original and Vietnamese MolmoPoint-GUISyn Parquet shards."""

import argparse
import hashlib
from io import BytesIO
import itertools
import json
from pathlib import Path

from PIL import Image
import pyarrow.parquet as pq


def rows(path, columns):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=columns):
        yield from batch.to_pylist()


def export(original, translated, output, split):
    shards = sorted(original.glob(f"*/{split}/*.parquet"))
    if not shards:
        raise ValueError(f"No platform/{split}/*.parquet shards in {original}")
    output.mkdir(parents=True, exist_ok=False)
    images = output / "images"
    images.mkdir()
    with (output / "manifest.jsonl").open("w") as manifest:
        for shard in shards:
            relative = shard.relative_to(original)
            screenshots = rows(shard, ["id", "image"])
            annotations = rows(translated / relative, ["id", "annotation"])
            for screenshot, vietnamese in itertools.zip_longest(screenshots, annotations):
                if screenshot is None or vietnamese is None or screenshot["id"] != vietnamese["id"]:
                    raise ValueError(f"Screenshot/translation ID mismatch in {relative}")
                image_id = str(screenshot["id"])
                raw = screenshot["image"]["bytes"]
                with Image.open(BytesIO(raw)) as image:
                    width, height = image.size
                name = "images/" + hashlib.sha256(raw).hexdigest() + ".img"
                image_file = output / name
                if not image_file.exists():
                    image_file.write_bytes(raw)
                for region in vietnamese["annotation"]:
                    x, y = region["x_center"], region["y_center"]
                    half_w, half_h = region["width"] / 2, region["height"] / 2
                    if not (0 <= x < width and 0 <= y < height and half_w > 0 and half_h > 0):
                        continue
                    box = [max(0, x - half_w), max(0, y - half_h),
                           min(width, x + half_w), min(height, y + half_h)]
                    for instruction in region["intent"]:
                        if instruction and instruction.strip():
                            row = {"id": image_id, "image": name, "bbox": box,
                                   "point": [x, y], "instruction": instruction,
                                   "platform": relative.parts[0]}
                            manifest.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("translated", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", required=True)
    args = parser.parse_args()
    export(args.original, args.translated, args.output, args.split)


if __name__ == "__main__":
    main()
