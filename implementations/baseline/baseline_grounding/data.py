import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import normalize, pil_to_tensor


@dataclass
class Letterbox:
    width: int
    height: int
    size: int

    def __post_init__(self):
        scale = self.size / max(self.width, self.height)
        self.w = max(1, round(self.width * scale))
        self.h = max(1, round(self.height * scale))
        self.left = (self.size - self.w) // 2
        self.top = (self.size - self.h) // 2

    def encode(self, xy):
        return (xy[0] * self.w / self.width + self.left,
                xy[1] * self.h / self.height + self.top)

    def decode(self, xy):
        return (min(self.width - 1, max(0., (xy[0] - self.left) * self.width / self.w)),
                min(self.height - 1, max(0., (xy[1] - self.top) * self.height / self.h)))

    def image(self, image):
        canvas = Image.new("RGB", (self.size, self.size), (124, 116, 104))
        canvas.paste(image.resize((self.w, self.h), Image.Resampling.BILINEAR),
                     (self.left, self.top))
        return normalize(pil_to_tensor(canvas).float() / 255,
                         (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

    def mask(self):
        starts = torch.arange(0, self.size, 8)
        return ((starts[:, None] < self.top + self.h)
                & (starts[:, None] + 8 > self.top)
                & (starts < self.left + self.w)
                & (starts + 8 > self.left))

    def cells(self, box):
        x1, y1 = self.encode(box[:2])
        x2, y2 = self.encode(box[2:])
        n = self.size // 8
        return (slice(max(0, math.floor(y1 / 8)), min(n, math.ceil(y2 / 8))),
                slice(max(0, math.floor(x1 / 8)), min(n, math.ceil(x2 / 8))))


def read_manifest(path):
    path = Path(path).resolve()
    with path.open() as source:
        for line in source:
            if line.strip():
                row = json.loads(line)
                row["image"] = str(path.parent / row["image"])
                yield row


class GroundingDataset(torch.utils.data.Dataset):
    def __init__(self, manifest, size, use_ocr):
        self.manifest = Path(manifest).resolve()
        self.offsets = []
        with self.manifest.open("rb") as source:
            offset = source.tell()
            while line := source.readline():
                if line.strip():
                    self.offsets.append(offset)
                offset = source.tell()
        if not self.offsets:
            raise ValueError(f"Empty manifest: {manifest}")
        self.size = size
        self.use_ocr = use_ocr

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        with self.manifest.open("rb") as source:
            source.seek(self.offsets[index])
            row = json.loads(source.readline())
        row["image"] = str(self.manifest.parent / row["image"])
        with Image.open(row["image"]) as source:
            image = source.convert("RGB")
        transform = Letterbox(*image.size, self.size)
        box = row.get("bbox_xyxy", row.get("bbox"))
        if any(row.get(key, value) != value for key, value in
               (("image_width", image.width), ("image_height", image.height))):
            raise ValueError(f"Image dimensions differ from manifest for {row['image']}")
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height):
            raise ValueError(f"Invalid bbox for {row['image']}: {box}")
        point = row.get("point_xy", row.get("point", ((x1 + x2) / 2, (y1 + y2) / 2)))
        if not (x1 <= point[0] <= x2 and y1 <= point[1] <= y2
                and point[0] < image.width and point[1] < image.height):
            raise ValueError(f"Invalid target point for {row['image']}: {point}")
        target = torch.tensor(transform.encode(point), dtype=torch.float64) / 8
        u, v = target.long().tolist()
        if not (0 <= u < self.size // 8 and 0 <= v < self.size // 8 and transform.mask()[v, u]):
            raise ValueError(f"Target falls outside feature mask for {row['image']}: {point}")
        instruction = row.get("instruction_vi", row.get("instruction"))
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError(f"Missing Vietnamese instruction for {row['image']}")
        return {
            **row, "bbox": box, "point": point, "instruction": instruction,
            "categories": row.get("instruction_types", row.get("categories")),
            "pixels": transform.image(image), "transform": transform,
            "ocr": row["ocr"] if self.use_ocr else [],
            "target": target,
        }


def collate(samples):
    return samples
