import argparse
from collections import defaultdict
from contextlib import nullcontext
import json
from pathlib import Path
import platform
import random
import time
import tomllib

import psutil
from PIL import Image
import torch
from torch.utils.data import DataLoader, Subset

from .data import GroundingDataset, Letterbox, collate, read_manifest
from .model import Grounder, decode, loss
from .ocr import OCR, cache_manifest


ROOT = Path(__file__).resolve().parents[1]


def configuration(path):
    with Path(path).open("rb") as file:
        config = tomllib.load(file)
    for section, keys in (("model", ("vision_weights", "text_model")),
                          ("ocr", ("detector", "recognizer"))):
        for key in keys:
            if key in config[section]:
                config[section][key] = str(ROOT / config[section][key])
    size = config["model"]["resolution"]
    if size < 32 or size % 32:
        raise ValueError("Resolution must be a positive multiple of 32")
    return config


def loader(path, config, shuffle=False, limit=0):
    model = config["model"]
    dataset = GroundingDataset(path, model["resolution"], model["ocr"])
    training = config["training"]
    if 0 < limit < len(dataset):
        indices = random.Random(training["seed"]).sample(range(len(dataset)), limit)
        dataset = Subset(dataset, sorted(indices))
    workers = training.get("workers", 0)
    return DataLoader(dataset, batch_size=training["batch_size"], shuffle=shuffle,
                      collate_fn=collate, num_workers=workers, persistent_workers=workers > 0)


@torch.inference_mode()
def evaluate(model, batches):
    model.eval()
    groups = defaultdict(list)
    screenshots = defaultdict(lambda: [0, 0])
    for samples in batches:
        for sample, (x, y) in zip(samples, decode(model(samples), samples)):
            x1, y1, x2, y2 = sample["bbox"]
            hit = x1 <= x <= x2 and y1 <= y <= y2
            groups["overall"].append(hit)
            image = sample.get("image_hash", sample["image"])
            screenshots[image][0] += hit
            screenshots[image][1] += 1
            categories = sample.get("categories") or ["unknown"]
            for category in set(categories):
                groups[f"category/{category}"].append(hit)
            groups[f"platform/{sample.get('platform', 'unknown')}"].append(hit)
            area = (x2 - x1) * (y2 - y1)
            size = "small" if area < 32**2 else "medium" if area < 96**2 else "large"
            groups[f"size/{size}"].append(hit)
    report = {group: {"point_accuracy": sum(values) / len(values), "count": len(values)}
              for group, values in groups.items()}
    report["overall"]["screenshot_macro_accuracy"] = (
        sum(hits / total for hits, total in screenshots.values()) / len(screenshots)
    )
    report["overall"]["screenshot_count"] = len(screenshots)
    return report


def train(args, config, device):
    started = time.monotonic()
    train_config = config["training"]
    minutes = train_config.get("training_minutes", 0)
    deadline = started + minutes * 60 if minutes else float("inf")
    amp = train_config.get("fp16", False)
    if amp and device.type != "cuda":
        raise ValueError("FP16 training requires CUDA")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    random.seed(train_config["seed"])
    torch.manual_seed(train_config["seed"])
    radius = train_config.get("gaussian_radius", 6)
    sigma = train_config.get("gaussian_sigma", 2.0)
    if radius < 0 or sigma <= 0:
        raise ValueError("Gaussian radius must be nonnegative and sigma must be positive")
    batches = loader(args.train, config, shuffle=True, limit=train_config.get("train_limit", 0))
    validation = loader(args.validation, config, limit=train_config.get("validation_limit", 0))
    print(json.dumps({"train_examples": len(batches.dataset),
                      "validation_examples": len(validation.dataset),
                      "steps_per_epoch": len(batches), "device": str(device), "fp16": amp}),
          flush=True)
    model = Grounder(config["model"], pretrained=not args.random_init).to(device)
    frozen = [module for name, module in (("vision", model.vision), ("text", model.text))
              if train_config[f"freeze_{name}"]]
    if args.random_init and frozen:
        raise ValueError("Random initialization requires both encoders to be unfrozen")
    for module in frozen:
        module.requires_grad_(False)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=train_config["learning_rate"])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    best = -1
    for epoch in range(1, train_config["epochs"] + 1):
        model.train()
        for module in frozen:
            module.eval()
        total = 0.
        seen = 0
        for samples in batches:
            if time.monotonic() >= deadline:
                break
            optimizer.zero_grad(set_to_none=True)
            precision = torch.autocast("cuda", dtype=torch.float16) if amp else nullcontext()
            with precision:
                heatmap, offsets, valid = model(samples)
            objective = loss((heatmap.float(), offsets.float(), valid), samples, radius, sigma)
            scaler.scale(objective).backward()
            scaler.step(optimizer)
            scaler.update()
            seen += len(samples)
            total += objective.detach().item() * len(samples)
        if not seen:
            if best < 0:
                raise RuntimeError("Time budget expired before the first training batch")
            break
        report = evaluate(model, validation)
        accuracy = report["overall"]["point_accuracy"]
        print(json.dumps({"epoch": epoch, "loss": total / seen, "trained_examples": seen,
                          "elapsed_seconds": round(time.monotonic() - started),
                          "validation": report}), flush=True)
        if accuracy > best:
            temp = output.with_suffix(output.suffix + ".tmp")
            torch.save({"state": model.state_dict(), "model": config["model"],
                        "epoch": epoch, "validation": report}, temp)
            temp.replace(output)
            best = accuracy
        if time.monotonic() >= deadline:
            break


def load_model(args, config, device):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    recorded = checkpoint["model"]
    current = config["model"]
    if any(recorded[key] != current[key] for key in ("resolution", "text_length", "spatial", "ocr", "context")):
        raise ValueError("Configuration does not match the checkpoint architecture")
    model = Grounder(current).to(device)
    model.load_state_dict(checkpoint["state"])
    return model.eval()


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def predict(args, config, model, device):
    ocr = OCR(config["ocr"]) if config["model"]["ocr"] else None
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    transform = Letterbox(*image.size, config["model"]["resolution"])
    measurements = []
    for step in range(args.warmup + args.repeat):
        start = time.perf_counter()
        regions = ocr(image) if ocr else []
        ocr_end = time.perf_counter()
        sample = {"pixels": transform.image(image), "transform": transform,
                  "instruction": args.instruction, "ocr": regions}
        x, y = decode(model([sample]), [sample])[0]
        synchronize(device)
        if step >= args.warmup:
            measurements.append(((time.perf_counter() - start) * 1000, (ocr_end - start) * 1000))
    print(json.dumps({"point": [x, y], "device": str(device), "host": platform.platform(),
                      "precision": str(next(model.parameters()).dtype), "batch_size": 1,
                      "resolution": transform.size, "warmup": args.warmup, "runs": len(measurements),
                      "mean_ms": sum(total for total, _ in measurements) / len(measurements),
                      "ocr_mean_ms": sum(ms for _, ms in measurements) / len(measurements),
                      "grounder_parameters": sum(p.numel() for p in model.parameters()),
                      "checkpoint_bytes": Path(args.checkpoint).stat().st_size,
                      "process_rss_bytes": psutil.Process().memory_info().rss,
                      "cuda_torch_peak_allocated_bytes": (
                          torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
                      )}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=ROOT / "configs/baseline.toml")
    parser.add_argument("--device", default="auto")
    sub = parser.add_subparsers(dest="command", required=True)
    cache = sub.add_parser("cache-ocr")
    cache.add_argument("manifest")
    cache.add_argument("output")
    cache.add_argument("--cache-dir", type=Path)
    training = sub.add_parser("train")
    training.add_argument("--train", required=True)
    training.add_argument("--validation", required=True)
    training.add_argument("--output", required=True)
    training.add_argument("--random-init", action="store_true")
    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("checkpoint")
    evaluation.add_argument("manifest")
    prediction = sub.add_parser("predict")
    prediction.add_argument("checkpoint")
    prediction.add_argument("image")
    prediction.add_argument("instruction")
    prediction.add_argument("--repeat", type=int, default=1)
    prediction.add_argument("--warmup", type=int, default=0)
    args = parser.parse_args()
    config = configuration(args.config)
    if args.command == "cache-ocr":
        cache_manifest(read_manifest(args.manifest), args.output, config["ocr"], args.cache_dir)
        return
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_name)
    if args.command == "train":
        train(args, config, device)
        return
    if args.command == "predict" and (args.repeat < 1 or args.warmup < 0):
        parser.error("--repeat must be positive and --warmup must be nonnegative")
    model = load_model(args, config, device)
    if args.command == "evaluate":
        print(json.dumps(evaluate(model, loader(args.manifest, config)), indent=2))
    else:
        predict(args, config, model, device)


if __name__ == "__main__":
    main()
