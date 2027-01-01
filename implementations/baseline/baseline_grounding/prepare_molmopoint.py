"""Prepare pinned MolmoPoint-GUISyn screenshots and bilingual manifests."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
import heapq
import json
from pathlib import Path
import random
import re
import tomllib

from PIL import Image, ImageDraw

from .dataset_io import atomic_file, read_jsonl, stable_hash, write_json, write_row
from .dataset_source import UPSTREAM, source_shards, stage_shard
from .dataset_translation import load_translations, normalized, translation_issues, translation_key


ROOT = Path(__file__).resolve().parents[1]

def choose_splits(screenshots, settings):
    parent = {row["image_id"]: row["image_id"] for row in screenshots}
    seen = {}

    def root(key):
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for row in screenshots:
        key = row["image_id"]
        tokens = [("hash", row["image_hash"])]
        if settings["group_context"] and row["context"]:
            tokens.append(("context", normalized(row["context"])))
        for token in tokens:
            first = seen.setdefault(token, key)
            a, b = sorted((root(key), root(first)))
            parent[b] = a

    groups = defaultdict(list)
    for row in screenshots:
        groups[root(row["image_id"])].append(row)
    available = {UPSTREAM[row["source_split"]] for row in screenshots}
    assignments = {}
    for group, members in sorted(groups.items()):
        official = {UPSTREAM[row["source_split"]] for row in members}
        heldout = official & {"test", "val"}
        if heldout:
            # Matching train examples are dropped. Preserve the official held-out designation.
            split = "test" if "test" in heldout else "val"
        else:
            draw = int(stable_hash(settings["seed"], group)[:16], 16) / 2**64
            val = settings["validation_fraction"] if "val" not in available else 0
            test = settings["test_fraction"] if "test" not in available else 0
            split = "val" if draw < val else "test" if draw < val + test else "train"
        for row in members:
            origin = UPSTREAM[row["source_split"]]
            assignments[row["image_id"]] = (group, split if not heldout or origin == split else None)
    return assignments


def stable_sample(items, limit, seed, key):
    if not limit or len(items) <= limit:
        return items
    rng = random.Random(stable_hash(seed, key))
    return [items[index] for index in sorted(rng.sample(range(len(items)), limit))]


def screenshot_candidates(row, translation_cache, versions, reject, requests, requested):
    records = []
    targets = defaultdict(set)
    context = [row["platform"], row["context"]]
    for element in row["elements"]:
        for index, source in enumerate(element["en"]):
            sample_id = f"{row['image_id']}:{element['index']}:{index}"
            if not isinstance(source, str) or not source.strip():
                reject(sample_id, "empty_source")
                continue
            source = source.strip()
            targets["en", normalized(source)].add(tuple(element["box"]))
            hint = [*context, element["name"]]
            key = translation_key(source, hint)
            entry = translation_cache.get(key)
            if entry is None and element["vi"] is not None:
                entry = {"instruction_vi": element["vi"][index], **versions}
                if key not in requested:
                    write_row(requests["cache"], {"translation_key": key, "instruction_en": source,
                                                 "context": hint, **entry})
            if entry is None:
                if key not in requested:
                    write_row(requests["pending"], {"translation_key": key, "instruction_en": source,
                                                   "context": hint})
                requested.add(key)
                reject(sample_id, "missing_translation")
                continue
            requested.add(key)
            target = entry["instruction_vi"]
            checks = translation_issues(source, target)
            status = entry.get("status", "unreviewed")
            if status == "rejected" or "empty_translation" in checks or (checks and status != "approved"):
                reject(sample_id, "translation_rejected" if status == "rejected" else "translation_review",
                       translation_key=key, instruction_en=source, instruction_vi=target, checks=checks)
                continue
            records.append({"sample_id": sample_id, "image_id": row["image_id"],
                            "image_hash": row["image_hash"], "image": "../" + row["image"],
                            "platform": row["platform"], "source_split": row["source_split"],
                            "source_shard": row["source_shard"], "source_context": row["context"],
                            "element_name": element["name"], "instruction_en": source,
                            "instruction_vi": target.strip(), "bbox_xyxy": element["box"],
                            "point_xy": element["point"], "image_width": row["image_width"],
                            "image_height": row["image_height"], "translation_key": key,
                            "translator_version": entry["translator_version"],
                            "prompt_version": entry["prompt_version"], "translation_status": status,
                            "instruction_types": entry.get("instruction_types", [])})
    for record in records:
        targets["vi", normalized(record["instruction_vi"])].add(tuple(record["bbox_xyxy"]))
    accepted = defaultdict(list)
    deduplicated = set()
    for record in records:
        box = tuple(record["bbox_xyxy"])
        en, vi = normalized(record["instruction_en"]), normalized(record["instruction_vi"])
        if len(targets["en", en]) > 1 or len(targets["vi", vi]) > 1:
            reject(record["sample_id"], "ambiguous_instruction")
        elif (box, vi) in deduplicated:
            reject(record["sample_id"], "duplicate_instruction")
        else:
            deduplicated.add((box, vi))
            accepted[record["sample_id"].rsplit(":", 1)[0]].append(record)
    return accepted


def prepare(args, config):
    settings = config["processing"]
    versions = {"translator_version": args.translator_version, "prompt_version": args.prompt_version}
    if args.translated and not all(versions.values()):
        raise ValueError("Paired translations require --translator-version and --prompt-version")
    if any(not 0 <= settings[key] < 1 for key in ("validation_fraction", "test_fraction")):
        raise ValueError("Split fractions must be in [0, 1)")
    if settings["validation_fraction"] + settings["test_fraction"] >= 1:
        raise ValueError("Split fractions must leave room for training")
    for key in ("max_elements_per_image", "max_intents_per_element", "max_train_per_platform", "audit_per_stratum"):
        if settings[key] < 0:
            raise ValueError(f"{key} must be nonnegative")
    output = args.output.resolve()
    if args.translations and args.translations.resolve() in {
        output / "cache/paired_translations.jsonl", output / "cache/translation_requests.jsonl",
    }:
        raise ValueError("Keep the reviewed translation cache separate from generated JSONL outputs")
    cache = load_translations(args.translations)
    stages = [stage_shard(args.original, args.translated, output, relative, platform, split,
                          config["source"]["revision"])
              for relative, platform, split in source_shards(args.original)]
    stats = defaultdict(Counter)
    screenshots, groups_by_dhash = [], defaultdict(list)
    unique_ids = set()
    selected_hashes = set()
    for stage in stages:
        for row in read_jsonl(stage):
            bucket = stats[f"{row['platform']}/{row['source_split']}"]
            bucket.update(raw_screenshots=1, raw_elements=row["raw_elements"], raw_intents=row["raw_intents"])
            if "error" in row:
                continue
            if row["image_id"] in unique_ids:
                raise ValueError(f"Repeated upstream screenshot ID: {row['image_id']}")
            unique_ids.add(row["image_id"])
            info = {key: row[key] for key in ("image_id", "platform", "source_split", "image_hash", "context")}
            screenshots.append(info)
            groups_by_dhash[row["dhash"]].append(info)
            bucket["valid_screenshots"] += 1
            bucket[f"image_dimensions/{row['image_width']}x{row['image_height']}"] += 1
    assignments = choose_splits(screenshots, settings)
    limit = settings["max_train_per_platform"]
    train_samples = defaultdict(list)
    requested = set()
    reasons = Counter()
    retained_images, retained_elements = defaultdict(set), defaultdict(set)
    audit = defaultdict(list)
    retained_groups = {}
    with ExitStack() as stack:
        def open_output(name):
            return stack.enter_context(atomic_file(output / name))

        manifests = {key: open_output(f"manifests/{key}.jsonl") for key in ("train", "val", "test")}
        rejects = open_output("reports/rejected.jsonl")
        audit_output = open_output("reports/translation_audit.jsonl")
        near = open_output("reports/perceptual_review.jsonl")
        requests = {"pending": open_output("cache/translation_requests.jsonl"),
                    "cache": open_output("cache/paired_translations.jsonl")}
        for dhash, members in sorted(groups_by_dhash.items()):
            if len({member["image_hash"] for member in members}) > 1:
                write_row(near, {"dhash": dhash, "image_ids": [member["image_id"] for member in members]})

        def keep(record, split):
            group = record["split_group"]
            if retained_groups.setdefault(group, split) != split:
                raise RuntimeError(f"Split group leaked: {group}")
            write_row(manifests[split], record)
            key = f"{record['platform']}/{split}"
            stats[key]["retained_intents"] += 1
            retained_images[key].add(record["image_id"])
            retained_elements[key].add(record["sample_id"].rsplit(":", 1)[0])
            x1, y1, x2, y2 = record["bbox_xyxy"]
            area = (x2 - x1) * (y2 - y1)
            size = "small" if area < 32**2 else "medium" if area < 96**2 else "large"
            stats[key][f"target_size/{size}"] += 1
            stats[key][f"translation/{record['translation_status']}"] += 1
            for category in set(record["instruction_types"] or ["unknown"]):
                stats[key][f"category/{category}"] += 1
                quota = settings["audit_per_stratum"]
                if quota:
                    heap = audit[key, category]
                    rank = -int(stable_hash("audit", settings["seed"], record["sample_id"]), 16)
                    entry = (rank, record["sample_id"], record)
                    if len(heap) < quota:
                        heapq.heappush(heap, entry)
                    elif entry > heap[0]:
                        heapq.heapreplace(heap, entry)

        for stage in stages:
            for row in read_jsonl(stage):
                image_id = row["image_id"]

                def reject(sample_id, reason, **details):
                    reasons[reason] += 1
                    bucket = f"{row['platform']}/{row['source_split']}"
                    stats[bucket][f"issue/{reason}"] += 1
                    write_row(rejects, {"sample_id": sample_id, "image_id": image_id,
                                        "reason": reason, **details})

                if "error" in row:
                    reject(image_id, row["error"])
                    continue
                group, split = assignments[image_id]
                if split is None:
                    reject(image_id, "upstream_split_conflict")
                    continue
                if row["image_hash"] in selected_hashes:
                    reject(image_id, "duplicate_screenshot")
                    continue
                selected_hashes.add(row["image_hash"])
                for issue in row["issues"]:
                    reject(f"{image_id}:{issue['element_index']}", issue["reason"])
                eligible = screenshot_candidates(row, cache, versions, reject, requests, requested)
                seed = settings["seed"]
                elements = list(eligible)
                if split == "train":
                    elements = stable_sample(elements, settings["max_elements_per_image"], seed, image_id)
                for element in elements:
                    records = eligible[element]
                    if split == "train":
                        records = stable_sample(records, settings["max_intents_per_element"], seed, element)
                    for record in records:
                        record["split_group"] = group
                        if split != "train" or not limit:
                            keep(record, split)
                            continue
                        heap = train_samples[record["platform"]]
                        rank = -int(stable_hash("train", seed, record["sample_id"]), 16)
                        entry = (rank, record["sample_id"], record)
                        if len(heap) < limit:
                            heapq.heappush(heap, entry)
                        elif entry > heap[0]:
                            heapq.heapreplace(heap, entry)
        for heap in train_samples.values():
            for _, _, record in sorted(heap, reverse=True):
                keep(record, "train")
        for (stratum, category), heap in sorted(audit.items()):
            for _, _, record in sorted(heap, reverse=True):
                write_row(audit_output, {"stratum": stratum, "category": category, **record})

    for key in stats:
        stats[key]["retained_screenshots"] = len(retained_images[key])
        stats[key]["retained_elements"] = len(retained_elements[key])
    write_json(output / "reports/processing_config.json", {
        **config, "source_shards": [str(item[0]) for item in source_shards(args.original)],
        "paired_translation": versions if args.translated else None,
        "translation_cache": str(args.translations) if args.translations else None,
    })
    totals = {split: sum(row["retained_intents"] for key, row in stats.items() if key.endswith("/" + split))
              for split in ("train", "val", "test")}
    write_json(output / "reports/statistics.json", {
        "counts": dict(stats), "manifest_samples": totals, "issues": reasons,
        "raw_split_alias": UPSTREAM, "perceptual_review": "Equal 64-bit difference hashes",
    })
    print(json.dumps(totals))


def visualize(args):
    rows = (row for row in read_jsonl(args.manifest) if args.sample_id in (None, row["sample_id"]))
    pool = []
    randomizer = random.Random(args.seed)
    for index, row in enumerate(rows):
        if index < args.count:
            pool.append(row)
        else:
            slot = randomizer.randrange(index + 1)
            if slot < args.count:
                pool[slot] = row
    if not pool:
        raise ValueError("No matching samples")
    args.output.mkdir(parents=True, exist_ok=True)
    boxes = defaultdict(set)
    selected = {row["image_id"] for row in pool}
    for row in read_jsonl(args.manifest):
        if row["image_id"] in selected:
            boxes[row["image_id"]].add(tuple(row["bbox_xyxy"]))
    for index, row in enumerate(pool):
        with Image.open(args.manifest.parent / row["image"]) as source:
            image = source.convert("RGB")
        drawing = ImageDraw.Draw(image)
        for box in sorted(boxes[row["image_id"]]):
            drawing.rectangle(box, outline="orange", width=1)
        drawing.rectangle(row["bbox_xyxy"], outline="red", width=3)
        x, y = row["point_xy"]
        drawing.ellipse((x-4, y-4, x+4, y+4), fill="red", outline="white")
        image.save(args.output / f"{index:03}.png")
    write_json(args.output / "samples.json", pool)


def validate(output):
    checks = {}
    images = {}
    groups = {}
    ids = set()
    for split in ("train", "val", "test"):
        path = output / f"manifests/{split}.jsonl"
        count = 0
        for row in read_jsonl(path):
            key = row["sample_id"]
            if key in ids:
                raise ValueError(f"Duplicate sample ID: {key}")
            ids.add(key)
            group = row["split_group"]
            if groups.setdefault(group, split) != split:
                raise ValueError(f"Group appears in multiple splits: {group}")
            image_hash = row["image_hash"]
            image_path = (path.parent / row["image"]).resolve()
            width, height = row["image_width"], row["image_height"]
            if image_hash not in images:
                with Image.open(image_path) as image:
                    rgb = image.convert("RGB")
                digest = hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode())
                digest.update(rgb.tobytes())
                if rgb.size != (width, height) or digest.hexdigest() != image_hash:
                    raise ValueError(f"Image differs from manifest: {image_path}")
                images[image_hash] = split, image_path, (width, height)
            if images[image_hash] != (split, image_path, (width, height)):
                raise ValueError(f"Inconsistent image reference or split for {key}")
            x1, y1, x2, y2 = row["bbox_xyxy"]
            x, y = row["point_xy"]
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height and 0 <= x < width
                    and 0 <= y < height and x1 <= x <= x2 and y1 <= y <= y2):
                raise ValueError(f"Invalid geometry for {key}")
            count += 1
        checks[split] = count
    print(json.dumps({"samples": checks, "screenshots": len(images), "groups": len(groups)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/dataset.toml")
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("download")
    fetch.add_argument("output", type=Path)
    processing = commands.add_parser("prepare")
    processing.add_argument("original", type=Path)
    processing.add_argument("output", type=Path)
    processing.add_argument("--translated", type=Path)
    processing.add_argument("--translations", type=Path)
    processing.add_argument("--translator-version")
    processing.add_argument("--prompt-version")
    validation = commands.add_parser("validate")
    validation.add_argument("output", type=Path)
    inspect = commands.add_parser("visualize")
    inspect.add_argument("manifest", type=Path)
    inspect.add_argument("output", type=Path)
    inspect.add_argument("--count", type=int, default=12)
    inspect.add_argument("--seed", type=int, default=42)
    inspect.add_argument("--sample-id")
    args = parser.parse_args()
    with args.config.open("rb") as stream:
        config = tomllib.load(stream)
    source = config["source"]
    if source["repo"] != "allenai/MolmoPoint-GUISyn" or not re.fullmatch(r"[a-f0-9]{40}", source["revision"]):
        parser.error("Use an immutable revision of allenai/MolmoPoint-GUISyn")
    if args.command == "download":
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=source["repo"], repo_type="dataset", revision=source["revision"],
                          local_dir=args.output, allow_patterns=["*/*.parquet", "README.md"])
        write_json(args.output / "source_revision.json", source)
    elif args.command == "prepare":
        marker = args.original / "source_revision.json"
        if marker.exists() and json.loads(marker.read_text()) != source:
            parser.error("Local source revision differs from the processing configuration")
        prepare(args, config)
    elif args.command == "validate":
        validate(args.output)
    else:
        if args.count < 1:
            parser.error("--count must be positive")
        visualize(args)


if __name__ == "__main__":
    main()
