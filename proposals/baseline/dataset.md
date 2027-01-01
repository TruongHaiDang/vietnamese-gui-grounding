# Baseline Dataset — Vietnamese GUI Visual Grounding

## 1. Scope

This document applies only to the baseline proposal in `proposals/baseline/`. The selected dataset is `allenai/MolmoPoint-GUISyn`. The model receives an RGB screenshot and a Vietnamese instruction and predicts a target point in the original screenshot. Bounding boxes provide training and evaluation supervision. HTML and metadata are not model inputs.

## 2. Dataset information

- Publisher: Allen Institute for AI (Ai2).
- Source: https://huggingface.co/datasets/allenai/MolmoPoint-GUISyn
- Generation code: https://github.com/allenai/MolmoPoint-GUISyn
- Paper: https://arxiv.org/abs/2603.28069
- Format: Parquet; original instructions are English.
- Platforms: desktop, mobile, web.
- Dataset viewer reports 36,960 screenshot rows and approximately 15 GB of files. The card describes roughly 54 annotated elements per screenshot and five instructions per element. Actual usable instruction counts must be computed after filtering; screenshot counts are not training sample counts.
- License: the card body states ODC-BY and research/educational use, while the page metadata displays Apache-2.0. Resolve this discrepancy and review Ai2 Responsible Use Guidelines and applicable generation terms before redistribution or commercial use. Preserve attribution.

The screenshots are synthetic HTML-rendered interfaces, not captures of actual applications. This supports dense supervision but introduces a synthetic-to-real domain gap.

## 3. Original schema

| Field | Type | Purpose |
|---|---|---|
| `id` | string | Screenshot identifier |
| `image` | image | Screenshot |
| `annotation` | list of objects | GUI elements and instructions |
| `metadata` | JSON string | Generation context and platform information |
| `html` | string | Rendering source |

Each annotation contains `name`, `intent` (list of instructions), `x_center`, `y_center`, `width`, and `height`. Coordinates are in pixels. Use decoded image dimensions as the coordinate reference.

## 4. Loading and reproducibility

```python
from datasets import load_dataset, get_dataset_split_names

repo = "allenai/MolmoPoint-GUISyn"
for subset in ("desktop", "mobile", "web"):
    print(subset, get_dataset_split_names(repo, subset))
    ds = load_dataset(repo, subset, split="train", streaming=True)
    print(next(iter(ds)).keys())
```

Pin the Hugging Face revision in the processing configuration after inspection. Enumerate actual splits, row counts, annotation counts and image dimensions. Preserve upstream held-out splits; do not merge them into training. Stream or process Parquet shards incrementally to avoid loading all images into RAM.

## 5. Processing pipeline

```mermaid
flowchart TD
    A[MolmoPoint-GUISyn] --> B[Inspect and validate screenshots]
    B --> C[Validate element annotations]
    C --> D[Deduplicate and group screenshots]
    D --> E[Assign train validation test groups]
    E --> F[Translate English instructions to Vietnamese]
    F --> G[Validate translations and flatten intents]
    G --> H[JSONL manifests and shared images]
    H --> I[OCR cache]
    H --> J[Training dataset loader]
    I --> J
    J --> K[Letterbox and generate heatmap targets]
```

### 5.1 Validate screenshots and elements

- Decode RGB images; reject corrupt or empty images.
- Check finite coordinates, positive width and height, and nonempty instructions.
- Convert center-size coordinates to XYXY using floating-point arithmetic: `x1 = xc - w/2`, `y1 = yc - h/2`, `x2 = xc + w/2`, `y2 = yc + h/2`.
- Clip boxes to `[0,W] × [0,H]`; reject empty intersections and centers outside the image. Log clipping and suspicious boxes for review rather than silently correcting substantial errors.
- Retain small valid elements; report accuracy by element size. Inspect overlapping elements, ambiguous instructions, and a stratified sample of rendered bounding boxes.
- Do not execute source HTML. Retain metadata for provenance and grouping only.

### 5.2 Translate instructions

Translate each English intent into natural Vietnamese. Preserve the target, action, negation, state, ordinal, spatial relationship and referenced element. Preserve literal GUI labels, filenames, shortcuts and product names when they identify visible text. Do not add clues not present in the original instruction or translate the screenshot itself.

Example: `Click the blue Save button below the email field` → `Nhấn vào nút Save màu xanh bên dưới ô email`.

Store both languages. Cache translations by source text and relevant context; record translator/model version and prompt version. Validate nonempty output, literal references, numbers and directional terms. Manually audit samples across platforms and instruction categories. Flag ambiguous or meaning-changing translations and exclude unresolved samples. Translation provider is intentionally unspecified.

### 5.3 Flatten annotations

Create one training record per valid element–intent pair. Save each screenshot once, not once per instruction. Use stable IDs derived from subset, screenshot ID, element index and intent index. Deduplicate equivalent instructions for the same target; flag identical instructions referring to different targets within the same screenshot.

Example processed JSONL record (illustrative values):

```json
{"sample_id":"desktop:example:0:0","image_id":"desktop:example","image":"images/desktop/example.png","platform":"desktop","source_split":"train","element_name":"Login button","instruction_en":"Click the Login button","instruction_vi":"Nhấn vào nút đăng nhập","bbox_xyxy":[120,340,280,390],"point_xy":[200,365],"image_width":1280,"image_height":720,"instruction_types":["semantic","element_type"]}
```

`instruction_types` is optional derived evaluation metadata, not a native annotation or model input. Use multi-label categories: text reference, semantic, visual, icon, absolute spatial, relative spatial, structural, state, ordinal, compositional. Do not assume all categories are sufficiently represented.

### 5.4 Splits and sampling

Preserve official evaluation splits when present. If validation is needed, reserve approximately 10% of upstream training screenshot groups using a fixed seed. Keep all intents and elements of a screenshot in one split. Group exact duplicates by image hash and inspect near duplicates using perceptual hashes; group related templates/application contexts when reliably identifiable. Prevent cross-split overlap, including across subsets. Keep test data out of model selection.

For the first baseline, sample all three platforms and cap the number of intents per element and elements per screenshot if necessary to avoid domination by dense screenshots. Suggested initial scale: 10,000–20,000 valid instruction pairs; increase to 50,000–100,000 after pipeline validation. These are experimental choices, not dataset limits. Record sampling seed, platform distribution and unique screenshot counts.

## 6. OCR preprocessing

Run the selected lightweight OCR pipeline once per original screenshot and cache recognized text, confidence and bounding boxes in original pixel coordinates. Keep visible English text unchanged. Batch OCR text encoding in the model. Cache keys must include image hash, OCR checkpoint/version and configuration. Do not substitute ground-truth element names or HTML text for OCR output: that would create a train/inference mismatch. OCR failures should produce an empty list or invalid mask, not discard otherwise valid grounding samples.

## 7. Training-time preprocessing

Use the baseline design's initial 640 × 640 letterbox and stride 8. Keep original images and annotations unchanged on disk. For original dimensions W,H, compute resized dimensions and actual scale factors `sx = resized_width/W`, `sy = resized_height/H`; record left/top padding `px,py`. Transform points, boxes and OCR regions consistently: `x' = sx*x + px`, `y' = sy*y + py`. Mask padding. Apply inverse transformation at inference.

Generate an 80 × 80 Gaussian heatmap centered on the target cell and two-channel offset supervision. For transformed center `(x',y')`, compute `u=floor(x'/8)`, `v=floor(y'/8)`, `dx=x'/8-u`, `dy=y'/8-v`. Apply offset loss only at the target cell. Gaussian radius is configurable and must be documented. Reject invalid transformed targets rather than silently clamping them. Avoid flips, crops or color changes that invalidate language references; use no semantic-changing augmentation initially.

## 8. Suggested output layout

```text
data/molmopoint-guisyn/
├── images/
│   ├── desktop/
│   ├── mobile/
│   └── web/
├── manifests/
│   ├── train.jsonl
│   ├── val.jsonl
│   └── test.jsonl
├── cache/
│   ├── translations.jsonl
│   └── ocr.jsonl
└── reports/
    ├── processing_config.json
    ├── statistics.json
    └── rejected.jsonl
```

This is a proposed data layout, not a requirement for the entire repository. Keep large datasets and caches out of Git. Processing should be resumable and idempotent.

## 9. Validation and evaluation

Report raw and retained screenshot, element and instruction counts per platform and split; rejection reasons; duplicate counts; translation audit results; OCR coverage; image and target size distributions; and instruction-category coverage. Verify image references, unique IDs, coordinate round trips, heatmap/offset decoding and absence of cross-split duplicate groups. Visually inspect random samples before training.

Evaluate Point Accuracy using the original ground-truth box and decoded original-image point. Report overall and per-platform/category/size results, with sample counts. Report both instruction-weighted accuracy and screenshot-macro accuracy to expose dense-image bias. The 70–80% target is a research objective, not a verified result. Held-out synthetic accuracy does not establish real-world GUI performance; a separate real screenshot benchmark will be needed later, outside this dataset-only baseline.

## 10. Implementation boundaries

Use only MolmoPoint-GUISyn for this proposal's dataset preparation. Do not add other datasets, production services, databases or a VLM training pipeline without approval. Dataset processing must be independent of model training and reusable across baseline experiments. Actual split counts, usable sample counts, translation quality, license interpretation and runtime costs remain to be verified during implementation.
