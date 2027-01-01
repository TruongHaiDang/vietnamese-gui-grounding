# Baseline implementation

This directory contains the baseline proposal and its documentation. The [baseline implementation](../../implementations/baseline/) owns its code, configuration, dependencies, datasets, weights, and run outputs.

| Implementation path | Contents |
|---|---|
| `baseline_grounding/` | Dataset conversion, preprocessing, OCR, model, training, evaluation, and prediction |
| `configs/baseline.toml` | Default architecture, local checkpoint paths, and training settings |
| `requirements*.txt` | Runtime dependencies and optional OCR and Parquet dependencies |
| `data/`, `weights/`, `runs/` | Local datasets, checkpoints, and run outputs ignored by Git |

The proposal documents are [SPEC.md](SPEC.md), [DESIGN.md](DESIGN.md), and [PLAN.md](PLAN.md).

## Setup

Run the following from the repository root, then keep the shell in `implementations/baseline/` for the remaining commands.

```sh
cd implementations/baseline
uv venv --python 3.12
uv pip install -r requirements-ocr.txt -r requirements-data.txt
mkdir -p weights
```

Copy the complete [GoiBERT-S checkpoint](https://huggingface.co/TwoheartsTechnologies/GoiBERT-S) to `weights/goibert-s/`, including its config, tokenizer, and model weights. Hugging Face requires access approval and authentication for the download. Review the license and upstream terms on the model card. The checkpoint was trained for Vietnamese. English GUI-label performance needs to be evaluated with bilingual examples.

Download the [TorchVision ImageNet V2 checkpoint](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.mobilenet_v3_large.html) and the two [PP-OCRv5 inference models](https://www.paddleocr.ai/main/en/version3.x/pipeline_usage/OCR.html) once. The Latin recognizer covers Vietnamese and uses the Latin alphabet for English labels. English-specific recognition quality should be measured on the target GUI dataset.

```sh
curl -fL https://download.pytorch.org/models/mobilenet_v3_large-5c1a4163.pth -o weights/mobilenet_v3_large.pth
curl -fL https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/PP-OCRv5_mobile_det_infer.tar -o weights/detector.tar
curl -fL https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/latin_PP-OCRv5_mobile_rec_infer.tar -o weights/recognizer.tar
tar -xf weights/detector.tar -C weights
tar -xf weights/recognizer.tar -C weights
```

Training with pretrained encoders reads the local weights. Prediction reads the trained checkpoint, text encoder config and tokenizer, and the local OCR model directories.

## Prepare MolmoPoint-GUISyn

The pipeline follows [dataset.md](dataset.md). The [processing configuration](../../implementations/baseline/configs/dataset.toml) pins the upstream revision. The upstream split counts are 16,232/256 desktop, 10,130/256 mobile, and 9,830/256 web screenshots for train/validation. The default preparation preserves official validation and reserves roughly 10% of eligible upstream training groups for test. Actual split sizes depend on group sizes, duplicate removal, and translation acceptance. [Dataset viewer](https://huggingface.co/datasets/allenai/MolmoPoint-GUISyn)

Download the pinned source or copy existing Parquet shards into `data/original/`. The downloader saves the revision alongside the shards. For manually copied files, verify that they match the configured revision. Both upstream `platform/train-00000-of-00000.parquet` and nested `platform/split/shard.parquet` layouts are supported.

```sh
.venv/bin/python -m baseline_grounding.prepare_molmopoint download data/original
```

For an existing set of Vietnamese Parquet shards, keep each translated shard at the same relative path as the corresponding original shard. Replace the version values below with those used for the translations. The converter checks IDs, element counts, coordinates, and intent counts.

```sh
.venv/bin/python -m baseline_grounding.prepare_molmopoint prepare data/original data/molmopoint-guisyn --translated data/translated --translator-version MODEL_VERSION --prompt-version PROMPT_VERSION
```

For untranslated shards, omit `--translated` to produce `cache/translation_requests.jsonl`. Translate those requests with the provider of your choice, then write `cache/translations.jsonl` using the request's `translation_key` and the fields shown below.

```json
{"translation_key":"KEY_FROM_REQUEST","instruction_vi":"Nhấn vào nút Save","translator_version":"MODEL_VERSION","prompt_version":"PROMPT_VERSION","status":"unreviewed","instruction_types":["text_reference"]}
```

Use `--translations` to read that cache and apply manual review corrections. An `approved` entry can override heuristic checks for changed literals, numbers, or directions. Empty translations and entries marked `rejected` are excluded. Inspect `reports/translation_audit.jsonl` for a stratified review sample and `reports/rejected.jsonl` for flagged records. Identical normalized instructions for distinct targets are excluded as ambiguous. The perceptual-hash report flags identical 64-bit difference hashes on images with different decoded pixels for manual review.

```sh
.venv/bin/python -m baseline_grounding.prepare_molmopoint prepare data/original data/molmopoint-guisyn --translations data/molmopoint-guisyn/cache/translations.jsonl
.venv/bin/python -m baseline_grounding.prepare_molmopoint validate data/molmopoint-guisyn
.venv/bin/python -m baseline_grounding.prepare_molmopoint visualize data/molmopoint-guisyn/manifests/val.jsonl runs/dataset-review
```

Add `--translations` to the paired-Parquet command to override imported entries after review. Keep the manually reviewed cache separate from generated `paired_translations.jsonl`. Re-running preparation reuses staged shards and rewrites the manifests and reports. Use `processing_config.json` and `statistics.json` to record the seed, source counts, retained counts, and filtering results. To cap training density, set `max_elements_per_image`, `max_intents_per_element`, or `max_train_per_platform` in the dataset config. The default value of zero means uncapped.

Create OCR-enriched manifests for each split. The cache key includes the image hash, the detector and recognizer files, runtime versions, and the confidence threshold. OCR failures are retained with an empty region list and recorded in the coverage report.

```sh
.venv/bin/python -m baseline_grounding cache-ocr data/molmopoint-guisyn/manifests/train.jsonl data/molmopoint-guisyn/manifests/train.ocr.jsonl --cache-dir data/molmopoint-guisyn/cache/ocr
.venv/bin/python -m baseline_grounding cache-ocr data/molmopoint-guisyn/manifests/val.jsonl data/molmopoint-guisyn/manifests/val.ocr.jsonl --cache-dir data/molmopoint-guisyn/cache/ocr
.venv/bin/python -m baseline_grounding cache-ocr data/molmopoint-guisyn/manifests/test.jsonl data/molmopoint-guisyn/manifests/test.ocr.jsonl --cache-dir data/molmopoint-guisyn/cache/ocr
```

## Train, evaluate, and predict

```sh
.venv/bin/python -m baseline_grounding train --train data/molmopoint-guisyn/manifests/train.ocr.jsonl --validation data/molmopoint-guisyn/manifests/val.ocr.jsonl --output runs/baseline/best.pt
.venv/bin/python -m baseline_grounding evaluate runs/baseline/best.pt data/molmopoint-guisyn/manifests/test.ocr.jsonl
.venv/bin/python -m baseline_grounding predict runs/baseline/best.pt data/example.png 'Nhấn vào nút đăng nhập' --warmup 3 --repeat 10
```

Training selects the checkpoint with the highest validation point accuracy. The Gaussian target uses the configured radius and sigma in stride-8 grid cells (defaults 6 and 2). Evaluation reports instruction-weighted accuracy and the average of per-screenshot accuracies. Device selection defaults to CUDA, MPS, or CPU in that order. Pass `--device cpu` before the subcommand to force CPU. OCR runs on CPU. Evaluation groups point accuracy by instruction category, platform, and original box area using thresholds of 32² and 96² pixels. Prediction reports the point, uncached OCR and end-to-end timings per batch of one, process RSS, grounding-model parameter count, checkpoint bytes, and PyTorch peak allocated CUDA memory on CUDA.

For ablations, copy the config inside `configs/`, toggle `spatial`, `ocr`, or `context`, and pass `--config` before the subcommand. Use the same dataset splits, seed, training settings, and evaluation protocol. A configuration with OCR disabled can read a manifest without OCR annotations. Use a separate output path per run.

Full-dataset accuracy, end-to-end resource targets including OCR parameters, FP16/INT8 evaluation, and ablation results require experimental runs.

## Local verification

The ImageNet V2 checkpoint produced C3/C4/C5 shapes of `[1,40,80,80]`, `[1,112,40,40]`, and `[1,160,20,20]` for a 640×640 input. The FPN output was `[1,128,80,80]`.

The CPU smoke run used one synthetic screenshot and a randomly initialized miniature text encoder. It exercised training, checkpoint loading, evaluation, OCR caching, and prediction. A small pair of Parquet fixtures also verified the converted box and instruction. In a separate OCR fixture, the recognizer read “Save changes” correctly and returned “Đăng nhp” for “Đăng nhập”. GoiBERT-S and accuracy on a real held-out dataset remain unverified.
