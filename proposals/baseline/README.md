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

## Prepare data

Each JSONL row holds one instruction. Use original-image pixel coordinates with `bbox = [x1, y1, x2, y2]`. The optional `point` defaults to the box center. Image paths are relative to the manifest. Optional `platform` and `categories` labels drive breakdowns.

```json
{"image":"images/login.png","instruction":"Nhấn vào nút đăng nhập","bbox":[220,310,380,354],"platform":"web","categories":["semantic"]}
```

For [MolmoPoint-GUISyn](https://huggingface.co/datasets/allenai/MolmoPoint-GUISyn), copy the original and translated shards into `data/original/` and `data/translated/`. Both trees should use `platform/split/shard.parquet` with matching shard names. The converter checks IDs in both shards before using translated intents and preserves target coordinates. Repeat for each available split. For datasets without a held-out split, group by screenshot and, where available, by application before creating the manifests.

```sh
.venv/bin/python -m baseline_grounding.prepare_molmopoint data/original data/translated data/train --split train
.venv/bin/python -m baseline_grounding.prepare_molmopoint data/original data/translated data/validation --split validation
.venv/bin/python -m baseline_grounding cache-ocr data/train/manifest.jsonl data/train/ocr.jsonl
.venv/bin/python -m baseline_grounding cache-ocr data/validation/manifest.jsonl data/validation/ocr.jsonl
```

The OCR cache appends `ocr` entries with `text`, `bbox`, and `confidence`. An image with no accepted detections gets an empty list. Regenerate cached manifests when changing OCR weights or the confidence threshold.

## Train, evaluate, and predict

```sh
.venv/bin/python -m baseline_grounding train --train data/train/ocr.jsonl --validation data/validation/ocr.jsonl --output runs/baseline/best.pt
.venv/bin/python -m baseline_grounding evaluate runs/baseline/best.pt data/test/ocr.jsonl
.venv/bin/python -m baseline_grounding predict runs/baseline/best.pt data/example.png 'Nhấn vào nút đăng nhập' --warmup 3 --repeat 10
```

Training selects the checkpoint with the highest validation point accuracy. Device selection defaults to CUDA, MPS, or CPU in that order. Pass `--device cpu` before the subcommand to force CPU. OCR runs on CPU. Evaluation groups point accuracy by instruction category, platform, and original box area using thresholds of 32² and 96² pixels. Prediction reports the point, uncached OCR and end-to-end timings per batch of one, process RSS, grounding-model parameter count, checkpoint bytes, and PyTorch peak allocated CUDA memory on CUDA.

For ablations, copy the config inside `configs/`, toggle `spatial`, `ocr`, or `context`, and pass `--config` before the subcommand. Use the same dataset splits, seed, training settings, and evaluation protocol. A configuration with OCR disabled can read a manifest without OCR annotations. Use a separate output path per run.

Full-dataset accuracy, end-to-end resource targets including OCR parameters, FP16/INT8 evaluation, and ablation results require experimental runs.

## Local verification

The ImageNet V2 checkpoint produced C3/C4/C5 shapes of `[1,40,80,80]`, `[1,112,40,40]`, and `[1,160,20,20]` for a 640×640 input. The FPN output was `[1,128,80,80]`.

The CPU smoke run used one synthetic screenshot and a randomly initialized miniature text encoder. It exercised training, checkpoint loading, evaluation, OCR caching, and prediction. A small pair of Parquet fixtures also verified the converted box and instruction. In a separate OCR fixture, the recognizer read “Save changes” correctly and returned “Đăng nhp” for “Đăng nhập”. GoiBERT-S and accuracy on a real held-out dataset remain unverified.
