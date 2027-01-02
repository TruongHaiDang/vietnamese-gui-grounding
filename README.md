# vietnamese-gui-grounding
Vietnamese-language GUI grounding model for locating interface elements from screenshots and natural language instructions.

## Proposals

- [Baseline](proposals/baseline/README.md)

Keep proposal documents under `proposals/<name>/` and put each independent implementation under `implementations/<name>/`. Copy any reusable files into the new implementation directory.

- [Baseline implementation](implementations/baseline/)

## Two-hour Colab T4 run

In a T4 GPU runtime, open `implementations/baseline`, install `requirements.txt`, and stage the prepared Vietnamese manifests, screenshots, and pretrained weights at the paths below and in the preset. Store the screenshots on Colab's local disk to avoid reading them from Drive on every batch.

```bash
python -m baseline_grounding --config configs/colab-t4.toml --device cuda train --train data/molmopoint-guisyn/manifests/train.jsonl --validation data/molmopoint-guisyn/manifests/val.jsonl --output runs/colab-t4/best.pt
```

The preset samples up to 12,000 training rows and 768 validation rows with a fixed seed. It runs up to four epochs with 384-pixel inputs, batch size 8, CUDA FP16, frozen pretrained encoders, and OCR disabled. At full size, 6,000 updates require roughly one update per second after allowing for validation. The trainer stops starting new batches after 105 minutes and can validate and save a partial epoch. The remaining time is an allowance for setup and final validation. Downloading, translating, and preparing the dataset are separate steps.
