# Baseline Implementation Plan

## 1. Validate components
- [ ] Verify pretrained visual checkpoint and intermediate feature shapes.
- [ ] Select OCR detection/recognition checkpoints and verify English/Vietnamese support.
- [ ] Verify GoiBERT-S and compare lightweight multilingual alternatives.
- [ ] Check licenses, parameter counts, weight sizes and component latency.
- [ ] Finalize choices before implementation.

## 2. Prepare datasets
- [ ] Inspect RICO-SCA, Mind2Web, OS-Atlas, MolmoPoint-GUISyn and SeeClick.
- [ ] Unify annotations; translate instructions where necessary; preserve coordinates.
- [ ] Validate translations, targets and ambiguous samples.
- [ ] Create reproducible splits and prevent screenshot/application leakage where possible.
- [ ] Categorize instructions by information requirements and cache OCR results.

## 3. Implement model
- [ ] Implement letterbox preprocessing and coordinate transforms.
- [ ] Implement MobileNetV3 feature extraction and FPN.
- [ ] Implement OCR, shared text encoder and batched OCR embeddings.
- [ ] Implement positional encoding, spatial alignment and GUI feature fusion.
- [ ] Implement window attention and cross-attention.
- [ ] Implement heatmap/offset heads, padding masks and point decoding.

## 4. Train
- [ ] Implement data loading, collation, Gaussian targets and offset targets.
- [ ] Implement losses, training/validation loops, configurations and checkpoints.
- [ ] Verify overfitting on a small dataset.
- [ ] Train new components with frozen encoders; evaluate partial/full fine-tuning.
- [ ] Select by validation results and evaluate on held-out test data.

## 5. Ablation
| Experiment | Visual | Spatial | OCR | Context attention |
|---|---|---|---|---|
| E1 | Yes | No | No | No |
| E2 | Yes | Yes | No | No |
| E3 | Yes | Yes | Yes | No |
| E4 | Yes | Yes | Yes | Yes |

Keep instruction encoder, objective, splits and evaluation protocol fixed. Also remove individual components from the full baseline to assess their contribution.

## 6. Evaluate
- [ ] Measure point accuracy overall and by category, platform and element size.
- [ ] Measure total parameters, weight size, RAM/VRAM and component/end-to-end latency.
- [ ] Report hardware, runtime, precision, batch size, resolution, warm-up and cache conditions.
- [ ] Evaluate FP16 and INT8 where supported; report accuracy changes.
- [ ] Include OCR and text encoding in end-to-end latency.

## 7. Analyze errors
Categorize failures: OCR, icon recognition, Vietnamese interpretation, cross-lingual mismatch, spatial reasoning, structure, state and localization. Use observed errors to motivate separate improvement proposals.

## Completion criteria
A reproducible trainable model, local inference, documented components, measured accuracy and efficiency, ablation results and representative failure cases. Report missed research targets rather than concealing them. Do not expand into unrelated project implementation.
