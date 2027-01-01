# Baseline Specification

## Problem
Vietnamese GUI Visual Grounding: identify a GUI element from a screenshot and Vietnamese instruction.

![GUI Screenshot](./example-form.svg)

Example: “Nhấn vào nút đăng nhập”.

Input: RGB screenshot and Vietnamese instruction. Output: target point `(x, y)` in original image coordinates. Bounding boxes may provide training supervision.

## Information requirements
| Source | Information |
|---|---|
| Screenshot | Appearance, element type, visible text, semantic meaning, absolute position, spatial relations, structure, state, global context and fine details |
| Instruction | Action, target entity, element type, semantic meaning, text reference, visual attributes, absolute and relative position, reference entity, structural and state constraints, ordinal constraints |

Information may be represented implicitly; explicit prediction of every category is not required.

## Functional requirements
- Preserve screenshot aspect ratio and spatial features.
- Extract multi-scale visual features and OCR text with coordinates.
- Encode Vietnamese instructions and GUI text, including English.
- Align OCR features with visual regions and fuse visual, textual, spatial and contextual information.
- Predict a point and restore original coordinates.
- Run locally without external VLMs or internet access during inference.

## Experimental targets
| Metric | Target |
|---|---|
| Point Accuracy | 70–80% |
| Parameters | Below 50M, including OCR |
| FP16 weights | Below 100 MB |
| INT8 weights | Below 50 MB |
| Latency | Minimize and measure on target hardware |

These are research targets, not validated results. Point Accuracy is the fraction of predictions inside the ground-truth bounding box. Report accuracy by instruction category, platform and element size, as well as parameters, weight size, end-to-end latency, RAM and VRAM.

## Non-goals
Computer-use agents, action execution, multi-step planning, production infrastructure, large VLMs and explicit GUI scene graphs.
