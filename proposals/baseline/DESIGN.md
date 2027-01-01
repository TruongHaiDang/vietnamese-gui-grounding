# Baseline Technical Design

## Architecture
```mermaid
flowchart TD
    A[GUI Screenshot] --> B[MobileNetV3-Large]
    A --> C[Lightweight OCR]
    B --> D[Lightweight FPN]
    C --> E[Recognized Text]
    C --> F[Text Bounding Boxes]
    G[Vietnamese Instruction] --> H[Shared Text Encoder]
    E --> H
    H --> I[Instruction Tokens]
    H --> J[OCR Embeddings]
    J --> K[Spatial Alignment]
    F --> K
    D --> L[GUI Feature Fusion]
    K --> L
    M[2D Positional Encoding] --> L
    L --> N[Window Self-Attention]
    N --> O[Cross-Attention]
    I --> O
    O --> P[Heatmap Head]
    O --> Q[Offset Head]
    P --> R[Point Decoding]
    Q --> R
```

## Components
| Component | Initial choice | Information |
|---|---|---|
| Visual encoder | MobileNetV3-Large, ImageNet pretrained | Appearance, types, icons, states |
| FPN | 1x1 projections, upsampling, addition | Multi-scale details and context |
| OCR | PP-OCR Mobile | Visible text and boxes |
| Shared text encoder | GoiBERT-S or lightweight multilingual encoder | Instruction and OCR semantics |
| Spatial encoding | 2D sinusoidal encoding and normalized boxes | Position and extent |
| Alignment | Bounding-box feature mapping | Text-region correspondence |
| Fusion | Concatenation and linear projection | Combined GUI representation |
| Context | Shifted window self-attention | Local relations and structure |
| Cross-modal fusion | Cross-attention | Instruction-conditioned features |
| Head | Heatmap and offset | Target point |

## Initial configuration
- Letterbox RGB screenshot to 640x640; record scale and padding; mask padding.
- Remove visual classification head and pooling. Extract C3/C4/C5 at strides 8/16/32, expected channels 40/112/160; verify implementation.
- FPN output: `[B,128,80,80]`.
- OCR: detect and recognize text, retain bounding boxes and confidence. Use appropriate language checkpoints. Cache OCR during training; include uncached OCR in latency measurements.
- Text encoder: shared weights; instruction length 64 tokens; retain instruction token embeddings; masked mean pooling for each OCR region; batch OCR encoding; project to 128 dimensions.
- Map OCR embeddings onto overlapping feature cells; average overlapping regions; use zero vectors and validity masks for empty cells.
- Concatenate visual, OCR, positional and validity features, then project to 128 dimensions.
- Window attention: 2 layers, 4 heads, 8x8 windows, shifted windows, FFN 256.
- Cross-attention: GUI queries, instruction keys/values, 1 layer, 4 heads, dimension 128, FFN 256, dropout 0.1, residual connection and normalization; mask text padding.
- Heatmap output `[B,1,80,80]`; offset output `[B,2,80,80]`. Decode argmax plus offset at stride 8 and reverse letterbox transform.

## Training
Use bounding-box center or provided target point as supervision. Generate Gaussian heatmap targets. Optimize Gaussian Focal Loss plus L1 offset loss at the target cell (initial weight 1.0). Start with frozen pretrained encoders, then evaluate partial and full fine-tuning.

## Estimated size
| Component | Parameters (estimated) |
|---|---:|
| Visual backbone | 3M |
| FPN | 0.2M |
| OCR | 5–15M |
| Text encoder | 26.4M (provisional) |
| Fusion, attention and heads | ~0.8M |
| Total | ~35–46M |

Estimated weights: FP32 140–184 MB, FP16 70–92 MB, INT8 35–46 MB. Excludes runtime overhead and tokenizer files. Actual sizes depend on selected checkpoints.

## Limitations
GoiBERT-S availability, configuration and cross-lingual suitability remain unverified. Select the encoder after validation. OCR and repeated text encoding may dominate latency. Local attention limits long-range reasoning; element types, states and structure are learned implicitly. Resizing may obscure small elements. Accuracy and latency require empirical validation.
