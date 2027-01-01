# Vietnamese GUI Visual Grounding

This task is known as **GUI Visual Grounding**, specifically **Vietnamese GUI Visual Grounding**.

The goal is to locate a GUI element from a screenshot and a Vietnamese instruction. The task can be approached without a vision-language model (VLM).

## 1. Problem Definition

**Input image:**

![GUI Screenshot](./example-form.svg)

**Input text (English translation):** "Click the Log In button"

**GUI Grounding Model**

**Output:** A bounding box (x₁, y₁, x₂, y₂) or point coordinates (x, y).

## 2. Information Extraction Strategy

The goal is to extract as much useful information as possible from the GUI screenshot and the Vietnamese instruction, then match information from both sources to identify the target element.

### 2.1. Extracting Information from the GUI Screenshot

| Information Type | Description | Extraction Method |
|---|---|---|
| Visual Appearance | Shape, color, border, and size | CNN, Vision Transformer |
| Element Type | Button, textbox, checkbox, icon | Visual Encoder, Element Classification |
| Text Content | Text displayed in the interface | OCR, Text Recognition |
| Semantic Meaning | Meaning and function of the element | Vision-Language Pretraining, Semantic Learning |
| Spatial Information | Element position, size, and extent | 2D Positional Encoding, Bounding Box Encoding |
| Spatial Relationship | Left, right, above, below, and next to | Self-Attention, Relative Position Encoding |
| Structural Information | Menus, toolbars, sidebars, dialogs, and element groupings | Self-Attention, Graph Neural Network |
| Element State | Checked, selected, disabled, expanded | Visual Encoder, State Classification |
| Global Context | Overall context of the interface | Global Self-Attention |
| Fine-grained Details | Characters, icons, and small elements | High-resolution Features, Feature Pyramid Network |

Dedicated branches can extract these types of information, or a shared encoder can learn them implicitly.

A standard image encoder may miss some of these types of information.

### 2.2. Extracting Information from Vietnamese Instructions

| Information Type | Example |
|---|---|
| Action | Click, select, type, drag |
| Target Entity | Log In button, password field |
| Element Type | Button, input field, icon |
| Semantic Meaning | Save changes, open settings |
| Text Reference | Button labeled Save |
| Visual Attribute | Blue, gear-shaped |
| Spatial Constraint | Upper-right corner |
| Reference Entity | Email input field |
| Spatial Relationship | Below the email field |
| Structural Constraint | In the toolbar |
| State Constraint | Unchecked checkbox |
| Ordinal Constraint | Second button from the left |

Three methods can represent information from an instruction.

| Method | Approach | Limitation |
|---|---|---|
| Sentence-level Embedding | Represent the entire sentence as a single vector | May lose fine-grained information |
| Token-level Embedding | Retain a representation for each token | The model must learn the roles of tokens and the relationships between them |
| Structured Semantic Extraction | Extract entities, attributes, and constraints | Requires additional parsing or annotation |

Token-level embeddings are preferred because they preserve instruction details and support cross-attention.

Structured semantic extraction or auxiliary learning can help if the text encoder struggles to capture the required attributes and relationships.

### 2.3. Matching Information Across the Screenshot and Instruction

| Information from the Instruction | Corresponding Information from the Screenshot |
|---|---|
| Element Type | Element Type |
| Semantic Meaning | Semantic Meaning |
| Text Reference | Text Content |
| Visual Attribute | Visual Appearance |
| Spatial Constraint | Spatial Information |
| Reference Entity | GUI Element |
| Spatial Relationship | Spatial Relationship |
| Structural Constraint | Structural Information |
| State Constraint | Element State |
| Ordinal Constraint | Spatial Ordering |

For the instruction "Click the blue button below the password field," the model needs to do the following.

- Identify elements of type Button.
- Recognize the color blue.
- Identify the password field as the reference element.
- Determine the spatial relationship between the elements.
- Combine these constraints to identify the target element.

The information needed varies by instruction. The model must select and prioritize the cues relevant to each one.

### 2.4. GUI Representation Strategy

| Method | Approach | Advantages | Disadvantages |
|---|---|---|---|
| Patch-level Representation | Represent the image as patches or spatial feature tokens | Works without a GUI detector | Produces many tokens and may split a single element across patches |
| Element-level Representation | Represent each GUI element as a token | Produces fewer tokens and supports reasoning about relationships | Depends on element detection quality |
| Hybrid Representation | Combine patch-level and element-level representations | Captures visual details and GUI structure | Increases architectural complexity |

In an element-level representation, each element can combine the following embeddings.

- Visual Embedding captures visual features.
- Text Embedding captures text content.
- Spatial Embedding captures coordinates and dimensions.
- Semantic Embedding captures meaning and function.

### 2.5. Information Fusion Strategy

| Method | Purpose |
|---|---|
| Concatenation | Join different types of features |
| Feature Addition | Sum features with the same dimensionality |
| Self-Attention | Learn relationships between image regions or GUI elements |
| Cross-Attention | Learn correspondences between the instruction and GUI information |
| Gated Fusion | Adjust how much each source contributes based on the instruction |
| Graph Neural Network | Represent and learn relationships between GUI elements |

```mermaid
flowchart TD
    A[GUI Screenshot] --> B[Visual Information]
    A --> C[Textual Information]
    A --> D[Spatial Information]
    A --> E[Semantic Information]
    A --> F[Structural Information]

    B --> G[GUI Feature Representation]
    C --> G
    D --> G
    E --> G
    F --> G

    H[Vietnamese Instruction] --> I[Language Understanding]
    I --> J[Target and Constraints Representation]

    G --> K[Multimodal Fusion]
    J --> K

    K --> L[Grounding Head]
    L --> M[Bounding Box / Point]
```

### 2.6. Learning to Extract Information During Training

The model architecture determines what information the model can process. The training data and objectives shape what the model actually learns.

Multi-task learning can add auxiliary tasks alongside the primary GUI grounding task.

| Training Task | Capability to Learn |
|---|---|
| GUI Grounding | Locate the target element |
| GUI Element Classification | Distinguish between element types |
| Text Recognition | Recognize text in the interface |
| Icon Classification | Recognize icon types and functions |
| Attribute Classification | Recognize colors, shapes, and states |
| Spatial Relationship Prediction | Understand spatial relationships |
| Element-Text Matching | Associate language with GUI elements |
| Contrastive Learning | Distinguish elements that match the instruction from those that do not |

Auxiliary tasks can use existing annotations, additional annotations, or pseudo-labels from a teacher model.

Auxiliary heads can be removed after training if inference does not require them.

### 2.7. Information Extraction Principles

- Preserve spatial information from the GUI screenshot.
- Preserve token-level details from the instruction.
- Use both local information and global context.
- Leverage knowledge from pretrained encoders.
- Add dedicated mechanisms for information the encoders struggle to capture.
- Prioritize information sources that help distinguish the target element.
- Limit redundant information and unnecessary computation.
- Assess the contribution of each information source through ablation studies.

The goal is to make efficient use of information that helps locate the target element.

## 3. Modeling Approaches

| Method | Architecture | Relative Size |
|---|---|---|
| Direct Regression | Image Encoder + Text Encoder + MLP | Small |
| Cross-Attention Grounding | Image Encoder + Text Encoder + Cross-Attention | Small |
| Heatmap Prediction | Image Encoder + Text Encoder + Heatmap Head | Small |
| Text-conditioned Detection | Grounding DINO, MDETR | Medium |
| Vision-Language Model | MolmoPoint, SeeClick, OS-Atlas | Large |

These approaches can be combined. For example, cross-attention can fuse features, and a heatmap head can predict the target location.

## 4. Proposed Architecture

The proposed approach is to build a lightweight model specialized for Vietnamese without fine-tuning a large VLM.

The image encoder must preserve the spatial layout by retaining spatial features across the image. The text encoder must also retain token-level information.

### 4.1. Baseline Architecture

```mermaid
flowchart TD
    A[GUI Screenshot] --> C[Image Encoder]
    B[Vietnamese Instruction] --> D[Text Encoder]

    C --> V[Spatial Visual Tokens]
    D --> T[Text Token Embeddings]

    V --> E[Cross-Attention Fusion]
    T --> E

    E --> F[Spatial Grounding Head]
    F --> G[Bounding Box / Point]
```

### 4.2. Extended Architecture

Add dedicated branches if the baseline architecture struggles to extract the required information.

```mermaid
flowchart TD
    A[GUI Screenshot] --> B[Visual Encoder]
    A --> C[OCR]
    A --> D[Spatial Encoding]

    B --> E[Visual Features]
    C --> F[Textual Features]
    D --> G[Spatial Features]

    E --> H[GUI Feature Fusion]
    F --> H
    G --> H

    H --> I[Contextual Self-Attention]

    J[Vietnamese Instruction] --> K[Text Encoder]
    K --> L[Instruction Features]

    I --> M[Instruction-conditioned Fusion]
    L --> M

    M --> N[Grounding Head]
    N --> O[Bounding Box / Point]
```

The extended architecture is an experimental option.

## 5. Datasets

The following datasets are suitable for building the training data.

| Dataset | Interface Type |
|---|---|
| RICO-SCA | Mobile |
| Mind2Web | Web |
| OS-Atlas | Desktop, Web, Mobile |
| MolmoPoint-GUISyn | Synthetic GUI |
| SeeClick | Web, Mobile, Desktop |

Instructions can be translated into Vietnamese while retaining their original coordinate annotations.

In addition to grouping datasets by interface platform, categorize instructions by the information needed to identify the target element. The examples below are shown in English.

| Instruction Category | Example |
|---|---|
| Text-based | Click the button labeled Save |
| Semantic-based | Click the button that saves changes |
| Visual-based | Click the blue button |
| Icon-based | Click the gear icon |
| Absolute Spatial | Click the button in the upper-right corner |
| Relative Spatial | Click the button below the password field |
| Structural | Click the Save button in the dialog |
| State-based | Select the unchecked checkbox |
| Ordinal | Select the third item in the list |
| Compositional | Click the blue button below the password field |

An instruction can belong to more than one category.

These categories allow the evaluation to measure individual model capabilities alongside overall accuracy.

## 6. Experimental Design

### 6.1. Architecture Comparison

| Experiment | Architecture |
|---|---|
| Exp 1 | CNN + Text Encoder + MLP Regression |
| Exp 2 | CNN + Text Encoder + Cross-Attention + Regression Head |
| Exp 3 | CNN + Text Encoder + Heatmap Prediction |
| Exp 4 | Vision Transformer + Text Encoder + Cross-Attention |
| Exp 5 | CNN + Text Encoder + Cross-Attention + Heatmap Prediction |
| Exp 6 | Knowledge Distillation from a GUI Grounding VLM |

### 6.2. Ablation Study by Information Source

| Experiment | Visual | Spatial Encoding | OCR | Contextual Attention | Auxiliary Learning |
|---|---|---|---|---|---|
| Baseline | Yes | No | No | No | No |
| Ablation 1 | Yes | Yes | No | No | No |
| Ablation 2 | Yes | Yes | Yes | No | No |
| Ablation 3 | Yes | Yes | Yes | Yes | No |
| Ablation 4 | Yes | Yes | Yes | Yes | Yes |

Visual features may already capture some spatial, textual, and contextual information. The table shows which mechanisms each experiment explicitly adds.

In addition to adding components sequentially, remove each component individually from the full model to assess its contribution and how the components depend on one another.

### 6.3. Model Evaluation

| Metric | Purpose |
|---|---|
| Point Accuracy | Measure the proportion of predicted points that fall inside the target bounding box |
| IoU | Measure the overlap between the predicted and ground-truth bounding boxes |
| Accuracy by Instruction Category | Evaluate the model's ability to use each type of information |
| Parameters | Measure the number of model parameters |
| Model Size | Measure the storage required for the model weights |
| Inference Latency | Measure the time required for inference |
| RAM Usage | Measure system memory usage |
| VRAM Usage | Measure GPU memory usage |

Use the same datasets, data splits, and evaluation conditions across experiments to ensure a fair comparison.

## 7. Research Direction

The initial architecture combines **Cross-Attention with Heatmap Prediction** so the model can learn how a Vietnamese instruction relates to each spatial region of the interface.

The main research questions are as follows.

- Which types of information contribute most to Vietnamese GUI Visual Grounding accuracy?
- What information can pretrained encoders capture without additional processing mechanisms?
- Which types of information require dedicated branches?
- Which methods for representing and combining information are most effective?
- Does multi-task learning improve the model's understanding of semantics, structure, and spatial relationships?
- How can the model balance accuracy, model size, and inference cost?

The ultimate goal is to build a Vietnamese GUI Visual Grounding model that makes effective use of multimodal information and achieves high accuracy with a small model and low computational cost.

The proposed architectures and strategies are research hypotheses that require experimental validation.
