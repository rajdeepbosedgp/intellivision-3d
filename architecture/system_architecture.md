# INTELLIVISION 3D — System Architecture

## Overview

**INTELLIVISION 3D** is an AI-powered CAD-to-Reality industrial assembly inspection platform. Its core computer vision engine (`engine/`) is completely decoupled from the Streamlit presentation layer (`app/`), enabling headless CLI evaluation, automated testing, and future API integration without rewriting inspection logic.

```mermaid
flowchart TD
    A["Input Dataset<br/>(FG_00.png, Mask_00_00.bmp, 0000.json, BG_00*.png)"] --> B["1. CAD Intelligence Engine<br/>(engine/cad_parser.py)"]
    B --> C["2. Image Preprocessor<br/>(engine/image_preprocessor.py)"]
    C --> D["3. Adaptive Registration<br/>(engine/registration.py + registration_metrics.py)"]
    D --> E["4. Fragment-Aware Spatial Analysis<br/>(engine/spatial_analysis.py)"]
    E --> F["5. Multi-Signal Component Verification<br/>(engine/component_detector.py)"]
    F --> G["6. Persistence & Reporting<br/>(engine/storage.py + report_generator.py)"]
    G --> H["7. Industrial Dashboard<br/>(app/main.py + pages/)"]
```

## Module Responsibilities

| Module | Responsibility |
| :--- | :--- |
| `engine/config.py` | Configurable family rules, verification weights, registration gates, and 5-state status palette. |
| `engine/cad_parser.py` | Schema-agnostic JSON parsing, stencil mask extraction, connected-component audit, and `MASK_ANOMALY` flagging. |
| `engine/image_preprocessor.py` | Gray/BGR/BGRA loading, CLAHE, Gaussian denoising, Sobel gradient magnitude, Canny edges, and CAD foreground masking. |
| `engine/registration.py` & `registration_metrics.py` | SIFT/RootSIFT + `USAC_MAGSAC`, multi-scale silhouette fallback, 2-stage ECC refinement, geometric sanity gates, and bidirectional edge support. |
| `engine/spatial_analysis.py` | Significant fragment extraction, perspective mask warping, analytic in-bounds coverage, and local displacement computation. |
| `engine/component_detector.py` | Bounded local search, 4-signal fusion (Gradient NCC, Edge Support, HOG Similarity, Local Contrast), core-vs-rim empty-hole discrimination, and explainable overlays. |
| `engine/storage.py` | Idempotent SQLite persistence (`outputs/inspections.db`) for historical runs and comparisons. |
| `engine/report_generator.py` | ReportLab PDF inspection reports, JSON payloads, and component-level CSV exports. |
| `engine/pipeline.py` | Headless end-to-end service orchestrator (`run_inspection`). |
| `app/` | Multi-page Streamlit industrial interface backed directly by `engine/`. |
