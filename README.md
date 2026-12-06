# INTELLIVISION 3D

**AI-Powered CAD-to-Reality Assembly Inspection System**

---

## 1. Project Overview & Problem Statement

Industrial quality assurance requires verifying that physical manufactured assemblies match their digital CAD specifications. Manual inspection of multi-fastener assemblies is slow, error-prone, and lacks traceable evidence.

**INTELLIVISION 3D** addresses two core engineering problems:

1. **Problem Statement 1 (Working Application)**: Given a physical assembly photograph, a digital CAD render, a stencil segmentation mask, and a part-to-pixel JSON mapping, dynamically identify every expected CAD component and classify whether it is **PRESENT**, **MISSING**, **UNCERTAIN**, or affected by a **MASK_ANOMALY**, with explainable visual highlights and downloadable reports.
2. **Problem Statement 2 (Spatial & 3D Architecture)**: Provide implemented 2D image-space geometric alignment and local displacement analysis alongside a credible, high-level calibrated 3D metrology architecture for future physical position and dimensional tolerance verification (`|ΔD| <= T`).

---

## 2. Key Capabilities & Differentiators

- **Schema-Agnostic CAD Intelligence**: Dynamically discovers datasets and parses varying JSON top-level structures (`"Mask_00_00.bmp"`, `"0000_00.bmp"`, or root lists) using `StencilValue` as the authoritative component ID, without hardcoding part names, counts, or filenames.
- **Mask Integrity Auditing**: Detects empty or invalid CAD masks (`EMPTY_MASK`, `TINY_MASK`, `FRAGMENTED_MASK`) and flags them as `MASK_ANOMALY` instead of falsely reporting them as physically missing.
- **Domain-Gap-Resistant Registration**: Combines SIFT/RootSIFT + `USAC_MAGSAC` with a multi-scale silhouette NCC + 2-stage ECC (`MOTION_AFFINE` -> `MOTION_HOMOGRAPHY`) fallback, gated by geometric sanity checks and bidirectional edge overlap (`cad_to_real_support`, `real_to_cad_support`, `symmetric_edge_overlap`).
- **Fragment-Aware Verification**: Splits disconnected component masks into significant fragments and aggregates evidence by area importance so wide union bounding boxes do not dilute local matching.
- **Multi-Signal Evidence & Hole Discrimination**: Fuses four independent visual cues (Gradient NCC, Edge Support, HOG Similarity, Local Contrast) with core-vs-rim gradient analysis to distinguish protruding fastener heads from empty mounting holes.
- **Four-State Confidence-Aware Classification**: Separates `PRESENT`, `MISSING`, `UNCERTAIN`, and `MASK_ANOMALY` so glare, shadow, occlusion, or weak registration never force unreliable binary defects.
- **Decoupled Architecture**: The Python CV engine (`engine/`) is completely independent of the Streamlit frontend (`app/`), enabling headless CLI evaluation, automated testing, and future API integration.

---

## 3. System Architecture

```mermaid
flowchart TD
    A["Input Dataset<br/>FG_00.png | Mask_00_00.bmp | 0000.json | BG_00*.png"] --> B["1. CAD Intelligence Engine<br/>engine/cad_parser.py"]
    B --> C["2. Image Preprocessor<br/>engine/image_preprocessor.py"]
    C --> D["3. Adaptive Registration & Sanity Gates<br/>engine/registration.py + registration_metrics.py"]
    D --> E["4. Fragment-Aware Spatial Analysis<br/>engine/spatial_analysis.py"]
    E --> F["5. Multi-Signal Component Verification<br/>engine/component_detector.py"]
    F --> G["6. Persistence & Reporting<br/>engine/storage.py + report_generator.py"]
    G --> H["7. Industrial Streamlit Dashboard<br/>app/main.py + app/pages/"]
```

---

## 4. Directory Structure

```text
INTELLIVISION-3D/
├── .streamlit/
│   └── config.toml                          # Dark graphite industrial UI theme
├── app/
│   ├── main.py                              # Page 1: Inspection Command Center
│   ├── components/
│   │   └── theme.py                         # Shared CSS, KPI cards, status badges, HTML tables
│   └── pages/
│       ├── 1_Visual_Inspection_Workspace.py # Page 2: Overlays & interactive component inspector
│       ├── 2_Component_Explorer.py          # Page 3: Searchable/sortable component inventory
│       ├── 3_Spatial_2D_and_3D_Arch.py      # Page 4: Implemented 2D analysis & 3D architecture
│       └── 4_Inspection_History.py          # Page 5: SQLite history & run comparison
├── engine/
│   ├── config.py                            # Family weights, thresholds, status palette
│   ├── cad_parser.py                        # Schema-agnostic JSON + stencil mask parser
│   ├── image_preprocessor.py                # CLAHE, denoising, Sobel, Canny, foreground masking
│   ├── registration.py                      # SIFT/RootSIFT + MAGSAC + Silhouette/ECC fallback
│   ├── registration_metrics.py              # Homography sanity gates & bidirectional edge metrics
│   ├── spatial_analysis.py                  # Fragment extraction, mask warping, 2D displacement
│   ├── component_detector.py                # Local search, 4-signal fusion, hole discrimination
│   ├── storage.py                           # Idempotent SQLite persistence (outputs/inspections.db)
│   ├── report_generator.py                  # ReportLab PDF, JSON, and CSV exports
│   └── pipeline.py                          # Headless end-to-end inspection service
├── scripts/
│   ├── dataset_forensics.py                 # Stage 1 dataset audit & visual inventory
│   ├── evaluate_registration.py             # Phase 2 registration benchmark across all photos
│   └── evaluate_detection.py                # Phase 3 component verification across all photos
├── architecture/
│   ├── system_architecture.md               # Core 7-module architecture documentation
│   └── problem_statement_2.md               # 2D spatial vs. calibrated 3D metrology design
├── docs/assets/                             # Live screenshots captured from the running app
├── tests/
│   ├── test_cad_parser.py
│   ├── test_registration.py
│   ├── test_component_detector.py
│   └── test_app_and_reporting.py
├── 0000.json, FG_00.png, Mask_00_00.bmp, BG_00*.png   # Dataset1 (tracked in Git)
├── TestCase2-20261206T133343Z-1-001/TestCase2/        # TestCase2 (tracked in Git)
├── requirements.txt
├── requirements-lock.txt
└── README.md
```

---

## 5. Technology Stack

| Layer | Technology |
| :--- | :--- |
| Language & Runtime | Python 3.12.10 |
| Computer Vision & Geometry | OpenCV (`opencv-contrib-python` 5.1.0), NumPy, SciPy, scikit-image, Pillow |
| Frontend Dashboard | Streamlit, Plotly |
| Reporting & Persistence | ReportLab (PDF), SQLite (`sqlite3`), JSON, CSV |
| Testing | Pytest |

---

## 6. Inspection Pipeline Explained

1. **CAD Parsing (`engine/cad_parser.py`)**: Reads the JSON mapping regardless of top-level key, extracts per-stencil masks, computes bounding boxes, centroids, pixel areas, contours, and connected components, classifies parts into geometric families (`STRUCTURAL`, `WASHER`, `NUT_BOLT`, `UNKNOWN`), and flags empty or fragmented masks.
2. **Image Preprocessing (`engine/image_preprocessor.py`)**: Loads Grayscale, BGR, or BGRA inputs, normalizes working resolution while tracking scale factors, applies CLAHE and Gaussian denoising, extracts Sobel gradient magnitudes and Canny edges, and masks the CAD foreground using `StencilValue > 0`.
3. **Feature-Based & Silhouette Registration (`engine/registration.py`)**: Extracts SIFT/RootSIFT features, filters matches with Lowe's ratio test and duplicate suppression, and estimates homography via `cv2.USAC_MAGSAC`. When synthetic-to-real SIFT correspondences are insufficient, a multi-scale Sobel silhouette matcher ranks scale candidates by bidirectional edge support and in-bounds completeness.
4. **Homography Refinement & Validation (`engine/registration_metrics.py`)**: Runs 2-stage ECC (`MOTION_AFFINE` -> `MOTION_HOMOGRAPHY`) on Sobel gradient maps, keeping the baseline transform if ECC degrades alignment. Rejects singular, non-finite, reflected, clipped, or distorted homographies.
5. **Component Segmentation & Fragment Analysis (`engine/spatial_analysis.py`)**: Splits each valid component mask into significant connected fragments (`>= max(40px, 5% area)`), warps each fragment into real-image coordinates, and evaluates analytic in-bounds coverage.
6. **Local Search & Evidence Scoring (`engine/component_detector.py`)**: Compensates for bounded 3D parallax via a size-proportional local search window, then computes four independent signals (`grad_ncc`, `edge_support`, `hog_similarity`, `local_contrast`) plus `core_grad_energy` and `hole_likelihood` to detect empty mounting holes.
7. **Four-State Classification**:
   - **PRESENT**: Strong multi-signal match within expected tolerance and observable ROI.
   - **MISSING**: High-confidence global registration, observable ROI, and multiple independent signals (or empty-hole core-vs-rim signature) confirming physical absence.
   - **UNCERTAIN**: Conflicting signals, glare/shadow, partial occlusion, competing neighbor peaks, or `LOW_CONFIDENCE`/`FAILED` registration.
   - **MASK_ANOMALY**: Empty or invalid CAD source mask — excluded from physical missing-part counts.
8. **Report Generation & Persistence (`engine/report_generator.py`, `engine/storage.py`)**: Saves runs idempotently by `run_uid` into `outputs/inspections.db` and exports ReportLab PDF reports, JSON payloads, and component-level CSVs.

---

## 7. Application Screenshots

All screenshots below were captured directly from the live running Streamlit application.

### Page 1 — Inspection Command Center
![Inspection Command Center](docs/assets/page1_command_center.png)

### Page 2 — Visual Inspection Workspace
![Visual Inspection Workspace](docs/assets/page2_visual_workspace.png)

### Page 3 — Component Explorer
![Component Explorer](docs/assets/page3_component_explorer.png)

### Page 4 — Spatial Analysis & 3D Architecture
![Spatial Analysis & 3D Architecture](docs/assets/page4_spatial_3d_arch.png)

### Page 5 — Inspection History
![Inspection History](docs/assets/page5_inspection_history.png)

---

## 8. Installation & Launch (Windows / Python 3.12)

Both original assignment datasets are included directly in this repository (no Git LFS or external download required).

```powershell
git clone <repository-url>
cd INTELLIVISION-3D
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Launch the Streamlit application from the repository root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

---

## 9. Dataset Structure

- **Dataset1** (repository root): `FG_00.png` (CAD), `Mask_00_00.bmp` (`3024 x 4032`, Red-channel stencil), `0000.json` (32 entries: 29 valid masks, 3 `EMPTY_MASK` anomalies `#29–#31`), and 4 physical photographs (`BG_00.png`, `BG_00_TestImage.png`, `BG_00_TestImage2.png`, `BG_00_TestImage3.png`).
- **TestCase2** (`TestCase2-20261206T133343Z-1-001/TestCase2/`): `FG_00.png` (CAD), `Mask_00_00.bmp` (`2176 x 2902`, Red-channel stencil), `0000.json` (32 entries: 22 valid masks, 10 `EMPTY_MASK` anomalies, 2 `FRAGMENTED_MASK` entries), and `BG_00.png`.

---

## 10. Reproducible Demonstration Workflow

1. Launch the app and open **Inspection Command Center** (`Page 1`).
2. Select **Dataset1** and **BG_00_TestImage.png**, then click **Run Inspection**.
   - **Observed Result**: `DEFECT_DETECTED_MISSING_PARTS` (`Present: 12`, `Missing: 4`, `Uncertain: 13`, `Mask Anomaly: 3`, `Completeness: 41.4%`, `Registration: SUCCESS`).
   - Open **Visual Inspection Workspace** (`Page 2`): `#10 large_washer_1` is flagged **MISSING** (`grad_ncc = 0.17`, `edge_support = 0.00`, `local_contrast = 0.15`, `fused = 0.22`) at the painted-over top-right corner, with zoomed CAD vs. Real crops confirming absence.
3. Select **TestCase2** and **BG_00.png**, then click **Run Inspection**.
   - **Observed Result**: `DEFECT_DETECTED_MISSING_PARTS` (`Present: 13`, `Missing: 2`, `Uncertain: 7`, `Mask Anomaly: 10`, `Completeness: 59.1%`, `Registration: SUCCESS`).
   - Both missing inner-plate bolts (`#30 Bolts_M8_2` and `#31 Bolts_M8_1`) are flagged **MISSING** via `EMPTY_HOLE_DETECTED` (circular rim edges present without fastener head relief or core gradient energy).
4. Filter components by `MISSING` / `UNCERTAIN` on `Page 2` or `Page 3`, download the **PDF**, **JSON**, or **CSV** report on `Page 1`, and inspect or compare stored runs on **Inspection History** (`Page 5`).

---

## 11. Problem Statement 2 — 2D Analysis vs. Proposed 3D Metrology Architecture

- **Implemented (2D Image Space)**: Global homography decomposition (scale, rotation, translation, perspective norm), local component pixel displacement `ΔP_2D`, and normalized shift residuals.
- **Proposed Future Extension (Calibrated 3D Metrology)**: Detailed in [`architecture/problem_statement_2.md`](architecture/problem_statement_2.md), integrating OpenCascade (`pythonOCC`) B-Rep CAD extraction, OpenCV camera calibration, RGB-D/structured-light point-cloud capture, Open3D `FPFH + RANSAC + ICP` registration, and signed surface deviation checks (`|ΔD| <= T`) against GD&T engineering tolerances.

---

## 12. Honest Limitations

- **No Physical 3D Measurement**: The current uncalibrated 2D RGB pipeline cannot measure physical depth (`Z`) or true millimeter dimensions.
- **Uncalibrated Evidence Scores**: `alignment_confidence` and `detection_confidence` are deterministic heuristic evidence scores in `[0.0, 1.0]`, not calibrated statistical probabilities.
- **Conservative Uncertainty**: Deeply shadowed interior fasteners or tiny CAD slivers remain `UNCERTAIN` for human review rather than forcing unreliable `PRESENT` or `MISSING` decisions.
- **Unlabeled Test Corpus**: Because ground-truth defect labels are not supplied for all test photographs (`BG_00_TestImage2.png`, `BG_00_TestImage3.png`), precision/recall percentages are not fabricated.

---

## 13. Testing, Reporting & Future Scope

- **Automated Tests**: `.\.venv\Scripts\python.exe -m pytest tests/ -v` — **35 passed** across CAD parsing, registration, component detection, SQLite persistence, and PDF/JSON/CSV reporting.
- **Exports**: Every inspection generates a ReportLab **PDF** report (metadata, registration diagnostics, visual overlay, flagged component table, methodology/limitations), **JSON** payload, and **CSV** inventory.
- **Future Scope**: Calibrated RGB-D / stereo 3D point-cloud integration (Open3D + OpenCascade), assembly dependency graph rules (bolt-washer-nut completeness), and calibrated confidence curves on labeled industrial datasets.

---

## 14. Conclusion

INTELLIVISION 3D delivers a modular, explainable, and reproducible CAD-to-Reality assembly inspection system that combines robust geometric registration, fragment-aware multi-signal verification, empty-hole discrimination, SQLite persistence, and an industrial multi-page Streamlit interface backed by 35 passing automated tests.
