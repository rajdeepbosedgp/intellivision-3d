# INTELLIVISION 3D

**AI-Powered CAD-to-Reality Assembly Inspection System**

INTELLIVISION 3D compares physical manufactured assemblies against their digital CAD renders, segmentation masks, and part mappings to detect missing components, flag mask anomalies, track local 2D placement residuals, and generate explainable visual and PDF inspection reports.

---

## 1. Problem Statements Addressed

- **Problem Statement 1 (Working Implementation)**: Dynamically parse CAD part mappings and stencil masks, align the CAD reference to physical photographs, and classify each expected component as `PRESENT`, `MISSING`, `UNCERTAIN`, or `MASK_ANOMALY` with visual highlights and evidence breakdowns.
- **Problem Statement 2 (Spatial & 3D Architecture)**: Provide implemented 2D image-space displacement/perspective analysis alongside a calibrated 3D CAD-to-Point-Cloud metrology architecture (`architecture/problem_statement_2.md`) for true metric dimensional and placement verification.

---

## 2. Key Features

- **Schema-Agnostic CAD Intelligence**: Dynamically discovers datasets and parses differing JSON top-level keys (`"Mask_00_00.bmp"`, `"0000_00.bmp"`, or root lists) using `StencilValue` as the authoritative identifier.
- **Mask Integrity Auditing**: Flags empty or invalid CAD masks as `MASK_ANOMALY` rather than falsely reporting them as physically missing.
- **Domain-Gap-Resistant Registration**: Combines SIFT/RootSIFT + `USAC_MAGSAC` with a multi-scale silhouette NCC + 2-stage ECC (`MOTION_AFFINE` -> `MOTION_HOMOGRAPHY`) fallback, gated by geometric sanity checks and bidirectional edge overlap (`cad_to_real_support`, `real_to_cad_support`, `symmetric_edge_overlap`).
- **Fragment-Aware Component Verification**: Evaluates significant connected fragments independently and aggregates evidence by area importance.
- **4-Signal Fusion + Empty-Hole Discrimination**: Combines Gradient NCC, Edge Support, HOG Similarity, and Local Contrast with core-vs-rim gradient analysis to distinguish protruding bolt heads from empty mounting holes.
- **Industrial Multi-Page Streamlit Application**: Command Center, Visual Inspection Workspace, Component Explorer, Spatial 2D & 3D Architecture, and SQLite-backed Inspection History.
- **Automated Reporting**: Exportable ReportLab PDF reports, JSON results, and CSV component inventories.

---

## 3. Live Application Screenshots

### Inspection Command Center
![Inspection Command Center](docs/assets/page1_command_center.png)

### Visual Inspection Workspace
![Visual Inspection Workspace](docs/assets/page2_visual_workspace.png)

### Component Explorer
![Component Explorer](docs/assets/page3_component_explorer.png)

### Spatial Analysis & 3D Architecture
![Spatial Analysis & 3D Architecture](docs/assets/page4_spatial_3d_arch.png)

### Inspection History (SQLite)
![Inspection History](docs/assets/page5_inspection_history.png)

---

## 4. Dataset Structure

The original assignment datasets (`Dataset1` and `TestCase2`) are **included directly in this repository** (no Git LFS or external download required) and are dynamically discovered without hardcoding filenames, component names, or stencil IDs:

```text
INTELLIVISION-3D/
├── 0000.json                              # Dataset1 part-to-stencil mapping (32 entries)
├── FG_00.png                              # Dataset1 CAD reference render
├── Mask_00_00.bmp                         # Dataset1 segmentation mask (3024 x 4032)
├── BG_00.png                              # Dataset1 physical reference photo
├── BG_00_TestImage.png                    # Dataset1 test photo (missing top-right fastener)
├── BG_00_TestImage2.png                   # Dataset1 test photo 2
├── BG_00_TestImage3.png                   # Dataset1 test photo 3
└── TestCase2-20261206T133343Z-1-001/
    └── TestCase2/
        ├── 0000.json                      # TestCase2 part-to-stencil mapping (32 entries)
        ├── FG_00.png                      # TestCase2 CAD reference render
        ├── Mask_00_00.bmp                 # TestCase2 segmentation mask (2176 x 2902)
        └── BG_00.png                      # TestCase2 physical photo
```

- **Dataset 1**: 32 mapped entries — 29 valid masks, 3 `EMPTY_MASK` anomalies (`#29–#31`).
- **TestCase2**: 32 mapped entries — 22 valid masks, 10 `EMPTY_MASK` anomalies, 2 `FRAGMENTED_MASK` entries.

---

## 5. Installation & Execution

### Prerequisites
- Python **3.12.10**
- Windows / Linux environment
- Standard `git clone` (no Git LFS required)

### Setup & Launch
```powershell
git clone <repository-url>
cd INTELLIVISION-3D
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

### Run CLI Evaluation & Tests
```powershell
# Run full automated test suite
.\.venv\Scripts\python.exe -m pytest tests/ -v

# Run Stage 1 dataset forensics
.\.venv\Scripts\python.exe scripts\dataset_forensics.py

# Run Phase 2 registration evaluation across all 5 photos
.\.venv\Scripts\python.exe scripts\evaluate_registration.py

# Run Phase 3 component presence evaluation across all 5 photos
.\.venv\Scripts\python.exe scripts\evaluate_detection.py
```

---

## 6. Evaluation Summary & Limitations

Evaluated across all five supplied physical photographs (`outputs/inspection/inspection_report.md`):

| Dataset | Physical Image | Reg Status | Present | Missing | Uncertain | Mask Anomaly | Completeness |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `Dataset1` | `BG_00.png` | `SUCCESS` | 15 | 0 | 14 | 3 | 51.7% |
| `Dataset1` | `BG_00_TestImage.png` | `SUCCESS` | 12 | 4 | 13 | 3 | 41.4% |
| `Dataset1` | `BG_00_TestImage2.png` | `SUCCESS` | 14 | 0 | 15 | 3 | 48.3% |
| `Dataset1` | `BG_00_TestImage3.png` | `SUCCESS` | 14 | 0 | 15 | 3 | 48.3% |
| `TestCase2` | `BG_00.png` | `SUCCESS` | 13 | 2 | 7 | 10 | 59.1% |

- **Verified Defect Cases**: Correctly flags `#10 large_washer_1` as `MISSING` in `Dataset1/BG_00_TestImage.png` (painted-over top-right fastener) and `#30 Bolts_M8_2` + `#31 Bolts_M8_1` as `MISSING` (`EMPTY_HOLE_DETECTED`) in `TestCase2/BG_00.png`.
- **Limitations**:
  - Current 2D RGB inspection does not measure true physical 3D depth or millimeter dimensions (see [`architecture/problem_statement_2.md`](architecture/problem_statement_2.md)).
  - `alignment_confidence` and `detection_confidence` are deterministic evidence scores, not calibrated statistical probabilities.
  - Because ground-truth defect labels are not supplied for `BG_00_TestImage2.png` and `BG_00_TestImage3.png`, precision/recall metrics are not fabricated.
