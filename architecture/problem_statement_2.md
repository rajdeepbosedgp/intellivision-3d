# INTELLIVISION 3D — Problem Statement 2: 2D Spatial & 3D Metrology Architecture

## 1. Scope & Engineering Honesty

The supplied datasets (`Dataset1` and `TestCase2`) consist of **uncalibrated 2D RGB photographs** (`BG_00*.png`), **2D CAD renders** (`FG_00.png`), **2D stencil segmentation masks** (`Mask_00_00.bmp`), and **part-to-stencil JSON mappings** (`0000.json`).

A single uncalibrated 2D photograph cannot establish true physical dimensions (millimeters) or out-of-plane depth (`Z`) due to projective scale ambiguity. Accordingly, **INTELLIVISION 3D** separates its spatial verification architecture into two explicit operating levels:

- **Level A (Implemented)**: 2D image-space geometric alignment, perspective/scale estimation, and local component displacement tracking.
- **Level B (Proposed Industrial Extension)**: Calibrated 3D CAD-to-Point-Cloud metrology for true metric placement, orientation, and dimensional tolerance verification (`|ΔD| <= T`).

---

## 2. Level A — Implemented 2D Image-Space Spatial Analysis

Using the validated CAD-to-Real homography `H` and bounded local search in `engine/spatial_analysis.py` and `engine/component_detector.py`, the current system computes:

1. **Global Affine/Perspective Decomposition**: Singular-value scales `(s_x, s_y)`, in-plane rotation `θ`, translation `(t_x, t_y)`, and perspective norm `||(H_20, H_21)||_2`.
2. **Expected vs. Detected Centroid Shift**: `ΔP_2D = (x_det - x_exp, y_det - y_exp)` and `||ΔP_2D||_2` in pixels, plus size-normalized displacement `||ΔP_2D||_2 / sqrt(w * h)`.
3. **Observability & Completeness**: Analytic in-bounds fraction, glare/shadow degradation, and bidirectional edge support.

---

## 3. Level B — Proposed Calibrated 3D Metrology Architecture

```mermaid
flowchart LR
    A["3D CAD (STEP / B-Rep)<br/>OpenCascade (pythonOCC)"] --> B["Nominal Surface Mesh &<br/>GD&T Tolerances (T)"]
    C["Calibrated Industrial Camera<br/>(OpenCV Intrinsics K, Extrinsics)"] --> D["RGB-D / Structured-Light<br/>Metric Point Cloud (P_real)"]
    B --> E["Coarse 3D Registration<br/>FPFH + RANSAC (Open3D)"]
    D --> E
    E --> F["Fine 3D Alignment<br/>Point-to-Plane ICP (Open3D)"]
    F --> G["Component-Level 6-DoF Pose<br/>& Signed Deviation (ΔP, ΔD)"]
    G --> H["Tolerance Gate<br/>|ΔD| <= T (GD&T Spec)"]
    H --> I["Color-Coded 3D Deviation Map<br/>Green / Yellow / Red / Grey"]
```

### Processing Stages

| Stage | Technology | Responsibility |
| :--- | :--- | :--- |
| **1. CAD B-Rep Extraction** | OpenCascade (`pythonOCC`) | Parse STEP/IGES geometry, extract nominal fastener axes, mating planes, and engineering tolerances `T`. |
| **2. Camera & Sensor Calibration** | OpenCV Calibration | Establish camera intrinsics `K`, distortion coefficients, and hand-eye / fixture extrinsics. |
| **3. 3D Surface Acquisition** | RGB-D / Structured-Light Scanner | Capture dense metric 3D point cloud `P_real` with known millimeter scale. |
| **4. Coarse-to-Fine 3D Registration** | Open3D (`FPFH` + `RANSAC` + `ICP`) | Align `P_real` to the nominal CAD mesh in a shared 3D coordinate frame. |
| **5. Component 6-DoF Pose & Deviation** | Open3D + SciPy | Compute per-component translation `ΔP = P_real - P_CAD`, axis tilt `Δθ`, and dimensional delta `ΔD = D_real - D_CAD`. |
| **6. Tolerance Verification** | Engineering GD&T Rules | Evaluate `|ΔD| <= T` against CAD specification tolerances (never arbitrary thresholds). |
| **7. Color-Coded Deviation Map** | Open3D / Plotly | Green: within tolerance; Yellow: near limit; Red: out of tolerance; Grey: insufficient scan coverage. |
