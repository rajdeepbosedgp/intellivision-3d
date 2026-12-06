"""INTELLIVISION 3D — Page 4: Spatial Analysis & 3D Metrology Architecture."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import streamlit as st

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from app.components.theme import (
    get_active_inspection,
    render_industrial_table,
    render_page_header,
    render_sidebar_active_info,
)
from engine.config import PROJECT_NAME

st.set_page_config(
    page_title=f"{PROJECT_NAME} | Spatial Analysis & 3D Architecture",
    layout="wide",
)

render_page_header("Spatial Analysis & 3D Architecture")
render_sidebar_active_info()

tab_2d, tab_3d = st.tabs(
    [
        "Implemented 2D Image-Space Analysis",
        "Proposed 3D Calibrated Metrology Architecture (Problem Statement 2)",
    ]
)

with tab_2d:
    st.subheader("Implemented 2D Image-Based Registration & Local Displacement")
    st.info(
        "Scope Note: The current engine operates strictly on uncalibrated 2D RGB photographs "
        "and CAD renders. Pixel displacements below reflect 2D image-plane registration residuals "
        "and local parallax compensation — they do NOT measure physical 3D depth or millimeter dimensions."
    )

    active = get_active_inspection()
    if active is None:
        st.warning("No active inspection loaded.")
    else:
        reg = active["registration"]
        H_raw = reg.get("homography")
        if H_raw is not None:
            H = np.array(H_raw, dtype=np.float64)
            _, svals, _ = np.linalg.svd(H[:2, :2])
            rot_deg = math.degrees(math.atan2(H[1, 0], H[0, 0]))
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Scale X / Y", f"{svals[0]:.3f} / {svals[1]:.3f}")
            c2.metric("In-Plane Rotation", f"{rot_deg:.2f}°")
            c3.metric("Translation (tx, ty)", f"({H[0,2]:.1f}, {H[1,2]:.1f}) px")
            c4.metric("Perspective Norm", f"{math.hypot(H[2,0], H[2,1]):.2e}")

        disp_rows: List[Dict[str, Any]] = []
        for c in active["summary"].get("components", []):
            if c.get("local_displacement_px") is not None:
                disp_rows.append(
                    {
                        "Stencil": c["stencil_value"],
                        "Component": c["name"],
                        "Family": c["family"],
                        "Status": c["status"],
                        "Expected Centroid (px)": str(c["expected_centroid"]),
                        "Detected Centroid (px)": str(c["detected_centroid"]),
                        "Local Shift (px)": round(float(c["local_displacement_px"]), 2),
                        "Normalized Shift": round(float(c.get("normalized_displacement") or 0.0), 4),
                    }
                )
        if disp_rows:
            st.markdown("**Measured 2D Local Component Displacements (Parallax / Alignment Residuals)**")
            render_industrial_table(disp_rows, max_height_px=420)

with tab_3d:
    st.subheader("Proposed High-Level 3D Dimensional & Placement Verification Architecture")
    st.markdown(
        "To verify true physical position (`ΔP = P_real - P_CAD`) and engineering dimensional "
        "conformity (`|ΔD| <= T`) in millimeters, **INTELLIVISION 3D** extends the 2D manifest "
        "and verification pipeline into a calibrated 3D metrology architecture:"
    )

    arch_stages = [
        {
            "Stage": "1. 3D CAD B-Rep Extraction",
            "Technology": "OpenCascade (pythonOCC)",
            "Function": "Extract nominal 3D surfaces, fastener axes, mating planes, and GD&T tolerances T from STEP/IGES.",
        },
        {
            "Stage": "2. Camera & Sensor Calibration",
            "Technology": "OpenCV Stereo / Hand-Eye Calibration",
            "Function": "Establish camera intrinsics K, lens distortion, and rigid sensor-to-fixture extrinsics.",
        },
        {
            "Stage": "3. 3D Surface Acquisition",
            "Technology": "Industrial RGB-D / Structured-Light Scanner",
            "Function": "Capture dense metric point cloud P_real of the physical assembly.",
        },
        {
            "Stage": "4. Coarse-to-Fine 3D Registration",
            "Technology": "Open3D (FPFH + RANSAC + Point-to-Plane ICP)",
            "Function": "Align scanned point cloud into the nominal CAD coordinate frame.",
        },
        {
            "Stage": "5. Component-Level 6-DoF Pose & Tolerance Check",
            "Technology": "Open3D + SciPy Geometric Fitting",
            "Function": "Evaluate signed surface deviation, fastener protrusion/axis tilt, and |ΔD| <= T.",
        },
        {
            "Stage": "6. Color-Coded 3D Deviation Map",
            "Technology": "Plotly / Open3D Mesh Visualizer",
            "Function": "Render Green (within tolerance), Yellow (near limit), Red (out of tolerance), Grey (unscanned).",
        },
    ]
    render_industrial_table(arch_stages, max_height_px=340)

    st.markdown(
        """
        **Why 2D Alone Cannot Perform True Metrology:**
        - A single uncalibrated 2D photograph suffers from projective scale ambiguity (depth `Z` cannot be separated from physical size).
        - Out-of-plane fastener protrusion, thread engagement, and surface flatness require metric 3D point clouds or calibrated multi-view stereo.
        - Engineering pass/fail tolerances `T` must originate from CAD GD&T specifications, never arbitrary pixel thresholds.
        """
    )
