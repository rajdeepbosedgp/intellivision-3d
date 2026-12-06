"""INTELLIVISION 3D — Page 2: Visual Inspection Workspace."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from app.components.theme import (
    STATUS_HEX,
    get_active_inspection,
    render_industrial_table,
    render_page_header,
    render_sidebar_active_info,
    status_badge_html,
)
from engine.config import INSPECTION_DIR, PROJECT_NAME, REGISTRATION_DIR

st.set_page_config(
    page_title=f"{PROJECT_NAME} | Visual Inspection Workspace",
    layout="wide",
)

render_page_header("Visual Inspection Workspace")
render_sidebar_active_info()

active = get_active_inspection()
if active is None:
    st.warning("No active inspection loaded. Please run or select an inspection first.")
    st.stop()

summary = active["summary"]
reg = active["registration"]
manifest = active["manifest"]
ds_name = active["dataset_name"]
real_stem = Path(active["real_image_name"]).stem

reg_dir = REGISTRATION_DIR / ds_name / real_stem
insp_dir = INSPECTION_DIR / ds_name / real_stem


def _safe_show_image(path_str: Optional[str], caption: str) -> None:
    if path_str and Path(path_str).exists():
        st.image(path_str, caption=caption, use_container_width=True)
    else:
        st.info(f"Artifact not found on disk: `{path_str}`")


# Section 1: Multi-Panel Visual Overlays
st.subheader("1. Multi-Panel Visual Inspection")
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Component Inspection Overlay",
        "CAD vs Real Alpha Overlay",
        "Side-by-Side Comparison",
        "Original CAD & Real Inputs",
        "Flagged Evidence Sheet",
    ]
)

with tab1:
    insp_path = (summary.get("artifacts") or {}).get("component_inspection") or str(
        insp_dir / "component_inspection.png"
    )
    _safe_show_image(insp_path, "Green: PRESENT | Red: MISSING | Amber: UNCERTAIN")

with tab2:
    alpha_path = (reg.get("artifacts") or {}).get("alpha_overlay") or str(
        reg_dir / "alpha_overlay.png"
    )
    _safe_show_image(alpha_path, "Registered CAD-to-Real Alpha Overlay")

with tab3:
    sbs_path = (reg.get("artifacts") or {}).get("side_by_side") or str(
        reg_dir / "side_by_side.png"
    )
    _safe_show_image(sbs_path, "CAD Reference | Physical Photograph | Registered CAD")

with tab4:
    c_orig1, c_orig2 = st.columns(2)
    with c_orig1:
        _safe_show_image(active.get("cad_image_path"), f"CAD Reference ({Path(active.get('cad_image_path', '')).name})")
    with c_orig2:
        _safe_show_image(active.get("real_image_path"), f"Physical Photograph ({active.get('real_image_name')})")

with tab5:
    ev_path = (summary.get("artifacts") or {}).get("missing_uncertain_evidence") or str(
        insp_dir / "missing_uncertain_evidence.png"
    )
    _safe_show_image(ev_path, "Missing, Uncertain, and Mask-Anomaly Evidence Cards")

# Section 2: Interactive Component Inspector
st.divider()
st.subheader("2. Interactive Component Evidence Inspector")

components: List[Dict[str, Any]] = summary.get("components", [])
manifest_by_stencil = {c["stencil_value"]: c for c in manifest.get("components", [])}

f_col1, f_col2 = st.columns([1.4, 2.0])
with f_col1:
    selected_statuses = st.multiselect(
        "Filter by Classification",
        ["PRESENT", "MISSING", "UNCERTAIN", "MASK_ANOMALY"],
        default=["MISSING", "UNCERTAIN", "PRESENT", "MASK_ANOMALY"],
    )

filtered_comps = [c for c in components if c.get("status") in selected_statuses]
if not filtered_comps:
    st.info("No components match the selected status filter.")
    st.stop()

with f_col2:
    comp_labels = [
        f"#{c['stencil_value']:02d} {c['name']} [{c['status']}]"
        for c in filtered_comps
    ]
    # Default to first MISSING component if present for immediate inspection
    default_comp_idx = next(
        (i for i, c in enumerate(filtered_comps) if c.get("status") == "MISSING"),
        0,
    )
    chosen_label = st.selectbox("Select Component", comp_labels, index=default_comp_idx)
    chosen_idx = comp_labels.index(chosen_label)
    comp = filtered_comps[chosen_idx]

cad_meta = manifest_by_stencil.get(comp["stencil_value"], {})

left_pane, right_pane = st.columns([1.15, 1.35])

with left_pane:
    st.markdown(
        f"**Component:** `#{comp['stencil_value']:02d} {comp['name']}` (`{comp['component_id']}`)<br>"
        f"**Classification:** {status_badge_html(comp['status'])} &nbsp;&nbsp; "
        f"**Evidence Score:** `{comp['detection_confidence']:.3f}` &nbsp;&nbsp; "
        f"**Family:** `{comp['family']}`",
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    # Zoomed CAD vs Real ROI Crops
    cad_path = active.get("cad_image_path")
    real_path = active.get("real_image_path")
    z1, z2 = st.columns(2)

    def _crop_rgb(img_p: Optional[str], bbox: List[int], draw_box: bool = False, box_hex: str = "#38BDF8") -> Optional[np.ndarray]:
        if not img_p or not Path(img_p).exists():
            return None
        bx, by, bw, bh = bbox
        if bw <= 0 or bh <= 0:
            return None
        img = cv2.imread(img_p, cv2.IMREAD_COLOR)
        if img is None:
            return None
        pad = max(24, int(0.45 * max(bw, bh)))
        x0, y0 = max(0, bx - pad), max(0, by - pad)
        x1, y1 = min(img.shape[1], bx + bw + pad), min(img.shape[0], by + bh + pad)
        crop = img[y0:y1, x0:x1].copy()
        if draw_box:
            col_rgb = tuple(int(box_hex.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4))
            col_bgr = (col_rgb[2], col_rgb[1], col_rgb[0])
            cv2.rectangle(crop, (bx - x0, by - y0), (bx - x0 + bw, by - y0 + bh), col_bgr, 3)
        return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

    with z1:
        cad_bbox = cad_meta.get("bbox", [0, 0, 0, 0])
        cad_crop = _crop_rgb(cad_path, cad_bbox, draw_box=True, box_hex="#38BDF8")
        if cad_crop is not None:
            st.image(cad_crop, caption="Zoomed CAD Region", use_container_width=True)
        else:
            st.info("No CAD crop (MASK_ANOMALY or missing CAD file)")

    with z2:
        real_bbox = comp.get("expected_bbox", [0, 0, 0, 0])
        real_crop = _crop_rgb(real_path, real_bbox, draw_box=True, box_hex=STATUS_HEX.get(comp["status"], "#38BDF8"))
        if real_crop is not None:
            st.image(real_crop, caption="Zoomed Real Expected Region", use_container_width=True)
        else:
            st.info("No Real ROI available")

    st.caption(f"**Diagnostic Explanation:** {comp.get('diagnostic_explanation', '')}")

with right_pane:
    sig = comp.get("signals")
    if sig is not None:
        st.markdown("**Multi-Signal Evidence Breakdown**")
        sig_names = ["Gradient NCC", "Edge Support", "HOG Similarity", "Local Contrast", "Core Grad", "Hole Likelihood"]
        sig_vals = [
            sig.get("grad_ncc", 0.0),
            sig.get("edge_support", 0.0),
            sig.get("hog_similarity", 0.0),
            sig.get("local_contrast", 0.0),
            sig.get("core_grad_energy", 0.0),
            sig.get("hole_likelihood", 0.0),
        ]
        fig_s = go.Figure(
            go.Bar(
                x=sig_vals,
                y=sig_names,
                orientation="h",
                marker_color=["#38BDF8", "#38BDF8", "#38BDF8", "#38BDF8", "#94A3B8", "#F59E0B"],
                text=[f"{v:.3f}" for v in sig_vals],
                textposition="auto",
            )
        )
        fig_s.update_layout(
            height=220,
            margin=dict(l=10, r=10, t=8, b=8),
            paper_bgcolor="#131922",
            plot_bgcolor="#131922",
            font=dict(color="#E2E8F0", size=11),
            xaxis=dict(range=[0, 1.05], gridcolor="#232C3B"),
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig_s, use_container_width=True)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Fused Score", f"{sig.get('fused_score', 0.0):.3f}")
        m2.metric("Signal Spread", f"{sig.get('signal_spread', 0.0):.3f}")
        disp = comp.get("local_displacement_px")
        m3.metric("Local Shift", f"{disp:.1f} px" if disp is not None else "N/A")
        m4.metric("Competing Peak", f"{sig.get('competing_peak_ratio', 0.0):.2f}")

    st.markdown("**Spatial & Visibility Metadata**")
    vis = comp.get("visibility") or {}
    st.text(
        f"Expected Centroid: {comp.get('expected_centroid')} | "
        f"Detected Centroid: {comp.get('detected_centroid')}\n"
        f"Expected BBox:     {comp.get('expected_bbox')} | "
        f"Connected Regions: {comp.get('connected_components')}\n"
        f"Visibility:        observable={vis.get('is_observable', 'N/A')}, "
        f"glare={vis.get('glare_fraction', 0.0):.2f}, shadow={vis.get('shadow_fraction', 0.0):.2f} ({vis.get('notes', '')})"
    )

    frags = comp.get("fragments", [])
    if frags:
        st.markdown(f"**Fragment-Level Evidence ({len(frags)} significant fragment(s))**")
        frag_rows = []
        for f in frags:
            fs = f.get("signals") or {}
            frag_rows.append(
                {
                    "Fragment": f["fragment_id"],
                    "Weight": round(f["area_weight"], 3),
                    "Status": f["status"],
                    "Fused": round(fs.get("fused_score", 0.0), 3) if fs else None,
                    "NCC": round(fs.get("grad_ncc", 0.0), 3) if fs else None,
                    "Edge": round(fs.get("edge_support", 0.0), 3) if fs else None,
                    "Shift (px)": f.get("local_displacement_px"),
                }
            )
        render_industrial_table(frag_rows, max_height_px=240)
