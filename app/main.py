"""INTELLIVISION 3D — Page 1: Inspection Command Center."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import plotly.graph_objects as go
import streamlit as st

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from app.components.theme import (
    STATUS_HEX,
    get_active_inspection,
    render_kpi_card,
    render_page_header,
    render_sidebar_active_info,
    set_active_inspection_from_bundle,
    status_badge_html,
)
from engine.config import PROJECT_NAME
from engine.pipeline import list_workspace_datasets, run_inspection
from engine.report_generator import (
    export_components_csv,
    export_inspection_json,
    generate_pdf_report,
)

st.set_page_config(
    page_title=f"{PROJECT_NAME} | Inspection Command Center",
    layout="wide",
    initial_sidebar_state="expanded",
)

render_page_header("Inspection Command Center")
render_sidebar_active_info()


@st.cache_data(ttl=60)
def _cached_datasets() -> Dict[str, Dict[str, object]]:
    datasets = list_workspace_datasets(WORKSPACE_ROOT)
    out: Dict[str, Dict[str, object]] = {}
    for ds in datasets:
        out[ds.dataset_name] = {
            "json_path": str(ds.json_path),
            "mask_path": str(ds.mask_path),
            "cad_image_path": str(ds.cad_image_path) if ds.cad_image_path else "",
            "real_images": {p.name: str(p) for p in ds.real_image_paths},
        }
    return out


datasets_map = _cached_datasets()

st.subheader("1. Execution Controls")
if not datasets_map:
    st.error("No valid datasets discovered in workspace.")
    st.stop()

ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([2, 2, 1.2])
with ctrl_col1:
    ds_names = list(datasets_map.keys())
    selected_ds = st.selectbox("Assembly Dataset", ds_names, index=0)

ds_info = datasets_map[selected_ds]
real_images_map: Dict[str, str] = ds_info["real_images"]  # type: ignore[assignment]

with ctrl_col2:
    real_names = list(real_images_map.keys())
    default_idx = real_names.index("BG_00_TestImage.png") if "BG_00_TestImage.png" in real_names else 0
    selected_real = st.selectbox("Physical Photograph", real_names, index=default_idx)

with ctrl_col3:
    st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
    run_clicked = st.button("Run Inspection", type="primary", use_container_width=True)

if run_clicked:
    with st.spinner(f"Running registration and component verification on {selected_ds} / {selected_real}..."):
        try:
            bundle = run_inspection(
                dataset_name=selected_ds,
                json_path=ds_info["json_path"],  # type: ignore[arg-type]
                mask_path=ds_info["mask_path"],  # type: ignore[arg-type]
                cad_image_path=ds_info["cad_image_path"],  # type: ignore[arg-type]
                real_image_path=real_images_map[selected_real],
                save_artifacts=True,
                save_to_db=True,
            )
            set_active_inspection_from_bundle(bundle)
            st.success(
                f"Inspection completed in {bundle.runtime_sec:.2f}s (ID #{bundle.inspection_id})."
            )
            st.rerun()
        except Exception as exc:
            st.error(f"Inspection failed: {exc}")

active = get_active_inspection()
if active is None:
    st.info("Select a dataset and physical photograph above, then click **Run Inspection**.")
    st.stop()

summary = active["summary"]
reg = active["registration"]

st.divider()
st.subheader("2. Inspection Summary")

overall_status = summary.get("overall_status", "UNKNOWN")
st.markdown(
    f"**Target:** `{active['dataset_name']}` / `{active['real_image_name']}` &nbsp;&nbsp;|&nbsp;&nbsp; "
    f"**Overall Decision:** {status_badge_html(overall_status)} &nbsp;&nbsp;|&nbsp;&nbsp; "
    f"**Timestamp:** `{active.get('created_at', 'N/A')}`",
    unsafe_allow_html=True,
)
st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

k1, k2, k3, k4, k5, k6, k7 = st.columns(7)
with k1:
    render_kpi_card("Mapped Parts", str(summary.get("total_mapped", 0)))
with k2:
    render_kpi_card("Present", str(summary.get("present_count", 0)), STATUS_HEX["PRESENT"])
with k3:
    render_kpi_card("Missing", str(summary.get("missing_count", 0)), STATUS_HEX["MISSING"])
with k4:
    render_kpi_card("Uncertain", str(summary.get("uncertain_count", 0)), STATUS_HEX["UNCERTAIN"])
with k5:
    render_kpi_card("Mask Anomaly", str(summary.get("mask_anomalies", 0)), STATUS_HEX["MASK_ANOMALY"])
with k6:
    render_kpi_card("Completeness", f"{summary.get('completeness_pct', 0.0):.1f}%", "#38BDF8")
with k7:
    render_kpi_card("Runtime", f"{active.get('runtime_sec', 0.0):.2f}s")

# Registration Diagnostics + Status Distribution Chart
col_reg, col_chart = st.columns([1.3, 1.0])

with col_reg:
    st.markdown("**CAD-to-Real Registration Diagnostics**")
    reg_status = reg.get("status", "UNKNOWN")
    st.markdown(
        f"Status: {status_badge_html(reg_status)} &nbsp;&nbsp; Algorithm: `{reg.get('algorithm_used', 'N/A')}`",
        unsafe_allow_html=True,
    )
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("CAD->Real Edge", f"{reg.get('cad_to_real_support', 0.0):.3f}")
    r2.metric("Real->CAD Edge", f"{reg.get('real_to_cad_support', 0.0):.3f}")
    r3.metric("Sym Edge Ov", f"{reg.get('symmetric_edge_overlap', 0.0):.3f}")
    ecc_v = reg.get("ecc_correlation")
    r4.metric("ECC Corr", f"{ecc_v:.3f}" if ecc_v is not None else "N/A")

    r5, r6, r7, r8 = st.columns(4)
    r5.metric("Evidence Score", f"{reg.get('alignment_confidence', 0.0):.3f}")
    r6.metric("Clipping", f"{reg.get('boundary_clipping_ratio', 0.0):.3f}")
    r7.metric("Good Matches", str(reg.get("good_matches", 0)))
    r8.metric("Inliers", str(reg.get("inlier_count", 0)))
    st.caption(reg.get("diagnostic_explanation", ""))

with col_chart:
    st.markdown("**Component Classification Distribution**")
    labels = ["PRESENT", "MISSING", "UNCERTAIN", "MASK_ANOMALY"]
    counts = [
        summary.get("present_count", 0),
        summary.get("missing_count", 0),
        summary.get("uncertain_count", 0),
        summary.get("mask_anomalies", 0),
    ]
    bar_colors = [STATUS_HEX[l] for l in labels]
    fig = go.Figure(
        go.Bar(
            x=counts,
            y=labels,
            orientation="h",
            marker_color=bar_colors,
            text=counts,
            textposition="auto",
        )
    )
    fig.update_layout(
        height=230,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="#131922",
        plot_bgcolor="#131922",
        font=dict(color="#E2E8F0", size=12),
        xaxis=dict(gridcolor="#232C3B", title="Count"),
        yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig, use_container_width=True)

# Export Controls
st.divider()
st.subheader("3. Export Inspection Reports")
e1, e2, e3 = st.columns(3)

stem = Path(active["real_image_name"]).stem
with e1:
    pdf_bytes = generate_pdf_report(
        summary_dict=summary,
        registration_dict=reg,
        metadata={"created_at": active.get("created_at", "N/A"), "runtime_sec": active.get("runtime_sec", 0.0)},
    )
    st.download_button(
        label="Download PDF Inspection Report",
        data=pdf_bytes,
        file_name=f"INTELLIVISION3D_{active['dataset_name']}_{stem}.pdf",
        mime="application/pdf",
        use_container_width=True,
    )

with e2:
    json_str = export_inspection_json(summary, reg)
    st.download_button(
        label="Download JSON Result",
        data=json_str,
        file_name=f"INTELLIVISION3D_{active['dataset_name']}_{stem}.json",
        mime="application/json",
        use_container_width=True,
    )

with e3:
    csv_str = export_components_csv(summary)
    st.download_button(
        label="Download CSV Component Report",
        data=csv_str,
        file_name=f"INTELLIVISION3D_{active['dataset_name']}_{stem}.csv",
        mime="text/csv",
        use_container_width=True,
    )
