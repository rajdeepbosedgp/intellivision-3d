"""INTELLIVISION 3D — Page 5: Inspection History (SQLite Persistence)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from app.components.theme import (
    render_industrial_table,
    render_page_header,
    render_sidebar_active_info,
    status_badge_html,
)
from engine.config import PROJECT_NAME
from engine.report_generator import (
    export_components_csv,
    export_inspection_json,
    generate_pdf_report,
)
from engine.storage import DEFAULT_DB_PATH, get_inspection, list_inspections

st.set_page_config(
    page_title=f"{PROJECT_NAME} | Inspection History",
    layout="wide",
)

render_page_header("Inspection History")
render_sidebar_active_info()

rows = list_inspections(DEFAULT_DB_PATH, limit=100)
if not rows:
    st.info("No inspection runs stored in SQLite yet. Run an inspection from the Command Center.")
    st.stop()

st.subheader(f"Stored Inspection Runs ({len(rows)} records)")
table_rows = [
    {
        "ID": r["id"],
        "Timestamp": r["created_at"],
        "Dataset": r["dataset_name"],
        "Physical Image": r["real_image_name"],
        "Overall Status": r["overall_status"],
        "Reg Status": r["registration_status"],
        "Present": r["present_count"],
        "Missing": r["missing_count"],
        "Uncertain": r["uncertain_count"],
        "Mask Anom": r["mask_anomalies"],
        "Completeness %": round(float(r["completeness_pct"]), 1),
        "Runtime (s)": round(float(r["runtime_sec"]), 2),
    }
    for r in rows
]
render_industrial_table(table_rows, max_height_px=320)

st.divider()
st.subheader("Load or Export Historical Inspection")

run_options = {
    f"#{r['id']} | {r['dataset_name']} / {r['real_image_name']} ({r['created_at']})": r["id"]
    for r in rows
}
selected_label = st.selectbox("Select Stored Run", list(run_options.keys()))
selected_id = run_options[selected_label]
record = get_inspection(selected_id, DEFAULT_DB_PATH)

if record is not None:
    col_a, col_b, col_c, col_d = st.columns([1.2, 1.2, 1.2, 1.2])
    with col_a:
        if st.button("Load into Active Workspace", type="primary", use_container_width=True):
            st.session_state["active_inspection"] = record
            st.success(f"Loaded Inspection #{selected_id} into active workspace (no duplicate DB write).")

    stem = Path(record["real_image_name"]).stem
    with col_b:
        pdf_bytes = generate_pdf_report(
            summary_dict=record["summary"],
            registration_dict=record["registration"],
            metadata={"created_at": record["created_at"], "runtime_sec": record["runtime_sec"]},
        )
        st.download_button(
            "Download PDF",
            data=pdf_bytes,
            file_name=f"INTELLIVISION3D_{record['dataset_name']}_{stem}_run{selected_id}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    with col_c:
        st.download_button(
            "Download JSON",
            data=export_inspection_json(record["summary"], record["registration"]),
            file_name=f"INTELLIVISION3D_{record['dataset_name']}_{stem}_run{selected_id}.json",
            mime="application/json",
            use_container_width=True,
        )
    with col_d:
        st.download_button(
            "Download CSV",
            data=export_components_csv(record["summary"]),
            file_name=f"INTELLIVISION3D_{record['dataset_name']}_{stem}_run{selected_id}.csv",
            mime="text/csv",
            use_container_width=True,
        )

# Historical Comparison
if len(rows) >= 2:
    st.divider()
    st.subheader("Historical Run Comparison")
    c_cmp1, c_cmp2 = st.columns(2)
    labels_list = list(run_options.keys())
    with c_cmp1:
        lbl_a = st.selectbox("Baseline Run A", labels_list, index=min(1, len(labels_list) - 1))
    with c_cmp2:
        lbl_b = st.selectbox("Comparison Run B", labels_list, index=0)

    rec_a = get_inspection(run_options[lbl_a], DEFAULT_DB_PATH)
    rec_b = get_inspection(run_options[lbl_b], DEFAULT_DB_PATH)
    if rec_a and rec_b:
        map_a = {c["stencil_value"]: c for c in rec_a["summary"].get("components", [])}
        map_b = {c["stencil_value"]: c for c in rec_b["summary"].get("components", [])}
        diffs: List[Dict[str, Any]] = []
        for sv, ca in map_a.items():
            cb = map_b.get(sv)
            if cb and ca["status"] != cb["status"]:
                diffs.append(
                    {
                        "Stencil": sv,
                        "Component": ca["name"],
                        "Run A Status": ca["status"],
                        "Run B Status": cb["status"],
                        "Run A Conf": round(ca["detection_confidence"], 3),
                        "Run B Conf": round(cb["detection_confidence"], 3),
                    }
                )
        if diffs:
            st.caption(f"Found {len(diffs)} component status change(s) between Run A and Run B:")
            render_industrial_table(diffs, max_height_px=320)
        else:
            st.info("No component status differences between the two selected runs.")
