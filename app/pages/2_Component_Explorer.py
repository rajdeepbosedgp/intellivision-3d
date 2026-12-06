"""INTELLIVISION 3D — Page 3: Component Explorer."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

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
    page_title=f"{PROJECT_NAME} | Component Explorer",
    layout="wide",
)

render_page_header("Component Explorer")
render_sidebar_active_info()

active = get_active_inspection()
if active is None:
    st.warning("No active inspection loaded. Please run or select an inspection first.")
    st.stop()

summary = active["summary"]
manifest = active["manifest"]

manifest_map: Dict[int, Dict[str, Any]] = {
    c["stencil_value"]: c for c in manifest.get("components", [])
}

rows: List[Dict[str, Any]] = []
for c in summary.get("components", []):
    sv = c["stencil_value"]
    m = manifest_map.get(sv, {})
    sig = c.get("signals") or {}
    rows.append(
        {
            "Stencil": sv,
            "Component ID": c["component_id"],
            "Name": c["name"],
            "Family": c["family"],
            "CAD Area (px)": m.get("pixel_area", 0),
            "CAD BBox": str(m.get("bbox", [])),
            "CAD Centroid": str(m.get("centroid", [])),
            "Fragments": len(c.get("fragments", [])),
            "Status": c["status"],
            "Evidence": round(float(c.get("detection_confidence", 0.0)), 3),
            "Fused": round(float(sig.get("fused_score", 0.0)), 3) if sig else None,
            "NCC": round(float(sig.get("grad_ncc", 0.0)), 3) if sig else None,
            "Edge": round(float(sig.get("edge_support", 0.0)), 3) if sig else None,
            "Hole Like": round(float(sig.get("hole_likelihood", 0.0)), 3) if sig else None,
            "Explanation": c.get("diagnostic_explanation", ""),
        }
    )

st.subheader(f"Assembly Component Inventory — {active['dataset_name']} ({len(rows)} entries)")

c1, c2, c3, c4 = st.columns([2, 1.5, 1.2, 1.3])
with c1:
    search_q = st.text_input("Search by Name or Component ID", "")
with c2:
    status_filter = st.multiselect(
        "Status Filter",
        ["PRESENT", "MISSING", "UNCERTAIN", "MASK_ANOMALY"],
        default=["PRESENT", "MISSING", "UNCERTAIN", "MASK_ANOMALY"],
    )
with c3:
    families = sorted({r["Family"] for r in rows})
    family_filter = st.multiselect("Family Filter", families, default=families)
with c4:
    sort_by = st.selectbox("Sort By", ["Stencil", "CAD Area (px)", "Evidence", "Status"])

q = search_q.strip().lower()
filtered = [
    r
    for r in rows
    if r["Status"] in status_filter
    and r["Family"] in family_filter
    and (not q or q in r["Name"].lower() or q in r["Component ID"].lower())
]

reverse_sort = sort_by in ("CAD Area (px)", "Evidence")
filtered.sort(key=lambda r: (r[sort_by] is None, r[sort_by]), reverse=reverse_sort)

st.caption(f"Showing {len(filtered)} of {len(rows)} mapped components.")
render_industrial_table(filtered, max_height_px=540)
