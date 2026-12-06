"""Shared industrial styling, status badges, and session helpers for INTELLIVISION 3D."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import streamlit as st

from engine.config import PROJECT_NAME, PROJECT_TAGLINE
from engine.storage import DEFAULT_DB_PATH, get_inspection, list_inspections

STATUS_HEX: Dict[str, str] = {
    "PRESENT": "#22C55E",
    "MISSING": "#EF4444",
    "UNCERTAIN": "#F59E0B",
    "MASK_ANOMALY": "#94A3B8",
    "SUCCESS": "#22C55E",
    "LOW_CONFIDENCE": "#F59E0B",
    "FAILED": "#EF4444",
    "PASS_ALL_VALID_COMPONENTS_PRESENT": "#22C55E",
    "DEFECT_DETECTED_MISSING_PARTS": "#EF4444",
    "REVIEW_REQUIRED_UNCERTAIN_PARTS": "#F59E0B",
    "REGISTRATION_FAILED": "#EF4444",
}

_INDUSTRIAL_CSS = """
<style>
    .main .block-container, [data-testid="stAppViewBlockContainer"] {
        padding-top: 4.5rem !important;
        padding-bottom: 2.0rem !important;
        max-width: 1440px;
    }
    .iv-header {
        border-bottom: 1px solid #232C3B;
        padding-bottom: 0.75rem;
        margin-bottom: 1.25rem;
        display: flex;
        justify-content: space-between;
        align-items: baseline;
    }
    .iv-brand {
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        color: #F8FAFC;
    }
    .iv-accent {
        color: #38BDF8;
    }
    .iv-sub {
        font-size: 0.85rem;
        color: #94A3B8;
        letter-spacing: 0.02em;
    }
    .iv-card {
        background-color: #131922;
        border: 1px solid #232C3B;
        border-radius: 4px;
        padding: 0.85rem 1.0rem;
        margin-bottom: 0.75rem;
    }
    .iv-kpi-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 0.2rem;
    }
    .iv-kpi-value {
        font-size: 1.45rem;
        font-weight: 700;
        font-family: monospace;
        color: #F8FAFC;
    }
    .iv-badge {
        display: inline-block;
        padding: 0.18rem 0.55rem;
        border-radius: 3px;
        font-size: 0.75rem;
        font-weight: 600;
        font-family: monospace;
        letter-spacing: 0.04em;
    }
</style>
"""


def inject_industrial_theme() -> None:
    """Apply consistent dark graphite industrial styling."""
    st.markdown(_INDUSTRIAL_CSS, unsafe_allow_html=True)


def render_page_header(page_title: str, subtitle: str = PROJECT_TAGLINE) -> None:
    """Render standardized INTELLIVISION 3D page header."""
    inject_industrial_theme()
    st.markdown(
        f"""
        <div class="iv-header">
            <div>
                <span class="iv-brand">INTELLIVISION <span class="iv-accent">3D</span></span>
                <span style="color:#475569; margin: 0 0.6rem;">|</span>
                <span style="font-size:1.05rem; font-weight:600; color:#E2E8F0;">{page_title}</span>
            </div>
            <div class="iv-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_badge_html(status: str) -> str:
    """Return a clean colored monospace status badge."""
    col = STATUS_HEX.get(status, "#94A3B8")
    return (
        f'<span class="iv-badge" style="color:{col}; '
        f'border:1px solid {col}55; background-color:{col}18;">{status}</span>'
    )


def render_kpi_card(label: str, value: str, accent_hex: str = "#F8FAFC") -> None:
    """Render a compact industrial KPI tile."""
    st.markdown(
        f"""
        <div class="iv-card">
            <div class="iv-kpi-label">{label}</div>
            <div class="iv-kpi-value" style="color:{accent_hex};">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_industrial_table(rows: list[dict], max_height_px: int = 520) -> None:
    """Render a crisp dark-industrial HTML table without requiring pandas."""
    if not rows:
        return
    headers = list(rows[0].keys())
    th_html = "".join(
        f"<th style='text-align:left; padding:8px 10px; border-bottom:1px solid #2D3748; "
        f"color:#94A3B8; font-size:0.74rem; text-transform:uppercase; letter-spacing:0.05em; "
        f"background:#0F141C; position:sticky; top:0;'>{h}</th>"
        for h in headers
    )
    body_rows = []
    for r in rows:
        tds = []
        for h in headers:
            val = r.get(h, "")
            val_str = "" if val is None else str(val)
            if val_str in STATUS_HEX:
                cell_html = status_badge_html(val_str)
            else:
                cell_html = val_str.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            tds.append(
                f"<td style='padding:7px 10px; border-bottom:1px solid #1E2633; "
                f"color:#E2E8F0; font-size:0.82rem; font-family:monospace; white-space:nowrap;'>{cell_html}</td>"
            )
        body_rows.append("<tr>" + "".join(tds) + "</tr>")

    table_html = f"""
    <div style="max-height:{max_height_px}px; overflow:auto; border:1px solid #232C3B; border-radius:4px; background:#131922;">
        <table style="width:100%; border-collapse:collapse;">
            <thead><tr>{th_html}</tr></thead>
            <tbody>{''.join(body_rows)}</tbody>
        </table>
    </div>
    """
    st.markdown(table_html, unsafe_allow_html=True)


def get_active_inspection() -> Optional[Dict[str, Any]]:
    """Return the active inspection dictionary from session state or latest DB record."""
    if "active_inspection" in st.session_state and st.session_state["active_inspection"] is not None:
        return st.session_state["active_inspection"]

    rows = list_inspections(DEFAULT_DB_PATH, limit=1)
    if rows:
        rec = get_inspection(rows[0]["id"], DEFAULT_DB_PATH)
        if rec is not None:
            st.session_state["active_inspection"] = rec
            return rec
    return None


def set_active_inspection_from_bundle(bundle: Any) -> Dict[str, Any]:
    """Store an InspectionBundle into session state in unified format."""
    record = {
        "id": bundle.inspection_id,
        "run_uid": bundle.run_uid,
        "created_at": bundle.created_at,
        "dataset_name": bundle.dataset_name,
        "real_image_name": bundle.real_image_name,
        "cad_image_path": bundle.cad_image_path,
        "real_image_path": bundle.real_image_path,
        "mask_path": bundle.mask_path,
        "json_path": bundle.json_path,
        "runtime_sec": bundle.runtime_sec,
        "summary": bundle.summary,
        "registration": bundle.registration,
        "manifest": bundle.manifest,
    }
    st.session_state["active_inspection"] = record
    return record


def render_sidebar_active_info() -> None:
    """Display active inspection metadata in the sidebar without mutating DB."""
    active = get_active_inspection()
    with st.sidebar:
        st.markdown(f"**{PROJECT_NAME}**")
        st.caption("CAD-to-Reality Inspection Platform")
        st.divider()
        if active is None:
            st.info("No active inspection loaded. Run an inspection on the Command Center page.")
        else:
            s = active["summary"]
            st.markdown("**Active Inspection**")
            st.text(f"Dataset: {active['dataset_name']}")
            st.text(f"Image:   {active['real_image_name']}")
            st.markdown(status_badge_html(s.get("overall_status", "UNKNOWN")), unsafe_allow_html=True)
            st.caption(
                f"P:{s.get('present_count',0)} | M:{s.get('missing_count',0)} | "
                f"U:{s.get('uncertain_count',0)} | A:{s.get('mask_anomalies',0)}"
            )
