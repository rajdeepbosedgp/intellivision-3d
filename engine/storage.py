"""SQLite persistence layer for INTELLIVISION 3D inspection history."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from engine.config import OUTPUTS_DIR

DEFAULT_DB_PATH: Path = OUTPUTS_DIR / "inspections.db"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS inspections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_uid TEXT UNIQUE NOT NULL,
    created_at TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    real_image_name TEXT NOT NULL,
    cad_image_path TEXT,
    real_image_path TEXT,
    mask_path TEXT,
    json_path TEXT,
    registration_status TEXT NOT NULL,
    registration_algorithm TEXT NOT NULL,
    registration_confidence REAL NOT NULL,
    symmetric_edge_overlap REAL NOT NULL,
    ecc_correlation REAL,
    total_mapped INTEGER NOT NULL,
    valid_masks INTEGER NOT NULL,
    mask_anomalies INTEGER NOT NULL,
    present_count INTEGER NOT NULL,
    missing_count INTEGER NOT NULL,
    uncertain_count INTEGER NOT NULL,
    completeness_pct REAL NOT NULL,
    overall_status TEXT NOT NULL,
    runtime_sec REAL NOT NULL,
    summary_json TEXT NOT NULL,
    registration_json TEXT NOT NULL,
    manifest_json TEXT NOT NULL
);
"""


def init_db(db_path: Path = DEFAULT_DB_PATH) -> Path:
    """Create the SQLite database and inspections table if not already present."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(_SCHEMA_SQL)
        conn.commit()
    return db_path


def save_inspection(
    run_uid: str,
    dataset_name: str,
    real_image_name: str,
    cad_image_path: Optional[str],
    real_image_path: Optional[str],
    mask_path: str,
    json_path: str,
    summary_dict: Dict[str, Any],
    registration_dict: Dict[str, Any],
    manifest_dict: Dict[str, Any],
    runtime_sec: float,
    created_at: Optional[str] = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """Persist an inspection run idempotently by run_uid and return its row ID."""
    init_db(db_path)
    ts = created_at or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    with sqlite3.connect(str(db_path)) as conn:
        cur = conn.cursor()
        cur.execute("SELECT id FROM inspections WHERE run_uid = ?", (run_uid,))
        existing = cur.fetchone()
        if existing is not None:
            return int(existing[0])

        cur.execute(
            """
            INSERT INTO inspections (
                run_uid, created_at, dataset_name, real_image_name,
                cad_image_path, real_image_path, mask_path, json_path,
                registration_status, registration_algorithm, registration_confidence,
                symmetric_edge_overlap, ecc_correlation,
                total_mapped, valid_masks, mask_anomalies,
                present_count, missing_count, uncertain_count,
                completeness_pct, overall_status, runtime_sec,
                summary_json, registration_json, manifest_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_uid,
                ts,
                dataset_name,
                real_image_name,
                cad_image_path,
                real_image_path,
                mask_path,
                json_path,
                str(registration_dict.get("status", "UNKNOWN")),
                str(registration_dict.get("algorithm_used", "UNKNOWN")),
                float(registration_dict.get("alignment_confidence", 0.0)),
                float(registration_dict.get("symmetric_edge_overlap", 0.0)),
                registration_dict.get("ecc_correlation"),
                int(summary_dict.get("total_mapped", 0)),
                int(summary_dict.get("valid_masks", 0)),
                int(summary_dict.get("mask_anomalies", 0)),
                int(summary_dict.get("present_count", 0)),
                int(summary_dict.get("missing_count", 0)),
                int(summary_dict.get("uncertain_count", 0)),
                float(summary_dict.get("completeness_pct", 0.0)),
                str(summary_dict.get("overall_status", "UNKNOWN")),
                float(runtime_sec),
                json.dumps(summary_dict),
                json.dumps(registration_dict),
                json.dumps(manifest_dict),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_inspections(db_path: Path = DEFAULT_DB_PATH, limit: int = 100) -> List[Dict[str, Any]]:
    """Return summary rows of stored inspections ordered newest first."""
    if not db_path.exists():
        return []
    init_db(db_path)
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, run_uid, created_at, dataset_name, real_image_name,
                   registration_status, registration_algorithm, registration_confidence,
                   symmetric_edge_overlap, ecc_correlation,
                   total_mapped, valid_masks, mask_anomalies,
                   present_count, missing_count, uncertain_count,
                   completeness_pct, overall_status, runtime_sec
            FROM inspections
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_inspection(inspection_id: int, db_path: Path = DEFAULT_DB_PATH) -> Optional[Dict[str, Any]]:
    """Fetch a full stored inspection record including parsed JSON payloads."""
    if not db_path.exists():
        return None
    init_db(db_path)
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM inspections WHERE id = ?", (inspection_id,)).fetchone()
    if row is None:
        return None
    d = dict(row)
    d["summary"] = json.loads(d.pop("summary_json"))
    d["registration"] = json.loads(d.pop("registration_json"))
    d["manifest"] = json.loads(d.pop("manifest_json"))
    return d


def delete_inspection(inspection_id: int, db_path: Path = DEFAULT_DB_PATH) -> bool:
    """Delete a stored inspection record by ID."""
    if not db_path.exists():
        return False
    with sqlite3.connect(str(db_path)) as conn:
        cur = conn.execute("DELETE FROM inspections WHERE id = ?", (inspection_id,))
        conn.commit()
        return cur.rowcount > 0
