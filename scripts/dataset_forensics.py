"""Stage 1: Automated Dataset Forensics & Audit for INTELLIVISION 3D.

Discovers all CAD-to-Reality datasets dynamically, validates JSON mappings,
mask integrity, image readability, dimensions, and generates per-dataset and
aggregate forensic artifacts under outputs/forensics/.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

# Ensure workspace root is on sys.path when invoked as a script
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from engine.cad_parser import (
    AssemblyManifest,
    ComponentRecord,
    DatasetPaths,
    discover_datasets,
    parse_cad_assembly,
)
from engine.config import FORENSICS_DIR, PROJECT_NAME


def _deterministic_palette(n: int) -> List[Tuple[int, int, int]]:
    """Generate n visually distinct BGR colors deterministically."""
    colors: List[Tuple[int, int, int]] = []
    for i in range(n):
        hue = int((i * 137.508) % 180)
        hsv = np.uint8([[[hue, 210, 235]]])
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
        colors.append((int(bgr[0]), int(bgr[1]), int(bgr[2])))
    return colors


def render_mask_visualization(
    manifest: AssemblyManifest,
    out_path: Path,
    max_width: int = 1600,
) -> None:
    """Render color-coded CAD mask overlay with bounding boxes and legend."""
    h, w = manifest.mask_shape
    scale = min(1.0, max_width / float(w)) if w > 0 else 1.0
    disp_w, disp_h = int(w * scale), int(h * scale)

    if manifest.cad_image_path and Path(manifest.cad_image_path).exists():
        base = cv2.imread(manifest.cad_image_path, cv2.IMREAD_COLOR)
        base = cv2.resize(base, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
    else:
        base = np.full((disp_h, disp_w, 3), 30, dtype=np.uint8)

    mask_resized = cv2.resize(
        manifest.mask_array, (disp_w, disp_h), interpolation=cv2.INTER_NEAREST
    )

    overlay = base.copy()
    palette = _deterministic_palette(max(1, len(manifest.components) + 1))

    for idx, comp in enumerate(manifest.components):
        if not comp.mask_valid:
            continue
        color = palette[idx % len(palette)]
        region = mask_resized == comp.stencil_value
        overlay[region] = color

    blended = cv2.addWeighted(base, 0.45, overlay, 0.55, 0)

    for idx, comp in enumerate(manifest.components):
        if not comp.mask_valid:
            continue
        color = palette[idx % len(palette)]
        bx, by, bw, bh = comp.bbox
        sx, sy, sw, sh = int(bx * scale), int(by * scale), int(bw * scale), int(bh * scale)
        cv2.rectangle(blended, (sx, sy), (sx + sw, sy + sh), color, 2)
        cx, cy = int(comp.centroid[0] * scale), int(comp.centroid[1] * scale)
        cv2.putText(
            blended,
            f"#{comp.stencil_value}",
            (max(4, cx - 12), max(16, cy)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            blended,
            f"#{comp.stencil_value}",
            (max(4, cx - 12), max(16, cy)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
            cv2.LINE_AA,
        )

    # Side legend panel
    legend_w = 430
    panel_h = max(disp_h, 40 + len(manifest.components) * 24 + 40)
    canvas = np.full((panel_h, disp_w + legend_w, 3), (24, 27, 32), dtype=np.uint8)
    canvas[:disp_h, :disp_w] = blended

    cv2.putText(
        canvas,
        f"{PROJECT_NAME} | {manifest.dataset_name} Mask Map",
        (disp_w + 16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )

    for idx, comp in enumerate(manifest.components):
        y = 56 + idx * 24
        color = palette[idx % len(palette)] if comp.mask_valid else (110, 110, 110)
        cv2.rectangle(canvas, (disp_w + 16, y - 12), (disp_w + 32, y + 2), color, -1)
        status_tag = "" if comp.mask_valid else " [ANOMALY]"
        label = f"#{comp.stencil_value:02d} {comp.name[:28]} ({comp.family.value}){status_tag}"
        text_color = (225, 225, 225) if comp.mask_valid else (120, 140, 240)
        cv2.putText(
            canvas,
            label,
            (disp_w + 40, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            text_color,
            1,
            cv2.LINE_AA,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def render_component_inventory(
    manifest: AssemblyManifest,
    out_path: Path,
    cols: int = 4,
    tile_w: int = 320,
    tile_h: int = 210,
) -> None:
    """Render a grid inventory sheet showing every mapped component's CAD crop and stats."""
    n = len(manifest.components)
    rows = max(1, math.ceil(n / cols))
    header_h = 56
    grid = np.full((header_h + rows * tile_h, cols * tile_w, 3), (22, 25, 30), dtype=np.uint8)

    cv2.putText(
        grid,
        f"{PROJECT_NAME} — {manifest.dataset_name} Component Inventory ({n} JSON entries | "
        f"{manifest.valid_component_count} valid | {manifest.anomaly_component_count} anomalies)",
        (18, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )

    cad_img = None
    if manifest.cad_image_path and Path(manifest.cad_image_path).exists():
        cad_img = cv2.imread(manifest.cad_image_path, cv2.IMREAD_COLOR)

    palette = _deterministic_palette(max(1, n + 1))

    for idx, comp in enumerate(manifest.components):
        r, c = divmod(idx, cols)
        x0, y0 = c * tile_w, header_h + r * tile_h
        tile = np.full((tile_h - 8, tile_w - 8, 3), (34, 38, 46), dtype=np.uint8)
        th, tw = tile.shape[:2]

        if comp.mask_valid and cad_img is not None:
            bx, by, bw, bh = comp.bbox
            pad = max(12, int(0.15 * max(bw, bh)))
            img_h, img_w = cad_img.shape[:2]
            cx0, cy0 = max(0, bx - pad), max(0, by - pad)
            cx1, cy1 = min(img_w, bx + bw + pad), min(img_h, by + bh + pad)
            crop = cad_img[cy0:cy1, cx0:cx1].copy()
            mask_crop = manifest.mask_array[cy0:cy1, cx0:cx1] == comp.stencil_value

            color = palette[idx % len(palette)]
            tint = crop.copy()
            tint[mask_crop] = color
            crop = cv2.addWeighted(crop, 0.65, tint, 0.35, 0)

            avail_w, avail_h = tw - 16, th - 68
            sc = min(avail_w / max(1, crop.shape[1]), avail_h / max(1, crop.shape[0]))
            rw, rh = max(1, int(crop.shape[1] * sc)), max(1, int(crop.shape[0] * sc))
            resized = cv2.resize(crop, (rw, rh), interpolation=cv2.INTER_AREA)
            px = (tw - rw) // 2
            py = 6 + (avail_h - rh) // 2
            tile[py : py + rh, px : px + rw] = resized
        else:
            cv2.putText(
                tile,
                "MASK_ANOMALY (0 px)" if comp.pixel_area == 0 else "NO CAD IMAGE",
                (38, (th - 60) // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (100, 120, 240),
                1,
                cv2.LINE_AA,
            )

        border_col = (72, 199, 116) if comp.mask_valid else (80, 90, 235)
        cv2.rectangle(tile, (0, 0), (tw - 1, th - 1), border_col, 1)

        cv2.putText(
            tile,
            f"#{comp.stencil_value:02d} {comp.name[:28]}",
            (8, th - 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            tile,
            f"Family: {comp.family.value} | Area: {comp.pixel_area}px | {comp.width}x{comp.height}",
            (8, th - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (180, 190, 205),
            1,
            cv2.LINE_AA,
        )

        grid[y0 + 4 : y0 + 4 + th, x0 + 4 : x0 + 4 + tw] = tile

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)


def validate_real_images(real_paths: List[Path]) -> List[Dict[str, Any]]:
    """Verify readability and dimensions of all physical real photographs."""
    results: List[Dict[str, Any]] = []
    for rp in real_paths:
        img = cv2.imread(str(rp), cv2.IMREAD_COLOR)
        if img is None:
            results.append({"path": str(rp), "readable": False, "shape": None})
        else:
            results.append(
                {
                    "path": str(rp),
                    "readable": True,
                    "shape": [int(img.shape[0]), int(img.shape[1]), int(img.shape[2])],
                }
            )
    return results


def run_forensics(workspace_root: Path = WORKSPACE_ROOT, out_dir: Path = FORENSICS_DIR) -> Dict[str, Any]:
    """Run complete Stage 1 dataset forensics across all discovered datasets."""
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets: List[DatasetPaths] = discover_datasets(workspace_root)
    if not datasets:
        raise RuntimeError(f"No datasets discovered in {workspace_root}")

    dataset_summaries: List[Dict[str, Any]] = []
    all_manifests: Dict[str, Any] = {}
    all_anomalies: Dict[str, Any] = {}
    csv_rows: List[Dict[str, Any]] = []
    audit_lines: List[str] = [
        f"{PROJECT_NAME} — STAGE 1 DATASET FORENSICS AUDIT REPORT",
        "=" * 68,
        f"Discovered datasets: {len(datasets)}",
        "",
    ]

    for ds_idx, ds in enumerate(datasets):
        manifest = parse_cad_assembly(
            dataset_name=ds.dataset_name,
            json_path=ds.json_path,
            mask_path=ds.mask_path,
            cad_image_path=ds.cad_image_path,
        )
        real_checks = validate_real_images(ds.real_image_paths)

        ds_out = out_dir / ds.dataset_name
        ds_out.mkdir(parents=True, exist_ok=True)

        mask_vis_path = ds_out / "mask_visualization.png"
        inv_vis_path = ds_out / "component_inventory.png"
        render_mask_visualization(manifest, mask_vis_path)
        render_component_inventory(manifest, inv_vis_path)

        # Also copy primary dataset visualizations to top-level outputs/forensics/
        if ds_idx == 0:
            render_mask_visualization(manifest, out_dir / "mask_visualization.png")
            render_component_inventory(manifest, out_dir / "component_inventory.png")

        anomalies_list = [
            {
                "component_id": c.component_id,
                "name": c.name,
                "stencil_value": c.stencil_value,
                "mask_valid": c.mask_valid,
                "anomalies": c.anomalies,
            }
            for c in manifest.components
            if not c.mask_valid or c.anomalies
        ]

        summary = {
            "dataset_name": ds.dataset_name,
            "root_dir": str(ds.root_dir),
            "json_path": str(ds.json_path),
            "json_top_level_key": manifest.json_top_level_key,
            "mask_path": str(ds.mask_path),
            "cad_image_path": str(ds.cad_image_path) if ds.cad_image_path else None,
            "mask_shape": list(manifest.mask_shape),
            "cad_image_shape": list(manifest.cad_image_shape) if manifest.cad_image_shape else None,
            "dimension_mismatch": manifest.dimension_mismatch,
            "real_images": real_checks,
            "total_json_entries": manifest.total_json_entries,
            "valid_component_count": manifest.valid_component_count,
            "anomaly_component_count": manifest.anomaly_component_count,
            "duplicate_stencil_values": manifest.duplicate_stencil_values,
            "duplicate_names": manifest.duplicate_names,
            "unmapped_mask_values": manifest.unmapped_mask_values,
            "visualizations": {
                "mask_visualization": str(mask_vis_path),
                "component_inventory": str(inv_vis_path),
            },
        }
        dataset_summaries.append(summary)
        all_manifests[ds.dataset_name] = manifest.to_dict()
        all_anomalies[ds.dataset_name] = {
            "anomaly_components": anomalies_list,
            "duplicate_stencil_values": manifest.duplicate_stencil_values,
            "duplicate_names": manifest.duplicate_names,
            "unmapped_mask_values": manifest.unmapped_mask_values,
            "dimension_mismatch": manifest.dimension_mismatch,
        }

        for c in manifest.components:
            row = c.to_dict()
            row["dataset_name"] = ds.dataset_name
            csv_rows.append(row)

        audit_lines.extend(
            [
                f"Dataset: {ds.dataset_name} ({ds.root_dir})",
                f"  JSON: {ds.json_path.name} (top-level key: '{manifest.json_top_level_key}')",
                f"  Mask: {ds.mask_path.name} (shape: {manifest.mask_shape})",
                f"  CAD Image: {ds.cad_image_path.name if ds.cad_image_path else 'None'} "
                f"(shape: {manifest.cad_image_shape}, dim_mismatch={manifest.dimension_mismatch})",
                f"  Real Images ({len(real_checks)}): "
                + ", ".join(
                    f"{Path(r['path']).name}[{'OK' if r['readable'] else 'ERR'} {r['shape']}]"
                    for r in real_checks
                ),
                f"  Components: {manifest.total_json_entries} JSON entries | "
                f"{manifest.valid_component_count} valid | {manifest.anomaly_component_count} anomalies",
                f"  Duplicates: stencils={manifest.duplicate_stencil_values}, names={manifest.duplicate_names}",
                f"  Unmapped Mask Values: {manifest.unmapped_mask_values}",
            ]
        )
        if anomalies_list:
            audit_lines.append("  Component Anomalies:")
            for a in anomalies_list:
                audit_lines.append(
                    f"    - Stencil #{a['stencil_value']} ({a['name']}): {', '.join(a['anomalies'])}"
                )
        audit_lines.append("")

    # Write aggregate JSON & CSV outputs
    (out_dir / "dataset_summary.json").write_text(
        json.dumps({"project": PROJECT_NAME, "datasets": dataset_summaries}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "component_manifest.json").write_text(
        json.dumps(all_manifests, indent=2),
        encoding="utf-8",
    )
    (out_dir / "mask_anomalies.json").write_text(
        json.dumps(all_anomalies, indent=2),
        encoding="utf-8",
    )

    if csv_rows:
        fieldnames = list(csv_rows[0].keys())
        with (out_dir / "component_statistics.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)

    audit_text = "\n".join(audit_lines)
    (out_dir / "audit_report.txt").write_text(audit_text, encoding="utf-8")
    print(audit_text)

    return {"datasets": dataset_summaries, "anomalies": all_anomalies}


if __name__ == "__main__":
    run_forensics()
