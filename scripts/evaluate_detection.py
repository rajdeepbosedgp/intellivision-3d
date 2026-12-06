"""Evaluate Phase 3 component-level presence detection across all 5 physical photos."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from engine.cad_parser import discover_datasets, load_mask_image, parse_cad_assembly
from engine.component_detector import verify_components
from engine.config import INSPECTION_DIR, PROJECT_NAME
from engine.image_preprocessor import load_image
from engine.registration import register_cad_to_real


def evaluate_all_detections(
    workspace_root: Path = WORKSPACE_ROOT,
    out_dir: Path = INSPECTION_DIR,
) -> Dict[str, Any]:
    """Run CAD Parse -> Registration -> Component Verification on all 5 real images."""
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets = discover_datasets(workspace_root)
    summaries: List[Dict[str, Any]] = []

    for ds in datasets:
        if ds.cad_image_path is None:
            continue
        manifest = parse_cad_assembly(ds.dataset_name, ds.json_path, ds.mask_path, ds.cad_image_path)
        cad_img = load_image(ds.cad_image_path)
        mask_img = load_mask_image(ds.mask_path)

        for real_path in ds.real_image_paths:
            real_img = load_image(real_path)
            t0 = time.perf_counter()
            reg = register_cad_to_real(cad_img, real_img, cad_mask=mask_img)
            run_out = out_dir / ds.dataset_name / real_path.stem
            summary = verify_components(
                manifest=manifest,
                cad_image=cad_img,
                real_image=real_img,
                registration=reg,
                real_image_name=real_path.name,
                output_dir=run_out,
            )
            elapsed = time.perf_counter() - t0
            d = summary.to_dict()
            d["runtime_sec"] = round(elapsed, 3)
            (run_out / "inspection_result.json").write_text(
                json.dumps(d, indent=2), encoding="utf-8"
            )
            summaries.append(d)

            print(
                f"[{ds.dataset_name} | {real_path.name}] -> {summary.overall_status} | "
                f"P={summary.present_count} M={summary.missing_count} "
                f"U={summary.uncertain_count} A={summary.mask_anomalies} | "
                f"Comp={summary.completeness_pct:.1f}% | {elapsed:.2f}s"
            )
            # Print missing/uncertain details
            for c in summary.components:
                if c.status.value in ("MISSING", "UNCERTAIN"):
                    s = c.signals
                    sig_str = (
                        f"NCC={s.grad_ncc:.2f} Edge={s.edge_support:.2f} "
                        f"HOG={s.hog_similarity:.2f} Cnt={s.local_contrast:.2f} Fused={s.fused_score:.2f}"
                        if s
                        else "no_signals"
                    )
                    print(f"    - #{c.stencil_value:02d} {c.name}: {c.status.value} ({sig_str})")

    report = {"project": PROJECT_NAME, "total_inspections": len(summaries), "inspections": summaries}
    (out_dir / "inspection_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        f"# {PROJECT_NAME} — Phase 3 Component Presence Evaluation",
        "",
        "| Dataset | Real Image | Reg Status | Present | Missing | Uncertain | Mask Anomaly | Completeness | Overall Status | Runtime |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |",
    ]
    for s in summaries:
        md_lines.append(
            f"| {s['dataset_name']} | {s['real_image_name']} | `{s['registration_status']}` | "
            f"{s['present_count']} | {s['missing_count']} | {s['uncertain_count']} | "
            f"{s['mask_anomalies']} | {s['completeness_pct']:.1f}% | `{s['overall_status']}` | {s['runtime_sec']:.2f}s |"
        )
    (out_dir / "inspection_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    return report


if __name__ == "__main__":
    evaluate_all_detections()
