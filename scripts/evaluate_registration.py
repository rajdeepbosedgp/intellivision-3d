"""Evaluate CAD-to-Real registration across all supplied datasets and real images."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from engine.cad_parser import discover_datasets, load_mask_image
from engine.config import PROJECT_NAME, REGISTRATION_DIR
from engine.image_preprocessor import load_image
from engine.registration import register_cad_to_real


def evaluate_all(workspace_root: Path = WORKSPACE_ROOT, out_dir: Path = REGISTRATION_DIR) -> Dict[str, Any]:
    """Run registration on every discovered dataset and real photograph."""
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets = discover_datasets(workspace_root)
    records: List[Dict[str, Any]] = []

    for ds in datasets:
        if ds.cad_image_path is None:
            continue
        cad_img = load_image(ds.cad_image_path)
        mask_img = load_mask_image(ds.mask_path)

        for real_path in ds.real_image_paths:
            real_img = load_image(real_path)
            run_out = out_dir / ds.dataset_name / real_path.stem
            t0 = time.perf_counter()
            res = register_cad_to_real(
                cad_image=cad_img,
                real_image=real_img,
                cad_mask=mask_img,
                output_dir=run_out,
            )
            elapsed = time.perf_counter() - t0

            entry = {
                "dataset": ds.dataset_name,
                "real_image": real_path.name,
                "cad_image": ds.cad_image_path.name,
                "runtime_sec": round(elapsed, 3),
                **res.to_dict(),
            }
            records.append(entry)
            print(
                f"[{ds.dataset_name} | {real_path.name}] -> {res.status.value} "
                f"({res.algorithm_used}) | inliers={res.inlier_count}/{res.good_matches} "
                f"({res.inlier_ratio:.2f}) | edge_ov={res.edge_overlap:.3f} | "
                f"cov={res.spatial_coverage:.2f} | ecc={res.ecc_correlation} | "
                f"conf={res.alignment_confidence:.3f} | {elapsed:.2f}s"
            )

    report = {"project": PROJECT_NAME, "total_runs": len(records), "results": records}
    (out_dir / "registration_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    # Human-readable markdown summary
    md_lines = [
        f"# {PROJECT_NAME} — Phase 2 Registration Evaluation Report",
        "",
        "| Dataset | Real Image | Status | Algorithm | Keypoints (CAD/Real) | Good Matches | Inliers (Ratio) | Median Reproj | Edge Overlap | Spatial Cov | ECC Corr | Confidence | Runtime |",
        "| :--- | :--- | :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in records:
        reproj = f"{r['median_reproj_error']:.2f}px" if r["median_reproj_error"] is not None else "N/A"
        ecc = f"{r['ecc_correlation']:.3f}" if r["ecc_correlation"] is not None else "N/A"
        md_lines.append(
            f"| {r['dataset']} | {r['real_image']} | **{r['status']}** | `{r['algorithm_used']}` | "
            f"{r['cad_keypoints']} / {r['real_keypoints']} | {r['good_matches']} | "
            f"{r['inlier_count']} ({r['inlier_ratio']:.2f}) | {reproj} | "
            f"{r['edge_overlap']:.3f} | {r['spatial_coverage']:.2f} | {ecc} | "
            f"{r['alignment_confidence']:.3f} | {r['runtime_sec']:.2f}s |"
        )
    (out_dir / "registration_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    return report


if __name__ == "__main__":
    evaluate_all()
