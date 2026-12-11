"""Unified quantitative evaluation for RDC and ITF high-pitch CT reconstructions. See docs/evaluation.md."""
from __future__ import annotations

import argparse
import json
import hashlib
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion
from skimage.metrics import structural_similarity

from highpitch.dataset import (
    IMAGE_TARGET_FIELDS,
    field_path,
    filter_records,
    make_path_mapper,
    open_array,
    read_jsonl,
    record_pitch,
    valid_bounds,
)

METRICS = ("mae_hu", "psnr_db", "ssim")
PROTOCOL_VERSION = "unified-20261210-v3"
SSIM_PROTOCOL = {
    "normalization": "(HU+1000)/2000",
    "data_range": 1.0,
    "window_type": "uniform",
    "covariance": "population",
    "K1": 0.01,
    "K2": 0.03,
    "support": "complete_windows_inside_reference_body_mask_and_image",
    "patient_aggregation": "pooled_valid_windows",
}


def reference_peak(target: np.ndarray) -> float:
    """Maximum HU of this actual full reference volume, before mask/z selection."""
    peak = -np.inf
    for image in target:
        if not np.isfinite(image).all():
            raise ValueError("Reference volume must be finite to determine its PSNR peak")
        peak = max(peak, float(np.max(image)))
    if peak <= 0:
        raise ValueError("Reference-volume PSNR peak must be positive; synthetic data can supply --data-range")
    return peak


def psnr_from_rmse(rmse: float, peak: float) -> float:
    return float(20*np.log10(peak/rmse)) if rmse > 0 else float("inf")


def local_masked_ssim_2d(
    pred: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    window_size: int = 11,
) -> tuple[float, int]:
    """Shared local SSIM via scikit-image: (HU+1000)/2000, L=1, population moments, full mask windows."""
    validate_metric_parameters(window_size, 2000.0)
    h, w = pred.shape
    if h < window_size or w < window_size:
        raise ValueError(f"Slice shape {(h, w)} is smaller than SSIM window_size={window_size}")

    a = np.asarray((pred + 1000.0) / 2000.0, dtype=np.float64)
    b = np.asarray((target + 1000.0) / 2000.0, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask) > 0
        # Zero outside-ROI pixels so nonfinite values outside the mask cannot leak through filtering.
        a = np.where(m, a, 0.0)
        b = np.where(m, b, 0.0)

    _, score_2d = structural_similarity(
        a,
        b,
        data_range=1.0,
        win_size=window_size,
        gaussian_weights=False,
        use_sample_covariance=False,
        K1=0.01,
        K2=0.03,
        full=True,
    )

    if mask is None:
        pad = window_size // 2
        interior = score_2d[pad:-pad, pad:-pad]
        return float(interior.sum()), int(interior.size)

    # A center is valid iff all window_size x window_size pixels in its neighborhood are True.
    valid_centers = binary_erosion(
        m,
        structure=np.ones((window_size, window_size), dtype=bool),
        border_value=0,
    )
    n_centers = int(valid_centers.sum())
    if n_centers == 0:
        return 0.0, 0
    return float(score_2d[valid_centers].sum()), n_centers


def validate_metric_parameters(window_size: int, data_range: float) -> None:
    if not isinstance(window_size, int) or window_size < 3 or window_size % 2 == 0:
        raise ValueError("SSIM window_size must be an odd integer >= 3")
    if not np.isfinite(data_range) or data_range <= 0:
        raise ValueError("data_range must be positive and finite")


def evaluate_volume(
    pred: np.ndarray,
    target: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    slice_indices: list[int] | np.ndarray | None = None,
    data_range: float | None = None,
    window_size: int = 11,
    protocol: str = "RDC",
) -> dict:
    """Compute HU MAE, RMSE, PSNR, and ROI-masked local SSIM over selected axial slices."""
    validate_metric_parameters(window_size, 2000.0 if data_range is None else data_range)
    if protocol not in {"RDC", "ITF"}:
        raise ValueError("protocol must be RDC or ITF")
    if pred.shape != target.shape or pred.ndim != 3:
        raise ValueError(f"Expected matching 3D volumes [Z, Y, X], got {pred.shape} vs {target.shape}")

    nz, ny, nx = pred.shape
    if mask is not None:
        if mask.shape not in {(nz, ny, nx), (ny, nx)}:
            raise ValueError(f"Mask shape {mask.shape} must match (Z, Y, X) or (Y, X)")

    if slice_indices is None:
        slice_indices = list(range(nz))
    else:
        slice_indices = [int(z) for z in slice_indices]
    if not slice_indices:
        raise ValueError("No valid reconstructed slices found for evaluation")
    if len(set(slice_indices)) != len(slice_indices) or min(slice_indices) < 0 or max(slice_indices) >= nz:
        raise ValueError("slice_indices must be unique and within the volume")

    peak = reference_peak(target) if data_range is None else float(data_range)
    abs_sum = sq_sum = ssim_sum = 0.0
    n_voxels = n_ssim = 0
    for z in slice_indices:
        a = np.asarray(pred[z], dtype=np.float64)
        b = np.asarray(target[z], dtype=np.float64)
        if not np.isfinite(a).all():
            raise ValueError(f"Nonfinite prediction values at slice z={z}")
        if mask is None:
            m2d = None
            diff = (a - b).ravel()
        else:
            m2d = np.asarray(mask[z] if mask.ndim == 3 else mask) > 0
            diff = a[m2d] - b[m2d]
        if diff.size == 0:
            continue
        if not np.isfinite(diff).all():
            raise ValueError(f"Nonfinite target values in evaluated region at slice z={z}")
        abs_sum += float(np.abs(diff).sum())
        sq_sum += float((diff * diff).sum())
        n_voxels += int(diff.size)

        if min(ny, nx) >= window_size:
            if m2d is not None:
                # Outside-ROI values cannot contribute to valid SSIM windows.
                a, b = np.where(m2d, a, 0.0), np.where(m2d, b, 0.0)
            s_sum, s_cnt = local_masked_ssim_2d(
                a, b, m2d, window_size=window_size
            )
            ssim_sum += s_sum
            n_ssim += s_cnt

    if n_voxels == 0:
        raise ValueError("ROI mask selected zero voxels across all evaluated slices")

    mae_hu = abs_sum / n_voxels
    rmse_hu = float(np.sqrt(sq_sum / n_voxels))
    psnr_db = psnr_from_rmse(rmse_hu, peak)
    if n_ssim == 0:
        raise ValueError("No complete SSIM windows inside the reference mask")
    ssim_val = float(ssim_sum / n_ssim)
    return {
        "mae_hu": mae_hu,
        "rmse_hu": rmse_hu,
        "psnr_db": psnr_db,
        "ssim": ssim_val,
        "slices": len(slice_indices),
        "voxels": n_voxels,
        "ssim_centers": n_ssim,
        "masked": mask is not None,
        "protocol": protocol,
        "protocol_version": PROTOCOL_VERSION,
        "psnr_peak_hu": peak,
        "psnr_peak_source": "reference_volume_max" if data_range is None else "explicit_override",
        "ssim_definition": f"local_{window_size}x{window_size}",
        "ssim_protocol": dict(SSIM_PROTOCOL, window_size=window_size),
        "mae_psnr_patient_aggregation": "voxel_pooled",
    }


def evaluate_cohort(
    manifest_path: str | Path,
    pred_dir: str | Path,
    *,
    splits: list[str] | None = None,
    pitch: float | None = None,
    acquisition: str | None = None,
    mask_dir: str | Path | None = None,
    path_map: list[str] | None = None,
    data_range: float | None = None,
    window_size: int = 11,
) -> dict:
    mapper = make_path_mapper(path_map or [])
    pred_root = Path(pred_dir)
    mask_root = Path(mask_dir) if mask_dir is not None else None
    split_set = set(splits) if splits is not None else None
    rows = filter_records(read_jsonl(manifest_path), splits=split_set)
    if pitch is not None:
        rows = [r for r in rows if abs(float(record_pitch(r)) - pitch) < 1e-6]
    if acquisition is not None:
        rows = [r for r in rows if r.get("acquisition") == acquisition]
    if not rows:
        raise ValueError(f"No matching evaluation records in {manifest_path}")
    if len({str(r["case"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate cases in evaluation selection; filter by --pitch and --acquisition")
    if len({(record_pitch(r),r.get("acquisition",acquisition)) for r in rows}) != 1:
        raise ValueError("Select one pitch and acquisition for a cohort summary")

    per_case = []
    for row in rows:
        protocol = row.get("acquisition",acquisition)
        if protocol not in {"RDC", "ITF"}:
            raise ValueError("Each evaluation record needs acquisition RDC/ITF to select the manuscript protocol")
        case = str(row["case"])
        pred_path = pred_root / case / "prediction.npy"
        if not pred_path.is_file():
            pred_path = pred_root / f"{case}.npy"
        if not pred_path.is_file():
            raise FileNotFoundError(f"Missing prediction volume for case={case}: {pred_path}")

        _, target_path = field_path(row, IMAGE_TARGET_FIELDS, mapper)
        pred = open_array(pred_path)
        target = open_array(target_path)
        if row.get("z_positions_mm_npy"):
            expected_z = open_array(mapper(row["z_positions_mm_npy"]))
            actual_z_path = pred_path.parent / "z_positions_mm.npy"
            if not actual_z_path.is_file():
                raise ValueError("Prediction is missing physical z_positions_mm.npy")
            actual_z = np.load(actual_z_path,allow_pickle=False)
            if expected_z.shape != actual_z.shape or not np.allclose(expected_z,actual_z,atol=1e-6,rtol=0):
                raise ValueError("Prediction and reference physical z grids disagree")

        cov_path = pred_root / case / "coverage.npy"
        start, stop = valid_bounds(row, int(target.shape[0]), use_valid_range=True)
        selected = np.zeros(int(target.shape[0]), dtype=bool)
        selected[start:stop] = True
        if cov_path.is_file():
            coverage = np.load(cov_path)
            if coverage.dtype != np.bool_ or coverage.shape != selected.shape:
                raise ValueError(f"coverage.npy must be a boolean vector of length {len(selected)} for {case}")
            selected &= coverage
        else:
            # Missing/nonfinite predictions must fail, not shrink the scoring support.
            pass
        slice_indices = np.flatnonzero(selected).tolist()

        mask = None
        if mask_root is not None:
            mask_path = mask_root / f"{case}.npy"
            if not mask_path.is_file():
                raise FileNotFoundError(f"Missing requested ROI mask for case={case}: {mask_path}")
            mask = open_array(mask_path)
        elif row.get("mask_npy"):
            mask = open_array(mapper(row["mask_npy"]))
        if mask is None:
            raise ValueError("Manuscript evaluation requires a frozen reference body mask")
        if mask.dtype != np.bool_:
            raise ValueError("Reference body mask must have boolean dtype")

        metrics = evaluate_volume(
            pred,
            target,
            mask=mask,
            slice_indices=slice_indices,
            data_range=data_range,
            window_size=window_size,
            protocol=protocol,
        )
        per_case.append({
            "case": case,
            "pitch": record_pitch(row) if any(row.get(k) is not None for k in ("pitch", "pitch_key", "pkey")) else None,
            "acquisition": protocol,
            "slice_indices": slice_indices,
            "support_signature": support_signature(target, mask, slice_indices),
            "ssim_window_size": window_size,
            **metrics,
        })

    ddof = 1 if len(per_case) > 1 else 0
    summary = {
        "num_cases": len(per_case),
        "pitch": pitch,
        "acquisition": acquisition,
        "psnr_peak_source": "reference_volume_max" if data_range is None else "explicit_override",
        "psnr_peak_override_hu": data_range,
        "protocol_version": PROTOCOL_VERSION,
        "ssim_window_size": window_size,
        "ssim_definition": f"local_{window_size}x{window_size}",
        "ssim_protocol": dict(SSIM_PROTOCOL, window_size=window_size),
        "mean": {
            key: float(np.mean([c[key] for c in per_case]))
            for key in ("mae_hu", "rmse_hu", "psnr_db", "ssim")
        },
        "std": {
            key: float(np.std([c[key] for c in per_case], ddof=ddof))
            for key in ("mae_hu", "rmse_hu", "psnr_db", "ssim")
        },
        "cases": per_case,
    }
    return summary


def support_signature(target, mask, indices) -> str:
    """Bind paired results to exactly the same reference, mask and retained z."""
    digest = hashlib.sha256()
    digest.update(str((target.shape,mask.shape,indices)).encode())
    for z in indices:
        digest.update(np.ascontiguousarray(target[z],dtype=np.float32).tobytes())
        digest.update(np.ascontiguousarray(mask[z] if mask.ndim == 3 else mask,dtype=bool).tobytes())
    return digest.hexdigest()


def paired_tests(ours: dict, baseline: dict) -> dict:
    """Two-sided patient-paired t-tests from unrounded case metrics (alpha=.05)."""
    from scipy.stats import ttest_rel

    def indexed(report):
        result = {}
        for row in report["cases"]:
            key = (row["case"], row["pitch"], row["acquisition"])
            if key in result:
                raise ValueError("Duplicate patient-condition in comparison report")
            result[key] = row
        return result
    a,b = indexed(ours),indexed(baseline)
    if set(a) != set(b) or len(a) < 2:
        raise ValueError("Paired tests require the same >=2 patients and acquisition/pitch conditions")
    keys = sorted(a)
    if len({(r["pitch"],r["acquisition"]) for r in a.values()}) != 1:
        raise ValueError("Paired tests must select one acquisition/pitch condition")
    for key in keys:
        for field in ("support_signature", "protocol_version", "protocol", "mae_psnr_patient_aggregation", "ssim_definition", "ssim_protocol", "ssim_window_size", "psnr_peak_hu", "psnr_peak_source"):
            if field not in a[key] or a[key][field] != b[key].get(field):
                raise ValueError(f"Mismatched comparison {field} for {key}")
    results = {}
    for metric in METRICS:
        x,y = np.array([a[k][metric] for k in keys]),np.array([b[k][metric] for k in keys])
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Paired tests require finite per-patient metrics")
        if np.all(x == y):
            statistic,pvalue = 0.0,1.0
        else:
            test = ttest_rel(x,y,alternative="two-sided")
            statistic,pvalue = float(test.statistic),float(test.pvalue)
        results[metric] = dict(n=len(keys),df=len(keys)-1,mean_difference=float(np.mean(x-y)),
                                t=statistic,p=pvalue,significant=bool(pvalue < .05))
    return dict(test="two-sided paired t-test",alpha=.05,unit="patient",metrics=results)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate high-pitch CT reconstructions (MAE, PSNR, ROI SSIM).")
    parser.add_argument("--manifest", type=Path, help="JSONL manifest for cohort evaluation.")
    parser.add_argument("--pred-dir", type=Path, help="Directory containing <case>/prediction.npy outputs.")
    parser.add_argument("--splits", nargs="+", default=None, help="Optional split filter (e.g., test).")
    parser.add_argument("--pitch", type=float, default=None, help="Select one pitch from a mixed manifest.")
    parser.add_argument("--acquisition", choices=("RDC", "ITF"), default=None, help="Select an acquisition scheme.")
    parser.add_argument("--mask-dir", type=Path, default=None, help="Optional directory of <case>.npy ROI masks.")
    parser.add_argument("--path-map", action="append", default=[], help="Optional path prefix remap FROM=TO.")

    parser.add_argument("--pred", type=Path, help="Single-case predicted HU volume (.npy).")
    parser.add_argument("--target", type=Path, help="Single-case ground-truth HU volume (.npy).")
    parser.add_argument("--mask", type=Path, default=None, help="Optional single-case 2D/3D ROI mask (.npy).")

    parser.add_argument("--data-range", type=float, default=None, help="Explicit PSNR peak override; default is the actual reference-volume maximum HU. Does not change SSIM.")
    parser.add_argument("--protocol", choices=("RDC", "ITF"), default="RDC", help="Optional acquisition scheme label for single-volume evaluation (default: RDC).")
    parser.add_argument("--compare", action="append", default=[], help="NAME=baseline_report.json for patient-paired t-tests.")
    parser.add_argument("--window-size", type=int, default=11, help="Local SSIM uniform window size (default: 11).")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    if args.manifest and args.pred_dir:
        result = evaluate_cohort(
            args.manifest,
            args.pred_dir,
            splits=args.splits,
            pitch=args.pitch,
            acquisition=args.acquisition,
            mask_dir=args.mask_dir,
            path_map=args.path_map,
            data_range=args.data_range,
            window_size=args.window_size,
        )
    elif args.pred and args.target:
        if args.mask is None:
            parser.error("Single-volume evaluation requires --mask")
        mask = open_array(args.mask)
        result = evaluate_volume(
            open_array(args.pred),
            open_array(args.target),
            mask=mask,
            data_range=args.data_range,
            window_size=args.window_size,
            protocol=args.protocol,
        )
    else:
        parser.error("Provide either (--manifest and --pred-dir) or (--pred and --target).")

    if args.compare:
        if "cases" not in result:
            parser.error("--compare requires cohort evaluation")
        result["comparisons"] = {}
        for item in args.compare:
            name,path = item.split("=",1)
            if name in result["comparisons"]:
                raise ValueError("Duplicate baseline comparison name")
            result["comparisons"][name] = paired_tests(result,json.loads(Path(path).read_text(encoding="utf-8-sig")))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
