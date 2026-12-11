"""Helical single-slice rebinning (SSRB) and Wesarg short-scan redundancy weighting.

Implements Section 2.2 preprocessing:
- GPU helical SSRB (`rebin_v7_hayes`) with detector row boundary extrapolation (Hayes et al., 2021)
- Short-scan angular support masking (`apply_step5_zeroing`)
- Smooth short-scan redundancy weighting (`apply_wesarg_parker`, Wesarg et al., 2002)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np


def _require_cupy():
    import cupy

    return cupy


def _ensure_gpu_array(arr, dtype):
    backend = _require_cupy()
    if isinstance(arr, backend.ndarray):
        return arr.astype(dtype, copy=False)
    return backend.asarray(arr, dtype=dtype)


def _interp_detector_along_v_oob(v_axis, values, query, col_idx, oob_zero: bool = True):
    backend = _require_cupy()
    dtype = values.dtype
    v_axis_gpu = backend.asarray(v_axis, dtype=dtype)
    values_gpu = backend.asarray(values, dtype=dtype)
    query_gpu = backend.asarray(query, dtype=dtype)
    nv = int(v_axis_gpu.shape[0])
    nz, nu = query_gpu.shape
    q_flat = query_gpu.reshape(-1)
    idx_right = backend.searchsorted(v_axis_gpu, q_flat, side="right").reshape(nz, nu)
    idx_left = idx_right - 1
    col_idx_gpu = backend.asarray(col_idx, dtype=backend.int32)
    cols_full = backend.broadcast_to(col_idx_gpu[backend.newaxis, :], (nz, nu))

    j0_clamped = backend.clip(idx_left, 0, nv - 1)
    j1_clamped = backend.clip(idx_right, 0, nv - 1)
    v0 = v_axis_gpu[j0_clamped]
    v1 = v_axis_gpu[j1_clamped]
    val0 = values_gpu[j0_clamped, cols_full]
    val1 = values_gpu[j1_clamped, cols_full]
    denom = v1 - v0
    zero_denom = denom == 0
    safe_denom = backend.where(zero_denom, backend.ones_like(denom), denom)
    w = (query_gpu - v0) / safe_denom
    w = backend.where(zero_denom, backend.zeros_like(w), w)
    interp = val0 + w * (val1 - val0)

    if oob_zero:
        in_range = (idx_left >= 0) & (idx_right < nv)
        out = backend.zeros_like(query_gpu, dtype=dtype)
        out[in_range] = interp[in_range]
        return out
    return interp


def compute_illumination(
    z_positions_host: np.ndarray,
    z_resampled_host: np.ndarray,
    viewAngles: np.ndarray,
    nv: int,
    dv: float,
    dso: float,
    dsd: float,
    rotview: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nz = len(z_resampled_host)
    det_half_v_mm = (nv / 2.0) * dv
    det_half_h_iso = det_half_v_mm * (dso / dsd)
    illuminated = np.zeros((rotview, nz), dtype=bool)
    for s_angle in range(rotview):
        z_srcs = z_positions_host[s_angle::rotview]
        for z_src in z_srcs:
            illuminated[s_angle] |= np.abs(z_resampled_host - z_src) <= det_half_h_iso

    center_angles = np.zeros(nz)
    has_data = np.zeros(nz, dtype=bool)
    for z in range(nz):
        mask = illuminated[:, z]
        if not mask.any():
            continue
        has_data[z] = True
        angles_z = viewAngles[mask]
        center_angles[z] = np.arctan2(np.sin(angles_z).mean(), np.cos(angles_z).mean()) % (2 * np.pi)
    return illuminated, center_angles, has_data


def compute_fan_delta(
    viewAngles: np.ndarray,
    du: float,
    ndet: int,
    dsd: float,
    uOfst: float = 0.0,
) -> tuple[float, float, np.ndarray]:
    u_pos = (np.arange(ndet) - ndet / 2.0) * du + uOfst
    gamma = np.arctan2(u_pos, dsd).astype(np.float64)
    delta = float(np.max(np.abs(gamma)))
    phi_total = np.pi + 2.0 * delta
    return delta, phi_total, gamma


def apply_step5_zeroing(
    sinogram: np.ndarray,
    viewAngles: np.ndarray,
    center_angles: np.ndarray,
    has_data: np.ndarray,
    phi_total: float,
) -> np.ndarray:
    _, _, nz = sinogram.shape
    result = sinogram.copy()
    for z in range(nz):
        if not has_data[z]:
            result[:, :, z] = 0.0
            continue
        ang_start = center_angles[z] - phi_total / 2.0
        beta = (viewAngles - ang_start) % (2.0 * np.pi)
        outside = beta > phi_total + 1e-8
        if outside.any():
            result[outside, :, z] = 0.0
    return result


def apply_wesarg_parker(
    sinogram: np.ndarray,
    viewAngles: np.ndarray,
    center_angles: np.ndarray,
    has_data: np.ndarray,
    du: float,
    ndet: int,
    dsd: float,
    uOfst: float = 0.0,
    q: float = 0.1,
    support_floor: float = 0.0,
    debug: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    def _smooth(x):
        xc = np.clip(x, -0.5, 0.5)
        return np.where(x <= -0.5, 0.0, np.where(x >= 0.5, 1.0, 0.5 * (1.0 + np.sin(np.pi * xc))))

    support_floor = float(support_floor)
    if support_floor < 0.0 or support_floor >= 1.0:
        raise ValueError("support_floor must be in [0, 1)")
    nview, _, nz = sinogram.shape
    delta, phi_total, gamma_raw = compute_fan_delta(viewAngles, du, ndet, dsd, uOfst)
    eps = 1e-8
    g = np.clip(gamma_raw, -delta + eps, delta - eps)[None, :]
    b_lo_span = 2.0 * (delta + g)
    b_up_span = 2.0 * (delta - g)
    b_lo = q * np.maximum(b_lo_span, eps)
    b_up = q * np.maximum(b_up_span, eps)
    flat_start = b_lo_span
    flat_end = np.pi + 2.0 * g

    sino_out = np.zeros_like(sinogram)
    scale_per_z = np.ones(nz, dtype=np.float64)
    d_beta = 2.0 * np.pi / nview

    for z in range(nz):
        if not has_data[z]:
            continue
        ang_start = center_angles[z] - phi_total / 2.0
        beta = (viewAngles - ang_start) % (2.0 * np.pi)
        in_window = beta <= phi_total + eps
        beta_2d = beta[:, None]
        rho_lo = 0.5 * (_smooth(beta_2d / b_lo - 0.5) + _smooth((beta_2d - b_lo_span) / b_lo + 0.5))
        beta_rel_up = beta_2d - flat_end
        rho_up = 0.5 * (_smooth(beta_rel_up / b_up - 0.5) + _smooth((beta_rel_up - b_up_span) / b_up + 0.5))
        w = np.where(
            beta_2d < flat_start,
            rho_lo,
            np.where(beta_2d < flat_end, 1.0, np.where(beta_2d <= phi_total + eps, 1.0 - rho_up, 0.0)),
        )
        w = np.clip(np.where(in_window[:, None], w, 0.0), 0.0, 1.0)
        if support_floor > 0.0:
            w = support_floor + (1.0 - support_floor) * w
        weight_integral = w.mean(axis=1).sum() * d_beta
        scale = 2.0 * np.pi / max(weight_integral, 1e-10)
        scale_per_z[z] = scale
        sino_out[:, :, z] = sinogram[:, :, z] * w * scale
    if debug:
        print(f"[Wesarg] Weighted {int(has_data.sum())}/{nz} slices (q={q})")
    return sino_out.astype(np.float32), scale_per_z


def rebin_v7_hayes(args, proj_helic, use_cos_tau: bool = True, use_boundary_clamp: bool = True) -> np.ndarray:
    """GPU single-slice rebinning from helical flat-detector projections [view, v, u] to [rotview, u, z]."""
    import cupy as cp

    dtype = cp.float32
    as_f32 = lambda v: cp.asarray(v, dtype=dtype)
    rotview = int(args.rotview)
    nu = int(args.nu)
    nv = int(args.nv)
    nz_rebinned = int(args.nz_rebinned)
    dsd = as_f32(args.dsd)
    dso = as_f32(args.dso)
    du = as_f32(args.du)
    dv = as_f32(args.dv)
    dv_rebinned_host = float(args.dv_rebinned)
    z_positions = cp.asarray(args.z_positions, dtype=dtype)
    z0_host = float(getattr(args, "output_z0_mm", args.z_positions[0]))
    z_resampled_host = np.arange(nz_rebinned, dtype=np.float32) * dv_rebinned_host + z0_host
    z_resampled = cp.asarray(z_resampled_host, dtype=dtype)

    proj_helic_gpu = _ensure_gpu_array(proj_helic, dtype=dtype)
    proj_rebinned = cp.zeros((rotview, nu, nz_rebinned), dtype=dtype)
    half = as_f32(0.5)
    u_offsets = (cp.arange(nu, dtype=dtype) - as_f32(nu) * half + half) * du
    u_offsets_sq = u_offsets ** 2
    scale = (u_offsets_sq + dsd ** 2) / (dso * dsd)
    ray_norm = cp.sqrt(u_offsets_sq + dsd ** 2)
    v_det = (cp.arange(nv, dtype=dtype) - as_f32(nv) * half + half) * dv
    col_idx = cp.arange(nu, dtype=cp.int32)
    if use_cos_tau:
        cos_tau_per_row = 1.0 / cp.sqrt(1.0 + (v_det / dsd) ** 2)

    oob_zero = not use_boundary_clamp
    # Here 'pitch' denotes table travel per gantry rotation in mm.
    distance_host = 0.5 * float(getattr(args, "pitch", 1.0))
    stream = cp.cuda.get_current_stream()
    t0 = time.time()
    with stream:
        for s_angle in range(rotview):
            z_valid = z_positions[s_angle::rotview]
            if z_valid.size == 0:
                continue
            for i_proj in range(z_valid.size):
                z_center = z_valid[i_proj]
                z_center_host = float(cp.asnumpy(z_center))
                idx_lower = max(
                    0,
                    min(nz_rebinned, int((z_center_host - distance_host - z_resampled_host[0]) / dv_rebinned_host)),
                )
                idx_upper = max(
                    0,
                    min(
                        nz_rebinned,
                        int(np.ceil((z_center_host + distance_host - z_resampled_host[0]) / dv_rebinned_host)),
                    ),
                )
                if idx_lower >= idx_upper:
                    continue
                z_slice = slice(idx_lower, idx_upper)
                delta_z = z_center - z_resampled[z_slice]
                v_precise = delta_z[:, cp.newaxis] * scale[cp.newaxis, :]
                detector_values = proj_helic_gpu[s_angle + i_proj * rotview]
                if use_cos_tau:
                    detector_values = detector_values * cos_tau_per_row[:, cp.newaxis]
                v_interp = _interp_detector_along_v_oob(
                    v_axis=v_det,
                    values=detector_values,
                    query=v_precise,
                    col_idx=col_idx,
                    oob_zero=oob_zero,
                )
                denom = cp.sqrt(u_offsets_sq[cp.newaxis, :] + v_precise ** 2 + dsd ** 2)
                block = (ray_norm[cp.newaxis, :] / denom) * v_interp
                proj_rebinned[s_angle, :, z_slice] = cp.transpose(block)
    stream.synchronize()
    result = cp.asnumpy(proj_rebinned)
    print(f"[SSRB] Completed in {time.time() - t0:.1f}s -> shape={result.shape}")
    return result


def run_cli(argv=None):
    parser = argparse.ArgumentParser(prog="python -m highpitch.rebin")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("rebin", "weight"):
        sub = subparsers.add_parser(name)
        sub.add_argument("--input", type=Path, required=True)
        sub.add_argument("--geometry", type=Path, required=True)
        sub.add_argument("--out-dir", type=Path, required=True)
        if name == "weight":
            sub.add_argument("--q", type=float, default=0.1)
        else:
            sub.add_argument("--no-cos-tau", action="store_true")
            sub.add_argument("--oob-zero", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "weight" and not 0 < args.q <= 1:
        parser.error("q must be in (0, 1]")

    meta = json.loads(args.geometry.read_text(encoding="utf-8-sig"))
    data = np.load(args.input, mmap_mode="r", allow_pickle=False)
    if args.command == "rebin":
        required = (
            "rotview", "nu", "nv", "nz_rebinned",
            "dsd", "dso", "du", "dv", "dv_rebinned", "z_positions", "pitch",
        )
        for key in required:
            if key not in meta:
                raise ValueError(f"Missing SSRB parameter: {key}")
        meta["z_positions"] = np.asarray(meta["z_positions"], dtype=np.float32)
        if data.shape != (len(meta["z_positions"]), meta["nv"], meta["nu"]):
            raise ValueError("Expected flat projection array [view, v, u] matching geometry")
        if np.any(np.diff(meta["z_positions"]) <= 0):
            raise ValueError("z_positions must be strictly increasing")
        result = rebin_v7_hayes(
            SimpleNamespace(**meta),
            data,
            use_cos_tau=not args.no_cos_tau,
            use_boundary_clamp=not args.oob_zero,
        )
        summary = {"operation": "ssrb_rebin", "boundary_clamp": not args.oob_zero, "cos_tau": not args.no_cos_tau}
    else:
        for key in ("view_angles_rad", "center_angles_rad", "has_data", "du_mm", "dsd_mm"):
            if key not in meta:
                raise ValueError(f"Missing weighting parameter: {key}")
        angles = np.asarray(meta["view_angles_rad"])
        centers = np.asarray(meta["center_angles_rad"])
        support = np.asarray(meta["has_data"], dtype=bool)
        if (
            data.ndim != 3
            or data.shape[0] != len(angles)
            or data.shape[2] != len(centers)
            or len(centers) != len(support)
        ):
            raise ValueError("Expected sinogram [view, u, z] matching weighting geometry")
        _, width, _ = compute_fan_delta(
            angles, meta["du_mm"], data.shape[1], meta["dsd_mm"], meta.get("u_offset_mm", 0.0)
        )
        short = apply_step5_zeroing(data, angles, centers, support, width)
        result, scale = apply_wesarg_parker(
            short,
            angles,
            centers,
            support,
            meta["du_mm"],
            data.shape[1],
            meta["dsd_mm"],
            uOfst=meta.get("u_offset_mm", 0.0),
            q=args.q,
            debug=False,
        )
        summary = {"operation": "step5_wesarg_weighting", "q": args.q, "scale_per_z": scale.tolist()}

    if not np.isfinite(result).all():
        raise FloatingPointError("Preprocessing output contains NaN/Inf")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / "sinogram.npy", result)
    summary.update(
        input=str(args.input.resolve()),
        geometry=str(args.geometry.resolve()),
        shape=list(result.shape),
    )
    (args.out_dir / "metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    run_cli()
