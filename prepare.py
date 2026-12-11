"""Prepare calibrated helical projections for training or target-free inference.

Read -> SSRB/extrapolation -> short-scan weighting -> FBP -> forward projection.
All paths in a JSON config are relative to that config. See docs/preparation.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from highpitch.fbp import build_fbp, build_projector, load_geometry
from highpitch.rebin import (
    rebin_v7_hayes, compute_illumination, compute_fan_delta,
    apply_step5_zeroing, apply_wesarg_parker,
)


def resolve(base: Path, value: str) -> Path:
    p = Path(os.path.expandvars(value)).expanduser()
    return (base / p).resolve() if not p.is_absolute() else p.resolve()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_projection(spec: dict, base: Path) -> np.ndarray:
    """Read calibrated line integrals, with an explicit detector layout."""
    if spec.get("units") != "line_integral":
        raise ValueError("Projection units must be line_integral; intensity calibration is upstream")
    path = resolve(base, spec["path"])
    fmt = spec.get("format", path.suffix.lower().lstrip("."))
    if fmt == "npy":
        data = np.load(path, mmap_mode="r", allow_pickle=False)
    elif fmt == "npz":
        with np.load(path, allow_pickle=False) as bundle:
            data = np.array(bundle[spec["key"]], copy=True)
    elif fmt == "raw":
        shape = tuple(spec["shape"])
        dtype = np.dtype(spec["dtype"])
        offset = int(spec.get("offset_bytes", 0))
        if dtype.kind not in "fiu" or len(shape) != 3 or any(int(n) != n or n < 1 for n in shape) or offset < 0:
            raise ValueError("raw input requires numeric dtype, positive 3D shape and nonnegative offset")
        if path.stat().st_size != offset + int(np.prod(shape)) * dtype.itemsize:
            raise ValueError("raw byte length does not match shape/dtype/offset_bytes")
        data = np.memmap(path, mode="r", dtype=dtype, shape=shape, offset=offset)
    else:
        raise ValueError("Supported projection formats: npy, npz (explicit key), raw")
    axes = spec["layout"].split("_")
    if data.ndim != 3 or sorted(axes) != ["u", "v", "view"]:
        raise ValueError("layout must be a permutation of view_v_u for a 3D array")
    data = data.transpose(tuple(axes.index(k) for k in ("view", "v", "u")))
    if data.dtype.kind not in "fiu" or not np.isfinite(data).all():
        raise ValueError("Projection input must be finite numeric line integrals")
    return data


def rebin_geometry(spec: dict, base: Path, data: np.ndarray, fan_meta: dict, fan_arrays: dict) -> tuple[dict, np.ndarray, np.ndarray]:
    cfg = dict(spec)
    if "z_positions_npy" in cfg:
        cfg["z_positions"] = np.load(resolve(base, cfg.pop("z_positions_npy")), allow_pickle=False)
    required = ("rotview", "nu", "nv", "nz_rebinned", "dsd", "dso", "du", "dv", "dv_rebinned", "pitch", "z_positions")
    if any(k not in cfg for k in required):
        raise ValueError("Missing rebin geometry parameters: " + str([k for k in required if k not in cfg]))
    for key in required[:-1]:
        if not np.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"Invalid positive geometry parameter: {key}")
    for key in ("rotview", "nu", "nv", "nz_rebinned"):
        if int(cfg[key]) != cfg[key]:
            raise ValueError(f"{key} must be an integer")
    zs = np.asarray(cfg["z_positions"], dtype=np.float64)
    if zs.ndim != 1 or len(zs) < cfg["rotview"] or not np.isfinite(zs).all() or np.any(np.diff(zs) <= 0):
        raise ValueError("z_positions must be finite, strictly increasing, and cover at least one rotation")
    if data.shape != (len(zs), cfg["nv"], cfg["nu"]):
        raise ValueError("Projection shape and rebin geometry disagree")
    if not np.allclose(np.diff(zs), cfg["pitch"] / cfg["rotview"], rtol=1e-4, atol=1e-5):
        raise ValueError("SSRB requires constant table feed: pitch here is mm per rotation")
    for a, b in (("rotview", "nView"), ("nu", "nu"), ("du", "du")):
        if not np.isclose(cfg[a], fan_meta[b], rtol=1e-6):
            raise ValueError(f"SSRB {a} disagrees with fan-beam {b}")
    for key, value in (("g2d_SAD", cfg["dso"]), ("g2d_SDD", cfg["dsd"])):
        if not np.allclose(fan_arrays[key], value, rtol=1e-6):
            raise ValueError("SSRB distances must match the FBP/reprojection bundle")
    # The migrated SSRB kernel assumes a centered flat detector and centered image.
    for key in ("g2d_uOfst", "g2d_xOfst", "g2d_yOfst", "g2d_xSrc"):
        if key in fan_arrays and not np.allclose(fan_arrays[key], 0, atol=1e-7):
            raise ValueError(f"Nonzero {key} is unsupported by this SSRB kernel")
    angles = np.asarray(fan_arrays["g2d_viewAngles"], dtype=np.float64)
    if angles.shape != (int(cfg["rotview"]),) or not np.isfinite(angles).all():
        raise ValueError("One fan angle is required per view in a rotation")
    step = np.angle(np.exp(1j * np.diff(np.r_[angles, angles[0]])))
    if not (np.allclose(step, 2 * np.pi / len(angles), atol=1e-5) or
            np.allclose(step, -2 * np.pi / len(angles), atol=1e-5)):
        raise ValueError("SSRB requires uniformly spaced fan angles covering one full turn")
    cfg["z_positions"] = zs
    output_z0 = float(cfg.get("output_z0_mm",zs[0]))
    if not np.isfinite(output_z0):
        raise ValueError("output_z0_mm must be finite physical mm")
    output_z = output_z0 + np.arange(int(cfg["nz_rebinned"]), dtype=np.float64) * cfg["dv_rebinned"]
    return cfg, output_z, angles


@torch.inference_mode()
def reconstruct_inputs(weighted: np.ndarray, out: Path, bundle: Path, *, device: torch.device,
                       algorithm: str, mu_water: float, batch_size: int) -> tuple[Path, Path]:
    """FBP and project the untouched attenuation image; no clipping/masking."""
    meta, _ = load_geometry(bundle)
    nz = weighted.shape[2]
    fbp = build_fbp(bundle, device)
    projector = build_projector(bundle, device, algorithm)
    image_path, sino_path = out / "input_hu.npy", out / "input_reprojection.npy"
    images = np.lib.format.open_memmap(image_path, mode="w+", dtype=np.float32,
                                     shape=(nz, int(meta["ny"]), int(meta["nx"])))
    sinos = np.lib.format.open_memmap(sino_path, mode="w+", dtype=np.float32,
                                    shape=(nz, int(meta["nView"]), int(meta["nu"])))
    try:
        for start in range(0, nz, batch_size):
            stop = min(start + batch_size, nz)
            sino = torch.from_numpy(np.ascontiguousarray(weighted[:, :, start:stop].transpose(2, 0, 1))).to(device)[:, None]
            mu = fbp(sino)
            projected = projector(mu)
            if mu.shape != (stop-start, 1, int(meta["ny"]), int(meta["nx"])) or projected.shape != sino.shape:
                raise ValueError("Unexpected CTorch FBP/projector shape")
            if not torch.isfinite(mu).all() or not torch.isfinite(projected).all():
                raise FloatingPointError("Nonfinite CTorch FBP/reprojection")
            images[start:stop] = ((mu[:, 0] / mu_water - 1) * 1000).cpu().numpy()
            sinos[start:stop] = projected[:, 0].cpu().numpy()
        images.flush()
        sinos.flush()
    finally:
        del images, sinos
    return image_path, sino_path


def prepare_scan(spec: dict, base: Path, out: Path, bundle: Path, *, device: torch.device,
                 algorithm: str, mu_water: float, batch_size: int) -> dict:
    data = read_projection(spec["projections"], base)
    for field in ("boundary_extrapolation", "short_scan_weighting", "flip_sinogram_u"):
        if field in spec and not isinstance(spec[field],bool):
            raise ValueError(f"{field} must be a boolean")
    meta, arrays = load_geometry(bundle)
    geom, z, angles = rebin_geometry(spec["rebin"], base, data, meta, arrays)
    out.mkdir(parents=True, exist_ok=False)
    source_shape = list(data.shape)
    try:
        rebinned = rebin_v7_hayes(SimpleNamespace(**geom), data, use_cos_tau=True,
                                  use_boundary_clamp=bool(spec["boundary_extrapolation"]))
    finally:
        if isinstance(data, np.memmap):
            data._mmap.close()
    # Explicit adapter only; never infer a flip from patient/target differences.
    if spec.get("flip_sinogram_u", False):
        rebinned = rebinned[:, ::-1, :].copy()
    np.save(out / "rebinned_sinogram.npy", rebinned)
    _, centers, has_data = compute_illumination(geom["z_positions"], z, angles, geom["nv"],
                                               geom["dv"], geom["dso"], geom["dsd"], geom["rotview"])
    if spec["short_scan_weighting"]:
        q = float(spec["wesarg_q"])
        if not 0 < q <= 1:
            raise ValueError("wesarg_q must lie in (0,1]")
        _, span, _ = compute_fan_delta(angles, geom["du"], geom["nu"], geom["dsd"])
        short = apply_step5_zeroing(rebinned, angles, centers, has_data, span)
        weighted, scales = apply_wesarg_parker(short, angles, centers, has_data,
                                               geom["du"], geom["nu"], geom["dsd"], q=q)
    else:
        weighted, scales = rebinned, np.ones(len(z))
    if not np.isfinite(weighted).all():
        raise FloatingPointError("Nonfinite rebinned/weighted sinogram")
    np.save(out / "weighted_sinogram.npy", weighted)
    np.save(out / "z_positions_mm.npy", z)
    np.save(out / "has_data.npy", has_data)
    image, reprojection = reconstruct_inputs(weighted, out, bundle, device=device, algorithm=algorithm,
                                              mu_water=mu_water, batch_size=batch_size)
    source = resolve(base, spec["projections"]["path"])
    return dict(image=str(image), reprojection=str(reprojection), measured_sinogram=str(out / "weighted_sinogram.npy"),
                z=z, has_data=has_data, receipt=dict(input_sha256=sha256(source),
                boundary_extrapolation=spec["boundary_extrapolation"], short_scan_weighting=spec["short_scan_weighting"],
                weighting_scale_per_z=scales.tolist(), source_shape=source_shape))


def prepare(config_path: str | Path) -> dict:
    config_path = Path(config_path).resolve()
    cfg = json.loads(config_path.read_text(encoding="utf-8-sig"))
    base = config_path.parent
    if cfg["acquisition"] not in {"RDC", "ITF"} or not np.isfinite(cfg["pitch"]) or cfg["pitch"] <= 0:
        raise ValueError("Specify acquisition RDC/ITF and positive dimensionless scanner pitch")
    case = cfg["case"]
    if not isinstance(case, str) or not case or Path(case).name != case or case in {".", ".."}:
        raise ValueError("case must be a single directory name")
    batch = cfg.get("batch_size", 1)
    mu_water = float(cfg["mu_water"])
    if not isinstance(batch, int) or batch < 1 or not np.isfinite(mu_water) or mu_water <= 0:
        raise ValueError("batch_size and mu_water must be positive")
    algorithm = cfg["projection_algorithm"]
    if algorithm not in {"DD", "SF", "voxel"}:
        raise ValueError("Explicit projection_algorithm DD/SF/voxel required")
    bundle = resolve(base, cfg["geometry_bundle"])
    out = resolve(base, cfg["out_dir"]) / case
    if out.exists():
        raise FileExistsError(f"Use a fresh output directory: {out}")
    device = torch.device(cfg.get("device", "cuda:0"))
    if device.type == "cuda":
        torch.cuda.set_device(device)
    options = dict(device=device, algorithm=algorithm, mu_water=mu_water, batch_size=batch)
    primary = prepare_scan(cfg["input"], base, out, bundle, **options)
    start, stop = int(cfg["valid_range"]["start_inclusive"]), int(cfg["valid_range"]["stop_exclusive"])
    if not 0 <= start < stop <= len(primary["z"]) or not primary["has_data"][start:stop].all():
        raise ValueError("valid_range must select geometrically supported slices, independently of image metrics")
    record = dict(case=case, split=cfg["split"], acquisition=cfg["acquisition"], pitch=cfg["pitch"],
                  input_hu_npy=primary["image"], reprojected_sinogram_zmajor_npy=primary["reprojection"],
                  geometry_bundle=str(bundle), sino_layout="zmajor", z_positions_mm_npy=str(out / "z_positions_mm.npy"),
                  valid_range=dict(start_inclusive=start, stop_exclusive=stop), ready=True)
    receipts = dict(input=primary["receipt"])
    if "reference" in cfg:
        reference = prepare_scan(cfg["reference"], base, out / "reference", bundle, **options)
        if primary["z"].shape != reference["z"].shape or not np.allclose(primary["z"], reference["z"], atol=1e-6, rtol=0):
            raise ValueError("Input/reference physical z grids differ; explicit upstream resampling is required")
        if not reference["has_data"][start:stop].all():
            raise ValueError("Reference lacks support over valid_range")
        record.update(target_hu_npy=reference["image"], target_sinogram_npy=reference["measured_sinogram"])
        # The measured target is [view,u,z], whereas model inputs are z-major.
        target_path = out / "reference" / "target_sinogram_zmajor.npy"
        np.save(target_path, np.load(reference["measured_sinogram"], mmap_mode="r").transpose(2, 0, 1))
        record.pop("target_sinogram_npy")
        record["gt06_sinogram_zmajor_npy"] = str(target_path)
        receipts["reference"] = reference["receipt"]
    if cfg.get("mask_npy"):
        mask_path = resolve(base, cfg["mask_npy"])
        mask = np.load(mask_path, mmap_mode="r", allow_pickle=False)
        if mask.dtype != np.bool_ or mask.shape != np.load(primary["image"], mmap_mode="r").shape:
            raise ValueError("mask_npy must be a boolean reference-grid [Z,Y,X] mask")
        record["mask_npy"] = str(mask_path)
    receipt = dict(complete=True, geometry_sha256=sha256(bundle), projection_algorithm=algorithm,
                   mu_water=mu_water, config=cfg, config_sha256=sha256(config_path), sources=receipts,
                   arrays={p.name:dict(sha256=sha256(p), shape=list(np.load(p, mmap_mode="r").shape))
                           for p in out.glob("*.npy")})
    (out / "preparation.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    manifest_tmp = out / "manifest.jsonl.tmp"
    manifest_tmp.write_text(json.dumps(record) + "\n", encoding="utf-8")
    manifest_tmp.replace(out / "manifest.jsonl")
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(prepare(args.config), indent=2))


if __name__ == "__main__":
    main()
