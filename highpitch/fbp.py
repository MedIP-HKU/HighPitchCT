"""Differentiable 2D fan-beam FBP layer wrapper (CTorch) and HU conversion."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn


def load_geometry(npz_path: str | Path) -> tuple[dict, dict[str, np.ndarray]]:
    """Read one fan-beam bundle; retain its physical offsets and view order."""
    with np.load(npz_path, allow_pickle=True) as bundle:
        meta = bundle["g2d_meta"].item()
        if isinstance(meta, str):
            meta = json.loads(meta)
        arrays = {k: np.array(bundle[k], copy=True) for k in bundle.files if k != "g2d_meta"}
    return meta, arrays


def build_geometry(npz_path: str | Path):
    from CTorch.utils.geometry import Geom2D

    meta, d = load_geometry(npz_path)
    offsets = {k: d["g2d_" + k].tolist() for k in ("xOfst", "yOfst", "xSrc") if "g2d_" + k in d}
    return Geom2D(
        nx=int(meta["nx"]),
        ny=int(meta["ny"]),
        dx=float(meta["dx"]),
        dy=float(meta["dy"]),
        nu=int(meta["nu"]),
        nView=int(meta["nView"]),
        viewAngles=d["g2d_viewAngles"].tolist(),
        du=float(meta["du"]),
        uOfst=d["g2d_uOfst"].tolist(),
        detType="flat",
        SAD=d["g2d_SAD"].tolist(),
        SDD=d["g2d_SDD"].tolist(),
        fixed=True,
        **offsets,
    )


def build_fbp(npz_path: str | Path, device: torch.device) -> nn.Module:
    """Build a differentiable 2D fan-beam FBP operator from a saved geometry bundle."""
    from CTorch.reconstructor.fbpreconstructor import FBPReconstructor

    g2d = build_geometry(npz_path)
    return FBPReconstructor(g2d, "voxel").to(device).eval()


def build_projector(npz_path: str | Path, device: torch.device, algorithm: str) -> nn.Module:
    """Forward project attenuation [mm^-1] with the same bundle used for FBP."""
    from CTorch.projector.projector_interface import Projector

    if algorithm not in {"DD", "SF", "voxel"}:
        raise ValueError("Projection algorithm must be explicitly DD, SF, or voxel")
    return Projector(build_geometry(npz_path), "proj", algorithm, "forward").to(device).eval()


def format_geometry_template(template: str, pair: dict) -> str:
    sino = pair["sino"]
    pitch = str(sino.get("pitch", pair["pitch"]))
    pitch_key = str(sino.get("pitch_key", sino.get("pkey", pair["pitch"])))
    return template.format(
        case=pair["case"],
        pitch=pitch,
        pitch_key=pitch_key,
        pkey=pitch_key,
        domain=str(sino.get("domain", "")),
    )


def geometry_bundle_for_pair(
    pair: dict,
    cfg: Any,
    mapper: Callable[[str | Path], Path] = Path,
) -> Path:
    if getattr(cfg, "geometry_bundle", None) is not None:
        return mapper(cfg.geometry_bundle)
    if getattr(cfg, "geometry_bundle_template", None):
        return mapper(format_geometry_template(cfg.geometry_bundle_template, pair))
    for key in ("geometry_bundle", "bundle_path", "bundle_npz", "npz_path"):
        value = pair["sino"].get(key) or pair["image"].get(key)
        if value:
            p = mapper(value)
            if p.exists():
                return p
    raise FileNotFoundError(
        f"Cannot locate FBP geometry bundle for {pair['pair_id']}. "
        "Specify geometry_bundle in the manifest record or config."
    )


def make_fbp_getter(
    pairs: list[dict],
    cfg: Any,
    mapper: Callable[[str | Path], Path],
    device: torch.device,
) -> Callable[[str], nn.Module]:
    pair_by_id = {p["pair_id"]: p for p in pairs}
    cache: dict[str, nn.Module] = {}

    def get(pair_id: str) -> nn.Module:
        pair = pair_by_id[pair_id]
        bundle = geometry_bundle_for_pair(pair, cfg, mapper)
        key = str(bundle)
        if key not in cache:
            cache[key] = build_fbp(bundle, device)
        return cache[key]

    return get


def fbp_mu_to_hu_norm(img_mu: torch.Tensor, *, mu_water: float = 0.0192, hu_scale: float = 1000.0) -> torch.Tensor:
    """Convert linear attenuation (mm^-1) to normalized HU: ((mu / mu_water - 1) * 1000) / hu_scale."""
    return (img_mu / float(mu_water) - 1.0) * 1000.0 / float(hu_scale)
