"""Target-free volume reconstruction inference from trained Stage A, B, or C checkpoints.

Usage:
    python infer.py --config configs/infer_stageC.json
    python infer.py --checkpoint runs/stageC/best.pt --manifest test.jsonl --out-dir runs/predictions
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from highpitch.dataset import VolumeInputDataset, filter_records, make_path_mapper, read_jsonl
from highpitch.dual_domain import Reconstructor
from highpitch.fbp import geometry_bundle_for_pair, make_fbp_getter


def load_inference_config(path: str | Path) -> SimpleNamespace:
    path = Path(path).resolve()
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    required = {"manifest", "out_dir"}
    defaults = {
        "checkpoint": None,
        "sino_checkpoint": None,
        "image_checkpoint": None,
        "fbp": False,
        "splits": None,
        "domain": "ALL",
        "device": "cuda:0" if torch.cuda.is_available() else "cpu",
        "batch_size": 4,
        "workers": 0,
        "path_map": [],
        "array_cache_size": 2,
        "geometry_bundle": None,
        "geometry_bundle_template": None,
    }
    missing = required - raw.keys()
    if missing:
        raise ValueError(f"Missing inference config keys: {sorted(missing)}")
    unknown = raw.keys() - (required | defaults.keys())
    if unknown:
        raise ValueError(f"Unknown inference config keys: {sorted(unknown)}")

    cfg = dict(defaults, **raw)
    if cfg["splits"] is not None and (
        not isinstance(cfg["splits"], list)
        or not cfg["splits"]
        or not all(isinstance(v, str) and v for v in cfg["splits"])
    ):
        raise ValueError("splits must be null or a nonempty list of split names")

    for key in ("checkpoint", "sino_checkpoint", "image_checkpoint", "manifest", "out_dir", "geometry_bundle", "geometry_bundle_template"):
        if cfg[key] is None:
            continue
        value = os.path.expandvars(str(cfg[key]))
        if "${" in value or "%HPCT_" in value:
            raise ValueError(f"Unresolved environment variable in {key}: {cfg[key]}")
        cfg[key] = value
        if key != "geometry_bundle_template":
            p = Path(value).expanduser()
            cfg[key] = p.resolve() if p.is_absolute() else (path.parent / p).resolve()
    return SimpleNamespace(**cfg)


@torch.inference_mode()
def infer(cfg: SimpleNamespace) -> dict:
    mapper = make_path_mapper(cfg.path_map)
    checkpoint_path = mapper(cfg.checkpoint) if cfg.checkpoint else None
    sino_path = getattr(cfg, "sino_checkpoint", None)
    image_path = getattr(cfg, "image_checkpoint", None)
    if checkpoint_path is not None and not (sino_path or image_path):
        model = Reconstructor.from_checkpoint(checkpoint_path, cfg.device)
    elif checkpoint_path is None and sino_path and image_path:
        model = Reconstructor.from_pair_checkpoints(mapper(sino_path), mapper(image_path), cfg.device)
    else:
        raise ValueError("Provide one checkpoint or both sino_checkpoint and image_checkpoint")
    reconstruct_sino = bool(getattr(cfg, "fbp", False))
    if reconstruct_sino and model.cfg.stage != "A":
        raise ValueError("--fbp is only used with a Stage A checkpoint (R2)")
    out = Path(cfg.out_dir)

    manifest_path = mapper(cfg.manifest)
    split_set = set(cfg.splits) if cfg.splits is not None else None
    rows = filter_records(read_jsonl(manifest_path), domain=cfg.domain, splits=split_set)
    default_pitch = getattr(model.cfg, "pitch", None)
    if not rows:
        raise ValueError(f"No matching records found in {manifest_path}")
    if len({str(r["case"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate cases in inference selection; select one pitch/acquisition per output directory")

    datasets = []
    for row in rows:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", str(row["case"])):
            raise ValueError(f"Invalid case identifier for directory output: {row['case']!r}")
        datasets.append(VolumeInputDataset(row, model.cfg, mapper=mapper, cache_size=cfg.array_cache_size))

    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "stage": model.cfg.stage,
        "acquisition": getattr(model.cfg, "acquisition", None),
        "pitch": default_pitch,
        "checkpoint": str(checkpoint_path) if checkpoint_path else None,
        "sino_checkpoint": str(mapper(sino_path)) if sino_path else None,
        "image_checkpoint": str(mapper(image_path)) if image_path else None,
        "fbp": reconstruct_sino,
        "manifest": str(manifest_path),
        "splits": cfg.splits,
        "cases": [],
    }

    for row, dataset in zip(rows, datasets):
        destination = out / str(row["case"])
        destination.mkdir(parents=True, exist_ok=True)
        fbp = None
        if model.cfg.stage == "C" or reconstruct_sino:
            pair = {
                "case": row["case"],
                "pitch": dataset.pitch,
                "pair_id": f"{row['case']}::{dataset.pitch}",
                "sino": row,
                "image": row,
            }
            fbp = make_fbp_getter([pair], cfg, mapper, model.device)

        if reconstruct_sino:
            with np.load(geometry_bundle_for_pair(pair, cfg, mapper), allow_pickle=True) as geometry:
                meta = geometry["g2d_meta"].item()
                if isinstance(meta, str):
                    meta = json.loads(meta)
            shape = [dataset.nz, int(meta["ny"]), int(meta["nx"])]
            units = "HU"
        elif model.cfg.stage == "A":
            sino_shape = dataset.shapes["sino"]
            shape = sino_shape if dataset.sino_zmajor else [sino_shape[2], sino_shape[0], sino_shape[1]]
            units = "line_integral"
        else:
            shape = dataset.shapes["image"]
            units = "HU"

        volume = np.lib.format.open_memmap(
            destination / "prediction.npy",
            mode="w+",
            dtype=np.float32,
            shape=tuple(shape),
        )
        volume[:] = np.nan
        coverage = np.zeros(shape[0], dtype=bool)
        loader = DataLoader(dataset, batch_size=cfg.batch_size, num_workers=cfg.workers, shuffle=False)
        for batch in loader:
            result = model(batch, fbp_for_pair=fbp)
            prediction = result["pred_img"] if model.cfg.stage == "C" or reconstruct_sino else result["prediction"]
            # Each 5-slice window exports only its central slice, with no overlap averaging across adjacent windows.
            centers = prediction[:, 0 if reconstruct_sino else result["center"]]
            if not torch.isfinite(centers).all():
                raise FloatingPointError(f"Nonfinite reconstruction output for case={row['case']}")
            centers = centers.cpu().numpy()
            if units == "HU":
                centers = centers * float(model.cfg.hu_scale)
            indices = batch["z"].numpy()
            volume[indices] = centers
            coverage[indices] = True

        volume.flush()
        del volume
        np.save(destination / "coverage.npy", coverage)
        if dataset.z_positions_mm is not None:
            np.save(destination / "z_positions_mm.npy", dataset.z_positions_mm)

        case_summary = {
            "case": row["case"],
            "units": units,
            "shape": list(shape),
            "valid_range": [dataset.start, dataset.stop],
            "predicted_slices": int(coverage.sum()),
        }
        (destination / "summary.json").write_text(json.dumps(case_summary, indent=2), encoding="utf-8")
        summary["cases"].append(case_summary)

    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run volume inference from a trained checkpoint.")
    parser.add_argument("--config", type=Path, help="Path to JSON inference config.")
    parser.add_argument("--checkpoint", type=Path, help="Path to model checkpoint (.pt).")
    parser.add_argument("--sino-checkpoint", type=Path, help="Stage A checkpoint for A+B inference (R3).")
    parser.add_argument("--image-checkpoint", type=Path, help="Stage B checkpoint for A+B inference (R3).")
    parser.add_argument("--fbp", action=argparse.BooleanOptionalAction, default=None,
                        help="Reconstruct Stage A center predictions into HU (R2).")
    parser.add_argument("--manifest", type=Path, help="Path to input JSONL manifest.")
    parser.add_argument("--out-dir", type=Path, help="Directory for reconstructed volumes.")
    parser.add_argument("--splits", nargs="+", help="Optional split filter (e.g., test).")
    parser.add_argument("--device", default=None, help="Device string (e.g., cuda:0 or cpu).")
    parser.add_argument("--batch-size", type=int, default=None, help="Inference batch size.")
    parser.add_argument("--workers", type=int, default=None, help="DataLoader worker count.")
    parser.add_argument("--geometry-bundle", type=Path, default=None, help="Optional Stage C geometry .npz.")
    parser.add_argument("--geometry-bundle-template", default=None, help="Optional Stage C geometry template.")
    args = parser.parse_args(argv)

    if args.config is not None:
        cfg = load_inference_config(args.config)
    else:
        if not ((args.checkpoint or (args.sino_checkpoint and args.image_checkpoint)) and args.manifest and args.out_dir):
            parser.error("Provide --config or checkpoints with --manifest and --out-dir.")
        cfg = SimpleNamespace(
            checkpoint=args.checkpoint.resolve() if args.checkpoint else None,
            sino_checkpoint=args.sino_checkpoint.resolve() if args.sino_checkpoint else None,
            image_checkpoint=args.image_checkpoint.resolve() if args.image_checkpoint else None,
            fbp=bool(args.fbp),
            manifest=args.manifest.resolve(),
            out_dir=args.out_dir.resolve(),
            splits=args.splits,
            domain="ALL",
            device="cuda:0" if torch.cuda.is_available() else "cpu",
            batch_size=4,
            workers=0,
            path_map=[],
            array_cache_size=2,
            geometry_bundle=args.geometry_bundle.resolve() if args.geometry_bundle else None,
            geometry_bundle_template=args.geometry_bundle_template,
        )

    if args.checkpoint is not None and not (args.sino_checkpoint or args.image_checkpoint):
        cfg.sino_checkpoint = cfg.image_checkpoint = None
    elif args.sino_checkpoint is not None and args.image_checkpoint is not None and args.checkpoint is None:
        cfg.checkpoint = None
    for key in ("checkpoint", "sino_checkpoint", "image_checkpoint", "manifest", "out_dir"):
        value = getattr(args, key)
        if value is not None:
            setattr(cfg, key, value.resolve())
    if args.fbp is not None:
        cfg.fbp = args.fbp
    if args.splits is not None:
        cfg.splits = args.splits
    if args.device is not None:
        cfg.device = args.device
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.workers is not None:
        cfg.workers = args.workers
    if args.geometry_bundle is not None:
        cfg.geometry_bundle = args.geometry_bundle.resolve()
    if args.geometry_bundle_template is not None:
        cfg.geometry_bundle_template = args.geometry_bundle_template

    print(json.dumps(infer(cfg), indent=2))


if __name__ == "__main__":
    main()
