"""Staged training script for high-pitch helical CT reconstruction (Stages A, B, and C).

Usage:
    python train.py --config configs/rdc_p3p2_stageA.json
    python train.py --config configs/rdc_p3p2_stageB.json
    python train.py --config configs/rdc_p3p2_stageC.json
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from highpitch.dataset import (
    IMAGE_INPUT_FIELDS,
    IMAGE_TARGET_FIELDS,
    SINO_INPUT_FIELDS,
    SINO_TARGET_FIELDS,
    SINO_VOLUME_INPUT_FIELDS,
    SINO_VOLUME_TARGET_FIELDS,
    ImagePairDataset,
    JointJsonl5SliceDataset,
    SinoPair5SliceDataset,
    field_path,
    filter_records,
    make_path_mapper,
    pair_key,
    pair_sino_image_records,
    read_jsonl,
    record_pitch,
)
from highpitch.dual_domain import (
    dual_domain_loss,
    joint_forward,
    load_pretrained_branch,
    pretrain_loss,
)
from highpitch.fbp import geometry_bundle_for_pair, make_fbp_getter
from highpitch.unet import UNetPrimitive

DEFAULTS = dict(
    domain="ALL",
    multi_slice_k=5,
    base=64,
    base_sino=64,
    base_image=64,
    epochs=100,
    batch_size=4,
    val_batch_size=4,
    workers=0,
    device="cuda:0",
    lr=1e-4,
    lr_min=1e-6,
    lr_sino=None,
    lr_image=None,
    warmup_epochs=3,
    optimizer="adamw",
    weight_decay=0.01,
    seed=42,
    hu_scale=1000.0,
    mu_water=0.0192,
    max_slices_per_case=None,
    val_max_slices_per_case=None,
    max_train_steps_per_epoch=None,
    max_val_batches=None,
    ignore_valid_range=False,
    array_cache_size=4,
    geometry_bundle=None,
    geometry_bundle_template=None,
    path_map=[],
    resume_checkpoint=None,
    early_stop_patience=0,
    early_stop_min_delta=0.0,
    sino_init=None,
    image_init=None,
    freeze_sino=False,
    freeze_image=False,
    best_metric="final_mae_hu",
    ssim_data_range=2.0,
    val_ssim_max_slices=128,
)

PATH_KEYS = {
    "manifest",
    "sino_manifest",
    "image_manifest",
    "sino_init",
    "image_init",
    "out_dir",
    "resume_checkpoint",
    "geometry_bundle",
}


def load_config(path: str | Path) -> argparse.Namespace:
    path = Path(path).resolve()
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    stage = raw.get("stage")
    if stage not in {"A", "B", "C"}:
        raise ValueError("stage must be 'A', 'B', or 'C'")

    required = {"acquisition", "pitch", "train_splits", "val_splits", "out_dir"}
    if stage == "C":
        required |= {
            "sino_manifest",
            "image_manifest",
            "residual_sino",
            "residual_image",
            "sino_weight",
            "sino_grad_weight",
            "image_weight",
            "image_loss_channels",
        }
        if not raw.get("resume_checkpoint"):
            required |= {"sino_init", "image_init"}
    else:
        required |= {"manifest", "residual", "grad_weight"}

    missing = required - raw.keys()
    if missing:
        raise ValueError(f"Missing required config keys: {sorted(missing)}")

    allowed = (
        set(DEFAULTS)
        | required
        | {
            "stage",
            "description",
            "manifest",
            "sino_manifest",
            "image_manifest",
            "sino_init",
            "image_init",
            "residual",
            "grad_weight",
            "residual_sino",
            "residual_image",
            "sino_weight",
            "sino_grad_weight",
            "image_weight",
            "image_loss_channels",
        }
    )
    unknown = raw.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")

    cfg = dict(DEFAULTS, **raw)
    if cfg["acquisition"] not in {"RDC", "ITF"}:
        raise ValueError("acquisition must be 'RDC' or 'ITF'")
    if not cfg["train_splits"] or not cfg["val_splits"]:
        raise ValueError("Nonempty train_splits and val_splits are required")
    if set(cfg["train_splits"]) & set(cfg["val_splits"]):
        raise ValueError("train_splits and val_splits must be disjoint")

    for key in ("batch_size", "val_batch_size", "epochs", "base", "base_sino", "base_image", "multi_slice_k"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if cfg["multi_slice_k"] % 2 == 0:
        raise ValueError("multi_slice_k must be odd")
    if cfg["hu_scale"] <= 0 or cfg["mu_water"] <= 0 or cfg["lr"] <= 0:
        raise ValueError("hu_scale, mu_water, and lr must be positive")
    if cfg["optimizer"] not in {"adam", "adamw"}:
        raise ValueError("optimizer must be 'adam' or 'adamw'")
    if stage == "C" and cfg["freeze_sino"] and cfg["freeze_image"]:
        raise ValueError("Cannot freeze both SinoNet and ImageNet during Stage C training")
    if stage == "C" and cfg["image_loss_channels"] not in {"center", "all"}:
        raise ValueError("image_loss_channels must be 'center' or 'all'")

    for key, value in list(cfg.items()):
        if isinstance(value, str):
            expanded = os.path.expandvars(value)
            if "${" in expanded or "%HPCT_" in expanded:
                raise ValueError(f"Unresolved environment variable in {key}: {value}")
            cfg[key] = expanded
            if key in PATH_KEYS and expanded:
                p = Path(expanded).expanduser()
                cfg[key] = p if p.is_absolute() else (path.parent / p).resolve()
    cfg["config_source"] = str(path)
    return argparse.Namespace(**cfg)


def serializable(cfg: argparse.Namespace) -> dict:
    return {k: str(v) if isinstance(v, Path) else v for k, v in vars(cfg).items()}


def _select_split_records(path: Path, cfg: argparse.Namespace, splits: list[str]) -> list[dict]:
    mapper = make_path_mapper(cfg.path_map)
    records = filter_records(read_jsonl(mapper(path)), domain=cfg.domain, splits=set(splits))
    records = [
        r for r in records if abs(float(record_pitch(r, default=cfg.pitch)) - float(cfg.pitch)) < 1e-6
    ]
    for r in records:
        acq = r.get("acquisition")
        if acq is not None and acq != cfg.acquisition:
            raise ValueError(f"Acquisition mismatch for case={r.get('case')}: expected {cfg.acquisition}, got {acq}")
    if not records:
        raise ValueError(f"No matching records for pitch={cfg.pitch}, splits={splits} in {path}")
    duplicates = [k for k, n in Counter(pair_key(r, cfg.pitch) for r in records).items() if n > 1]
    if duplicates:
        raise ValueError(f"Duplicate case/pitch records: {duplicates[:8]}")
    return records


def get_records(cfg: argparse.Namespace) -> tuple[list[dict], list[dict]]:
    if cfg.stage == "C":
        train_recs = pair_sino_image_records(
            _select_split_records(cfg.sino_manifest, cfg, cfg.train_splits),
            _select_split_records(cfg.image_manifest, cfg, cfg.train_splits),
            default_pitch=cfg.pitch,
        )
        val_recs = pair_sino_image_records(
            _select_split_records(cfg.sino_manifest, cfg, cfg.val_splits),
            _select_split_records(cfg.image_manifest, cfg, cfg.val_splits),
            default_pitch=cfg.pitch,
        )
    else:
        train_recs = _select_split_records(cfg.manifest, cfg, cfg.train_splits)
        val_recs = _select_split_records(cfg.manifest, cfg, cfg.val_splits)

    overlap = {str(r["case"]) for r in train_recs} & {str(r["case"]) for r in val_recs}
    if overlap:
        raise ValueError(f"Patient overlap across train and val splits: {sorted(overlap)}")
    return train_recs, val_recs


def check_manifest(cfg: argparse.Namespace) -> dict:
    train_recs, val_recs = get_records(cfg)
    mapper = make_path_mapper(cfg.path_map)
    arrays = set()
    for rec in train_recs + val_recs:
        if cfg.stage == "C":
            _, sx = field_path(rec["sino"], SINO_INPUT_FIELDS, mapper)
            _, sy = field_path(rec["sino"], SINO_TARGET_FIELDS, mapper)
            _, ix = field_path(rec["image"], IMAGE_INPUT_FIELDS, mapper)
            _, iy = field_path(rec["image"], IMAGE_TARGET_FIELDS, mapper)
            arrays.update((sx, sy, ix, iy))
            z_idx = rec["sino"].get("ms5_z_indices_npy") or rec["sino"].get("z_indices_npy")
            if z_idx:
                arrays.add(mapper(z_idx))
        elif cfg.stage == "A":
            _, sx = field_path(rec, SINO_VOLUME_INPUT_FIELDS, mapper)
            _, sy = field_path(rec, SINO_VOLUME_TARGET_FIELDS, mapper)
            arrays.update((sx, sy))
        else:
            _, ix = field_path(rec, IMAGE_INPUT_FIELDS, mapper)
            _, iy = field_path(rec, IMAGE_TARGET_FIELDS, mapper)
            arrays.update((ix, iy))

    missing = [str(p) for p in sorted(arrays) if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} array files; examples: {missing[:5]}")

    if cfg.stage == "C":
        for pair in train_recs + val_recs:
            bundle = geometry_bundle_for_pair(pair, cfg, mapper)
            if not bundle.is_file():
                raise FileNotFoundError(bundle)
        init_keys = ("resume_checkpoint",) if cfg.resume_checkpoint is not None else ("sino_init", "image_init")
        for key in init_keys:
            if not mapper(getattr(cfg, key)).is_file():
                raise FileNotFoundError(getattr(cfg, key))

    return {
        "stage": cfg.stage,
        "acquisition": cfg.acquisition,
        "pitch": cfg.pitch,
        "train_cases": sorted({str(r["case"]) for r in train_recs}),
        "val_cases": sorted({str(r["case"]) for r in val_recs}),
        "arrays_checked": len(arrays),
    }


def make_scheduler(optimizer: torch.optim.Optimizer, epochs: int, warmup_epochs: int, lr: float, lr_min: float):
    t_cosine = max(epochs - warmup_epochs, 1)

    def schedule(base_lr):
        min_ratio = lr_min / base_lr

        def lr_lambda(ep: int) -> float:
            if ep < warmup_epochs:
                return (ep + 1) / max(warmup_epochs, 1)
            t = (ep - warmup_epochs) / t_cosine
            cosine = 0.5 * (1.0 + np.cos(np.pi * min(max(t, 0.0), 1.0)))
            return min_ratio + (1.0 - min_ratio) * cosine

        return lr_lambda

    return torch.optim.lr_scheduler.LambdaLR(optimizer, [schedule(g["lr"]) for g in optimizer.param_groups])


def _ssim2d_global(pred: np.ndarray, target: np.ndarray, data_range: float) -> float:
    pred = pred.astype(np.float64)
    target = target.astype(np.float64)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    mux, muy = pred.mean(), target.mean()
    vx, vy = pred.var(), target.var()
    cov = ((pred - mux) * (target - muy)).mean()
    return float((2 * mux * muy + c1) * (2 * cov + c2) / ((mux * mux + muy * muy + c1) * (vx + vy + c2)))


@torch.no_grad()
def evaluate_pretrain(model: nn.Module, loader: DataLoader, cfg: argparse.Namespace, device: torch.device) -> dict:
    model.eval()
    l1_sum = grad_sum = abs_sum = sq_sum = 0.0
    samples = pixels = 0
    for i, batch in enumerate(loader, 1):
        x = batch["input"].to(device, non_blocking=True)
        y = batch["target"].to(device, non_blocking=True)
        delta = model(x)
        pred = x + delta if cfg.residual else delta
        if not torch.isfinite(pred).all():
            raise FloatingPointError("Nonfinite validation prediction")
        _, parts = pretrain_loss(pred, y, cfg.grad_weight)
        b = len(pred)
        l1_sum += float(parts["l1_all"]) * b
        grad_sum += float(parts["gradient_all"]) * b
        scale = cfg.hu_scale if cfg.stage == "B" else 1.0
        diff = (pred[:, cfg.multi_slice_k // 2] - y[:, cfg.multi_slice_k // 2]) * scale
        abs_sum += float(diff.abs().sum())
        sq_sum += float((diff * diff).sum())
        pixels += diff.numel()
        samples += b
        if cfg.max_val_batches is not None and i >= cfg.max_val_batches:
            break
    return {
        "l1_all": l1_sum / max(samples, 1),
        "gradient_all": grad_sum / max(samples, 1),
        "center_mae": abs_sum / max(pixels, 1),
        "center_rmse": (sq_sum / max(pixels, 1)) ** 0.5,
        "center_units": "HU" if cfg.stage == "B" else "line_integral",
        "slices": samples,
    }


@torch.no_grad()
def evaluate_joint(
    sino_unet: nn.Module,
    image_unet: nn.Module,
    loader: DataLoader,
    *,
    fbp_for_pair,
    device: torch.device,
    cfg: argparse.Namespace,
) -> dict:
    sino_unet.eval()
    image_unet.eval()
    l1 = nn.L1Loss()
    totals = {"loss": 0.0, "sino_l1": 0.0, "sino_grad": 0.0, "image_l1_all": 0.0, "image_l1_center": 0.0}
    img_abs_hu = img_sq_hu = fbp_abs_hu = fbp_sq_hu = 0.0
    n_img = n_fbp = n_slices = 0
    ssim_values: list[float] = []

    for batch_idx, batch in enumerate(loader, 1):
        out = joint_forward(
            sino_unet,
            image_unet,
            batch,
            fbp_for_pair=fbp_for_pair,
            device=device,
            residual_sino=cfg.residual_sino,
            residual_image=cfg.residual_image,
            mu_water=cfg.mu_water,
            hu_scale=cfg.hu_scale,
        )
        loss, parts = dual_domain_loss(out, cfg, l1)
        b = int(out["pred_sino"].shape[0])
        totals["loss"] += float(loss.detach().cpu()) * b
        for k, v in parts.items():
            totals[k] += float(v.detach().cpu()) * b

        center = int(out["center"])
        pred_center = out["pred_img"][:, center : center + 1]
        target_center = out["target_img"][:, center : center + 1]
        img_diff_hu = (pred_center - target_center) * cfg.hu_scale
        fbp_diff_hu = (out["fbp_center_norm"] - target_center) * cfg.hu_scale

        img_abs_hu += float(img_diff_hu.abs().sum().cpu())
        img_sq_hu += float((img_diff_hu * img_diff_hu).sum().cpu())
        fbp_abs_hu += float(fbp_diff_hu.abs().sum().cpu())
        fbp_sq_hu += float((fbp_diff_hu * fbp_diff_hu).sum().cpu())
        n_img += int(img_diff_hu.numel())
        n_fbp += int(fbp_diff_hu.numel())
        n_slices += b

        pred_np = pred_center.detach().cpu().numpy()
        target_np = target_center.detach().cpu().numpy()
        for i in range(pred_np.shape[0]):
            if cfg.val_ssim_max_slices == 0 or (
                cfg.val_ssim_max_slices > 0 and len(ssim_values) >= cfg.val_ssim_max_slices
            ):
                break
            ssim_values.append(_ssim2d_global(pred_np[i, 0], target_np[i, 0], cfg.ssim_data_range))
        if cfg.max_val_batches is not None and batch_idx >= cfg.max_val_batches:
            break

    img_rmse = (img_sq_hu / max(n_img, 1)) ** 0.5
    fbp_rmse = (fbp_sq_hu / max(n_fbp, 1)) ** 0.5
    summary = {k: v / max(n_slices, 1) for k, v in totals.items()}
    summary.update(
        slices=n_slices,
        final_center_mae_hu=img_abs_hu / max(n_img, 1),
        final_center_rmse_hu=img_rmse,
        final_center_psnr_hu_2000=float(20.0 * np.log10(2000.0 / max(img_rmse, 1e-12))),
        final_center_global_ssim_monitor=float(np.mean(ssim_values)) if ssim_values else float("nan"),
        global_ssim_monitor_slices=len(ssim_values),
        fbp_before_image_mae_hu=fbp_abs_hu / max(n_fbp, 1),
        fbp_before_image_psnr_hu_2000=float(20.0 * np.log10(2000.0 / max(fbp_rmse, 1e-12))),
    )
    return summary


def _select_best_metric(summary: dict, name: str) -> float:
    if name == "val_loss":
        return float(summary["loss"])
    if name == "final_mae_hu":
        return float(summary["final_center_mae_hu"])
    if name == "final_psnr_hu":
        return -float(summary["final_center_psnr_hu_2000"])
    return float(summary[name])


def build_datasets(cfg: argparse.Namespace, train_recs: list[dict], val_recs: list[dict]):
    mapper = make_path_mapper(cfg.path_map)

    def _make(records, limit):
        common = dict(max_slices_per_case=limit, use_valid_range=not cfg.ignore_valid_range)
        if cfg.stage == "C":
            return JointJsonl5SliceDataset(
                records,
                mapper=mapper,
                multi_slice_k=cfg.multi_slice_k,
                hu_scale=cfg.hu_scale,
                array_cache_size=cfg.array_cache_size,
                **common,
            )
        if cfg.stage == "A":
            return SinoPair5SliceDataset(
                records, mapper=mapper, k=cfg.multi_slice_k, array_cache_size=cfg.array_cache_size, **common
            )
        return ImagePairDataset(
            records, mapper=mapper, multi_slice_k=cfg.multi_slice_k,
            hu_scale=cfg.hu_scale, array_cache_size=cfg.array_cache_size, **common
        )

    return _make(train_recs, cfg.max_slices_per_case), _make(val_recs, cfg.val_max_slices_per_case)


def train(cfg: argparse.Namespace):
    summary = check_manifest(cfg)
    out_dir = Path(cfg.out_dir)
    device = torch.device(cfg.device)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)

    train_recs, val_recs = get_records(cfg)
    train_ds, val_ds = build_datasets(cfg, train_recs, val_recs)
    mapper = make_path_mapper(cfg.path_map)
    resume = (
        torch.load(mapper(cfg.resume_checkpoint), map_location="cpu", weights_only=False)
        if cfg.resume_checkpoint is not None
        else None
    )

    if cfg.stage != "C":
        branches = {"model": UNetPrimitive(cfg.multi_slice_k, cfg.multi_slice_k, cfg.base).to(device)}
    else:
        branches = {}
        for branch in ("sino", "image"):
            if resume is not None:
                model = UNetPrimitive(
                    cfg.multi_slice_k, cfg.multi_slice_k, getattr(cfg, f"base_{branch}")
                ).to(device)
            else:
                model, _, _ = load_pretrained_branch(
                    mapper(getattr(cfg, f"{branch}_init")),
                    branch=branch,
                    base=getattr(cfg, f"base_{branch}"),
                    multi_slice_k=cfg.multi_slice_k,
                    device=device,
                    residual_override=getattr(cfg, f"residual_{branch}"),
                )
            if getattr(cfg, f"freeze_{branch}", False):
                model.requires_grad_(False)
                model.eval()
            branches[f"{branch}_model"] = model

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.val_batch_size,
        shuffle=False,
        num_workers=cfg.workers,
        pin_memory=device.type == "cuda",
    )

    if cfg.stage == "C":
        fbp_getter = make_fbp_getter(train_recs + val_recs, cfg, mapper, device)
        groups = []
        for key, model in branches.items():
            branch_name = key.split("_")[0]
            if getattr(cfg, f"freeze_{branch_name}", False):
                continue
            groups.append({"params": model.parameters(), "lr": getattr(cfg, f"lr_{branch_name}") or cfg.lr})
    else:
        fbp_getter = None
        groups = [{"params": branches["model"].parameters(), "lr": cfg.lr}]

    optimizer_cls = torch.optim.AdamW if cfg.optimizer == "adamw" else torch.optim.Adam
    optimizer = optimizer_cls(groups, weight_decay=cfg.weight_decay)
    scheduler = make_scheduler(optimizer, cfg.epochs, cfg.warmup_epochs, cfg.lr, cfg.lr_min)
    l1 = nn.L1Loss()

    start_epoch = 1
    best = float("inf")
    stale = 0
    if resume is not None:
        if resume.get("stage") != cfg.stage:
            raise ValueError(f"Resume checkpoint stage ({resume.get('stage')}) != config stage ({cfg.stage})")
        for key, model in branches.items():
            model.load_state_dict(resume[key], strict=True)
        if "optimizer" in resume:
            optimizer.load_state_dict(resume["optimizer"])
        if "scheduler" in resume:
            scheduler.load_state_dict(resume["scheduler"])
        start_epoch = int(resume.get("epoch", 0)) + 1
        best = float(resume.get("best_metric", float("inf")))
        stale = int(resume.get("stale_epochs", 0))
        if "torch_rng" in resume:
            torch.set_rng_state(resume["torch_rng"])
        if "numpy_rng" in resume:
            np.random.set_state(resume["numpy_rng"])
        if "python_rng" in resume:
            random.setstate(resume["python_rng"])
        if device.type == "cuda" and resume.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(resume["cuda_rng"])

    out_dir.mkdir(parents=True, exist_ok=True)
    resolved = serializable(cfg)
    resolved.update(
        train_cases=summary["train_cases"],
        val_cases=summary["val_cases"],
        train_slices=len(train_ds),
        val_slices=len(val_ds),
    )
    (out_dir / "train_config.json").write_text(json.dumps(resolved, indent=2), encoding="utf-8")

    for epoch in range(start_epoch, cfg.epochs + 1):
        started = time.perf_counter()
        for key, model in branches.items():
            if cfg.stage == "C" and getattr(cfg, f"freeze_{key.split('_')[0]}", False):
                model.eval()
            else:
                model.train()

        total_loss = 0.0
        count = 0
        for step, batch in enumerate(train_loader, 1):
            optimizer.zero_grad(set_to_none=True)
            if cfg.stage == "C":
                out = joint_forward(
                    branches["sino_model"],
                    branches["image_model"],
                    batch,
                    fbp_for_pair=fbp_getter,
                    device=device,
                    residual_sino=cfg.residual_sino,
                    residual_image=cfg.residual_image,
                    mu_water=cfg.mu_water,
                    hu_scale=cfg.hu_scale,
                )
                loss, _ = dual_domain_loss(out, cfg, l1)
                b = len(out["pred_img"])
            else:
                x = batch["input"].to(device, non_blocking=True)
                y = batch["target"].to(device, non_blocking=True)
                delta = branches["model"](x)
                pred = x + delta if cfg.residual else delta
                loss, _ = pretrain_loss(pred, y, cfg.grad_weight)
                b = len(pred)

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch={epoch}, step={step}")
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * b
            count += b
            if cfg.max_train_steps_per_epoch is not None and step >= cfg.max_train_steps_per_epoch:
                break

        scheduler.step()
        if cfg.stage == "C":
            val = evaluate_joint(
                branches["sino_model"],
                branches["image_model"],
                val_loader,
                fbp_for_pair=fbp_getter,
                device=device,
                cfg=cfg,
            )
            metric = _select_best_metric(val, cfg.best_metric)
        else:
            val = evaluate_pretrain(branches["model"], val_loader, cfg, device)
            metric = val["l1_all"]

        if not np.isfinite(metric):
            raise FloatingPointError("Nonfinite validation metric")
        improved = metric < best - cfg.early_stop_min_delta
        best = metric if improved else best
        stale = 0 if improved else stale + 1

        row = dict(
            epoch=epoch,
            train_loss=total_loss / max(count, 1),
            validation=val,
            selection_metric=metric,
            best_metric=best,
            seconds=time.perf_counter() - started,
        )
        with (out_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

        checkpoint = dict(
            epoch=epoch,
            stage=cfg.stage,
            config=resolved,
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            best_metric=best,
            stale_epochs=stale,
            torch_rng=torch.get_rng_state(),
            numpy_rng=np.random.get_state(),
            python_rng=random.getstate(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            **{k: m.state_dict() for k, m in branches.items()},
        )
        if cfg.stage != "C":
            checkpoint.update(residual=cfg.residual, base=cfg.base, multi_slice_k=cfg.multi_slice_k)
        else:
            checkpoint.update(
                residual_sino=cfg.residual_sino,
                residual_image=cfg.residual_image,
                base_sino=cfg.base_sino,
                base_image=cfg.base_image,
                multi_slice_k=cfg.multi_slice_k,
            )
        torch.save(checkpoint, out_dir / "last.pt")
        if improved:
            torch.save(checkpoint, out_dir / "best.pt")
        print(json.dumps(row), flush=True)
        if cfg.early_stop_patience > 0 and stale >= cfg.early_stop_patience:
            break


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train high-pitch CT reconstruction models (Stages A, B, C).")
    parser.add_argument("--config", type=Path, required=True, help="Path to JSON training config.")
    parser.add_argument("--check-only", action="store_true", help="Run manifest and file preflight checks only.")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.check_only:
        print(json.dumps(check_manifest(cfg), indent=2))
        return
    train(cfg)


if __name__ == "__main__":
    main()
