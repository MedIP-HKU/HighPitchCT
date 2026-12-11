"""Stage C dual-domain forward pass, loss functions (Eqs. 1-3), and checkpoint reconstructor."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import torch
from torch import nn

from .fbp import fbp_mu_to_hu_norm
from .unet import UNetPrimitive


def gradient_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """First-order spatial gradient-difference loss (GDL, Eq. 1)."""
    pred_dx = pred[..., :, 1:] - pred[..., :, :-1]
    pred_dy = pred[..., 1:, :] - pred[..., :-1, :]
    target_dx = target[..., :, 1:] - target[..., :, :-1]
    target_dy = target[..., 1:, :] - target[..., :-1, :]
    return (pred_dx - target_dx).abs().mean() + (pred_dy - target_dy).abs().mean()


def pretrain_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    grad_weight: float = 0.3,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Stage A / Stage B pretraining loss: L1 + 0.3 * GDL across all 5 channels (Eq. 2)."""
    l1 = torch.nn.functional.l1_loss(pred, target)
    grad = gradient_l1(pred, target)
    return l1 + float(grad_weight) * grad, {"l1_all": l1, "gradient_all": grad}


def dual_domain_loss(
    out: dict[str, Any],
    cfg: Any,
    l1: nn.Module | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Stage C joint fine-tuning loss: image L1 + 0.02 * sino L1 + 0.01 * sino GDL (Eq. 3).

    Sinogram terms supervise all 5 output channels; the image term supervises
    only the central channel by default (``image_loss_channels='center'``).
    """
    if l1 is None:
        l1 = nn.L1Loss()
    channel_mode = getattr(cfg, "image_loss_channels", "center")
    if channel_mode not in {"center", "all"}:
        raise ValueError(f"image_loss_channels must be 'center' or 'all', got {channel_mode!r}")

    center = int(out["center"])
    sino_l1 = l1(out["pred_sino"], out["target_sino"])
    sino_grad = gradient_l1(out["pred_sino"], out["target_sino"])
    img_l1_all = l1(out["pred_img"], out["target_img"])
    img_l1_center = l1(
        out["pred_img"][:, center : center + 1],
        out["target_img"][:, center : center + 1],
    )
    img_term = img_l1_center if channel_mode == "center" else img_l1_all
    loss = (
        float(cfg.sino_weight) * sino_l1
        + float(cfg.sino_grad_weight) * sino_grad
        + float(cfg.image_weight) * img_term
    )
    return loss, {
        "sino_l1": sino_l1,
        "sino_grad": sino_grad,
        "image_l1_all": img_l1_all,
        "image_l1_center": img_l1_center,
    }


def reconstruct_joint(
    sino_unet: nn.Module,
    image_unet: nn.Module,
    batch: dict[str, Any],
    *,
    fbp_for_pair: Callable[[str], nn.Module],
    device: torch.device,
    residual_sino: bool = True,
    residual_image: bool = True,
    mu_water: float = 0.0192,
    hu_scale: float = 1000.0,
) -> dict[str, Any]:
    """Dual-domain forward: SinoNet (5-in/5-out residual) -> center FBP -> center replacement -> ImageNet.

    Only the central sinogram channel passes through differentiable FBP to replace
    the center slice of the 5-slice image stack (4 original neighbors retained);
    inference exports only the central refined image with no cross-window overlap averaging.
    """
    x_sino = batch["sino_input"].to(device, non_blocking=True)
    x_img = batch["image_input"].to(device, non_blocking=True)

    # 5-channel residual prediction; only the central channel feeds into FBP.
    sino_delta = sino_unet(x_sino)
    pred_sino = x_sino + sino_delta if residual_sino else sino_delta

    center = pred_sino.shape[1] // 2
    pred_fbp_norm = []
    for i, pair_id in enumerate(list(batch["pair_id"])):
        fbp = fbp_for_pair(str(pair_id))
        pred_fbp_mu = fbp(pred_sino[i : i + 1, center : center + 1])
        pred_fbp_norm.append(
            fbp_mu_to_hu_norm(pred_fbp_mu, mu_water=mu_water, hu_scale=hu_scale).squeeze(0)
        )
    pred_fbp_center_norm = torch.stack(pred_fbp_norm, dim=0)

    # Replace only the central image slice; retain the 4 neighboring context slices.
    joint_img_in = x_img.clone()
    joint_img_in[:, center : center + 1] = pred_fbp_center_norm
    img_delta = image_unet(joint_img_in)
    pred_img = joint_img_in + img_delta if residual_image else img_delta

    return {
        "pred_sino": pred_sino,
        "pred_img": pred_img,
        "joint_img_in": joint_img_in,
        "fbp_center_norm": pred_fbp_center_norm,
        "center": center,
    }


def joint_forward(sino_unet: nn.Module, image_unet: nn.Module, batch: dict[str, Any], **kwargs) -> dict[str, Any]:
    """Training forward pass attaching ground-truth sinogram and image targets."""
    result = reconstruct_joint(sino_unet, image_unet, batch, **kwargs)
    result["target_sino"] = batch["sino_target"].to(kwargs["device"], non_blocking=True)
    result["target_img"] = batch["image_target"].to(kwargs["device"], non_blocking=True)
    return result


def checkpoint_state(ckpt: dict, branch: str) -> dict:
    for key in ("model", f"{branch}_model", f"{branch}_state_dict", "state_dict"):
        value = ckpt.get(key)
        if isinstance(value, dict):
            return value
    raise KeyError(f"Cannot find model state_dict for branch={branch!r}; keys={sorted(ckpt.keys())}")


def load_pretrained_branch(
    path: str | Path,
    *,
    branch: str,
    base: int,
    multi_slice_k: int,
    device: torch.device,
    residual_override: bool | None = None,
    residual_default: bool = True,
) -> tuple[nn.Module, bool, dict]:
    model = UNetPrimitive(in_ch=multi_slice_k, out_ch=multi_slice_k, base=base).to(device)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint_state(ckpt, branch), strict=True)
    residual = bool(ckpt.get("residual", residual_default)) if residual_override is None else bool(residual_override)
    return model, residual, ckpt


class Reconstructor(nn.Module):
    """Inference wrapper restoring Stage A, Stage B, Stage C, or un-finetuned A+B (Ablation R3) checkpoints."""

    def __init__(self, checkpoint: dict, device: str | torch.device = "cpu"):
        super().__init__()
        init_device = torch.device(device)
        saved = dict(checkpoint.get("config", {}))
        for key in (
            "stage",
            "acquisition",
            "pitch",
            "multi_slice_k",
            "base",
            "base_sino",
            "base_image",
            "residual",
            "residual_sino",
            "residual_image",
            "hu_scale",
            "mu_water",
            "ignore_valid_range",
        ):
            if key not in saved and key in checkpoint:
                saved[key] = checkpoint[key]
        saved.setdefault("multi_slice_k", 5)
        saved.setdefault("base", 64)
        saved.setdefault("base_sino", 64)
        saved.setdefault("base_image", 64)
        saved.setdefault("hu_scale", 1000.0)
        saved.setdefault("mu_water", 0.0192)
        saved.setdefault("residual", True)
        saved.setdefault("residual_sino", True)
        saved.setdefault("residual_image", True)

        self.cfg = SimpleNamespace(**saved)
        if self.cfg.stage not in {"A", "B", "C"}:
            raise ValueError(f"Unsupported checkpoint stage: {getattr(self.cfg, 'stage', None)}")
        k = int(self.cfg.multi_slice_k)
        if k < 1 or k % 2 == 0:
            raise ValueError(f"Invalid multi_slice_k in checkpoint: {k}")

        if self.cfg.stage == "C":
            for branch in ("sino", "image"):
                model = UNetPrimitive(k, k, int(getattr(self.cfg, f"base_{branch}")))
                model.load_state_dict(checkpoint_state(checkpoint, branch), strict=True)
                setattr(self, f"{branch}_model", model)
        else:
            self.model = UNetPrimitive(k, k, int(self.cfg.base))
            self.model.load_state_dict(checkpoint_state(checkpoint, "model"), strict=True)
        self.to(init_device).eval()

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str | torch.device = "cpu") -> "Reconstructor":
        return cls(torch.load(path, map_location="cpu", weights_only=False), device)

    @classmethod
    def from_pair_checkpoints(
        cls,
        sino_path: str | Path,
        image_path: str | Path,
        device: str | torch.device = "cpu",
    ) -> "Reconstructor":
        """Combine separately pretrained Stage A (SinoNet) and Stage B (ImageNet) weights (Ablation R3)."""
        sino_ckpt = torch.load(sino_path, map_location="cpu", weights_only=False)
        img_ckpt = torch.load(image_path, map_location="cpu", weights_only=False)
        s_cfg = dict(sino_ckpt.get("config", {}))
        i_cfg = dict(img_ckpt.get("config", {}))
        for ckpt, cfg, expected in ((sino_ckpt, s_cfg, "A"), (img_ckpt, i_cfg, "B")):
            if cfg.get("stage", ckpt.get("stage")) != expected:
                raise ValueError(f"Expected a Stage {expected} checkpoint")
            for key in ("acquisition", "pitch", "hu_scale", "mu_water", "ignore_valid_range"):
                if key not in cfg and key in ckpt:
                    cfg[key] = ckpt[key]
        for key in ("hu_scale", "mu_water", "ignore_valid_range"):
            if key in s_cfg and key in i_cfg and s_cfg[key] != i_cfg[key]:
                raise ValueError(f"Sino/Image checkpoint {key} mismatch")

        s_acq, i_acq = s_cfg.get("acquisition"), i_cfg.get("acquisition")
        if s_acq and i_acq and s_acq != i_acq:
            raise ValueError(f"Sino/Image checkpoint acquisition mismatch: {s_acq} vs {i_acq}")
        s_pitch, i_pitch = s_cfg.get("pitch"), i_cfg.get("pitch")
        if s_pitch is not None and i_pitch is not None and abs(float(s_pitch) - float(i_pitch)) >= 1e-6:
            raise ValueError(f"Sino/Image checkpoint pitch mismatch: {s_pitch} vs {i_pitch}")

        k_s = int(sino_ckpt.get("multi_slice_k", s_cfg.get("multi_slice_k", 5)))
        k_i = int(img_ckpt.get("multi_slice_k", i_cfg.get("multi_slice_k", 5)))
        if k_s != k_i:
            raise ValueError(f"Sino/Image multi_slice_k mismatch: {k_s} vs {k_i}")

        combined = {
            "stage": "C",
            "sino_model": checkpoint_state(sino_ckpt, "sino"),
            "image_model": checkpoint_state(img_ckpt, "image"),
            "config": {
                "stage": "C",
                "acquisition": s_acq or i_acq,
                "pitch": s_pitch if s_pitch is not None else i_pitch,
                "multi_slice_k": k_s,
                "base_sino": int(sino_ckpt.get("base", s_cfg.get("base", 64))),
                "base_image": int(img_ckpt.get("base", i_cfg.get("base", 64))),
                "residual_sino": bool(sino_ckpt.get("residual", s_cfg.get("residual", True))),
                "residual_image": bool(img_ckpt.get("residual", i_cfg.get("residual", True))),
                "hu_scale": float(i_cfg.get("hu_scale", s_cfg.get("hu_scale", 1000.0))),
                "mu_water": float(i_cfg.get("mu_water", s_cfg.get("mu_water", 0.0192))),
                "ignore_valid_range": bool(
                    i_cfg.get("ignore_valid_range", s_cfg.get("ignore_valid_range", False))
                ),
            },
        }
        return cls(combined, device)

    def forward(self, batch: dict[str, Any], *, fbp_for_pair=None) -> dict[str, Any]:
        cfg = self.cfg
        dev = self.device
        if cfg.stage == "C":
            if fbp_for_pair is None:
                raise ValueError("Stage C inference requires an FBP operator (fbp_for_pair)")
            return reconstruct_joint(
                self.sino_model,
                self.image_model,
                batch,
                fbp_for_pair=fbp_for_pair,
                device=dev,
                residual_sino=bool(cfg.residual_sino),
                residual_image=bool(cfg.residual_image),
                mu_water=float(cfg.mu_water),
                hu_scale=float(cfg.hu_scale),
            )
        x = batch["input"].to(dev, non_blocking=True)
        delta = self.model(x)
        result = {
            "prediction": x + delta if cfg.residual else delta,
            "center": cfg.multi_slice_k // 2,
        }
        if cfg.stage == "A" and fbp_for_pair is not None:
            center = result["center"]
            images = [
                fbp_mu_to_hu_norm(
                    fbp_for_pair(str(pair_id))(result["prediction"][i : i + 1, center : center + 1]),
                    mu_water=float(cfg.mu_water),
                    hu_scale=float(cfg.hu_scale),
                )
                for i, pair_id in enumerate(batch["pair_id"])
            ]
            result["pred_img"] = torch.cat(images, dim=0)
        return result
