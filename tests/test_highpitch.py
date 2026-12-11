"""Unit and end-to-end tests for HighPitchCT modules and top-level scripts."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

import evaluate
from highpitch.dataset import (
    ImagePairDataset,
    JointJsonl5SliceDataset,
    SinoPair5SliceDataset,
    VolumeInputDataset,
    make_path_mapper,
    pair_sino_image_records,
    record_pitch,
)
from highpitch.dual_domain import Reconstructor, dual_domain_loss, joint_forward
from highpitch.rebin import apply_wesarg_parker, run_cli as rebin_cli
from highpitch.unet import UNetPrimitive
import infer
import train

torch.set_num_threads(2)


def make_fixture(root: Path):
    records = []
    for i, split in enumerate(("train", "val")):
        arrays = {
            "reprojected_sinogram_zmajor_npy": np.full((4, 32, 32), 0.01, np.float32),
            "gt06_sinogram_zmajor_npy": np.full((4, 32, 32), 0.011, np.float32),
            "input_hu_npy": np.full((4, 32, 32), -700.0, np.float32),
            "target_hu_npy": np.full((4, 32, 32), -690.0, np.float32),
        }
        row = dict(
            case=f"case_{i}",
            pitch=3.2,
            pitch_key="p3p2",
            split=split,
            ready=True,
            valid_range={"start_inclusive": 1, "stop_exclusive": 3},
        )
        for key, arr in arrays.items():
            p = root / f"{i}_{key}.npy"
            np.save(p, arr + np.arange(4, dtype=np.float32)[:, None, None] * 0.001)
            row[key] = str(p)
        records.append(row)
    manifest = root / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    return manifest, records


def make_train_config(root: Path, stage: str, manifest: Path) -> Path:
    cfg = dict(
        stage=stage,
        acquisition="RDC",
        pitch=3.2,
        manifest=str(manifest),
        train_splits=["train"],
        val_splits=["val"],
        out_dir=str(root / f"run_{stage}"),
        residual=True,
        grad_weight=0.3,
        device="cpu",
        base=2,
        epochs=1,
        batch_size=1,
        val_batch_size=1,
        workers=0,
        max_train_steps_per_epoch=1,
        val_max_slices_per_case=1,
    )
    p = root / f"cfg_{stage}.json"
    p.write_text(json.dumps(cfg), encoding="utf-8")
    return p


class HighPitchCTTests(unittest.TestCase):
    def test_config_templates_match_manuscript_protocol(self):
        repo_root = Path(__file__).resolve().parents[1]
        cfg_dir = repo_root / "configs"
        templates = sorted(p for p in cfg_dir.glob("*_stage*.json") if not p.name.startswith("infer_"))
        self.assertEqual(len(templates), 6)
        for p in templates:
            raw = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(raw["batch_size"], 4)
            self.assertEqual(raw["epochs"], 100)
            self.assertEqual(raw["warmup_epochs"], 3)
            self.assertEqual(raw["optimizer"], "adamw")
            expected_lr = 1e-5 if raw["stage"] == "C" else 1e-4
            self.assertAlmostEqual(raw["lr"], expected_lr)

    def test_unet_state_schema(self):
        model = UNetPrimitive(5, 5, 2)
        self.assertEqual(len(model.state_dict()), 118)
        self.assertEqual(sum(isinstance(m, nn.BatchNorm2d) for m in model.modules()), 18)
        self.assertEqual(model(torch.rand(1, 5, 33, 35)).shape, (1, 5, 33, 35))

    def test_pitch_and_pairing_checks(self):
        self.assertEqual(record_pitch({"pitch_key": "p3p2"}), "3.2")
        self.assertEqual(record_pitch({}, default=3.2), "3.2")
        with self.assertRaises(ValueError):
            record_pitch({"pitch": 3.2, "pitch_key": "p2p4"})
        a = {"case": "c1", "pitch": 3.2}
        b = {"case": "c1", "pitch": 2.4}
        with self.assertRaises(ValueError):
            pair_sino_image_records([a], [b])

    def test_patient_leakage_and_acquisition_check(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest, records = make_fixture(root)
            cfg = train.load_config(make_train_config(root, "A", manifest))
            train.check_manifest(cfg)

            records[0]["acquisition"] = "ITF"
            manifest.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Acquisition"):
                train.check_manifest(cfg)

            records[0].pop("acquisition")
            records[1]["case"] = records[0]["case"]
            manifest.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "overlap"):
                train.check_manifest(cfg)

    def test_center_fbp_dual_domain_gradient_flow(self):
        x = torch.rand(1, 5, 32, 32, requires_grad=True)
        image = torch.rand_like(x)

        class MockFBP(nn.Module):
            def forward(self, v):
                return v * 0.001 + 0.0192

        batch = {
            "sino_input": x,
            "sino_target": torch.zeros_like(x),
            "image_input": image,
            "image_target": torch.zeros_like(x),
            "pair_id": ["case_0::3.2"],
        }
        out = joint_forward(
            nn.Identity(),
            nn.Identity(),
            batch,
            fbp_for_pair=lambda _: MockFBP(),
            device=torch.device("cpu"),
            residual_sino=False,
            residual_image=False,
            mu_water=0.0192,
            hu_scale=1000.0,
        )
        self.assertTrue(torch.equal(out["joint_img_in"][:, :2], image[:, :2]))
        self.assertTrue(torch.equal(out["joint_img_in"][:, 3:], image[:, 3:]))
        cfg = SimpleNamespace(sino_weight=0.0, sino_grad_weight=0.0, image_weight=1.0, image_loss_channels="center")
        loss, _ = dual_domain_loss(out, cfg)
        loss.backward()
        self.assertGreater(float(x.grad[:, 2].abs().sum()), 0.0)
        self.assertEqual(float(x.grad[:, :2].abs().sum() + x.grad[:, 3:].abs().sum()), 0.0)

    def test_wesarg_weighting_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sino = np.ones((64, 16, 2), np.float32)
            np.save(root / "input.npy", sino)
            angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
            weighted, _ = apply_wesarg_parker(sino, angles, np.zeros(2), np.array([True, False]), 1.0, 16, 100.0)
            self.assertEqual(float(weighted[:, :, 1].sum()), 0.0)
            self.assertGreater(float(weighted[:, :, 0].sum()), 0.0)

            meta = dict(
                view_angles_rad=angles.tolist(),
                center_angles_rad=[0.0, 1.0],
                has_data=[True, False],
                du_mm=1.0,
                dsd_mm=100.0,
            )
            (root / "geom.json").write_text(json.dumps(meta), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                rebin_cli(
                    [
                        "weight",
                        "--input",
                        str(root / "input.npy"),
                        "--geometry",
                        str(root / "geom.json"),
                        "--out-dir",
                        str(root / "out"),
                    ]
                )
            self.assertEqual(np.load(root / "out/sinogram.npy").shape, sino.shape)

    def test_dataset_neighbour_consistency_across_train_and_infer(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest, rows = make_fixture(root)
            row = dict(rows[0])
            stages = {
                "A": SinoPair5SliceDataset([row], k=5, use_valid_range=True),
                "B": ImagePairDataset([row], multi_slice_k=5, hu_scale=1000.0, use_valid_range=True),
                "C": JointJsonl5SliceDataset(
                    pair_sino_image_records([row], [row]),
                    mapper=make_path_mapper([]),
                    multi_slice_k=5,
                    hu_scale=1000.0,
                    use_valid_range=True,
                ),
            }
            for stage, train_ds in stages.items():
                cfg = train.load_config(make_train_config(root, "A", manifest))
                cfg.stage = stage
                input_only = {k: v for k, v in row.items() if "target" not in k and "gt06" not in k}
                infer_ds = VolumeInputDataset(input_only, cfg)
                for i in range(len(infer_ds)):
                    keys = ("sino_input", "image_input") if stage == "C" else ("input",)
                    for k in keys:
                        torch.testing.assert_close(infer_ds[i][k], train_ds[i][k], rtol=0, atol=0)
            del stages, train_ds, infer_ds

    def test_end_to_end_train_resume_infer_and_evaluate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest, rows = make_fixture(root)
            mask = np.zeros((4, 32, 32), dtype=bool)
            mask[:, 4:28, 4:28] = True
            mask_path = root / "mask.npy"
            np.save(mask_path, mask)
            rows[1]["mask_npy"] = str(mask_path)
            for row in rows:
                row["acquisition"] = "RDC"
            manifest.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

            cfg_path = make_train_config(root, "B", manifest)
            cfg = train.load_config(cfg_path)
            with contextlib.redirect_stdout(io.StringIO()):
                train.train(cfg)

            # Resume to epoch 2
            cfg.resume_checkpoint = Path(cfg.out_dir) / "last.pt"
            cfg.epochs = 2
            with contextlib.redirect_stdout(io.StringIO()):
                train.train(cfg)
            ckpt_path = Path(cfg.out_dir) / "best.pt"
            self.assertIsInstance(Reconstructor.from_checkpoint(ckpt_path), Reconstructor)

            # Target-free inference via CLI flags
            pred_dir = root / "predictions"
            infer_manifest = root / "test_input.jsonl"
            input_only_row = {k: v for k, v in rows[1].items() if k != "target_hu_npy"}
            infer_manifest.write_text(json.dumps(input_only_row) + "\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                infer.main(
                    [
                        "--checkpoint",
                        str(ckpt_path),
                        "--manifest",
                        str(infer_manifest),
                        "--out-dir",
                        str(pred_dir),
                        "--device",
                        "cpu",
                    ]
                )

            pred_vol = np.load(pred_dir / "case_1/prediction.npy")
            self.assertEqual(pred_vol.shape, (4, 32, 32))
            self.assertTrue(np.isnan(pred_vol[[0, 3]]).all())
            self.assertTrue(np.isfinite(pred_vol[1:3]).all())

            # Cohort evaluation (MAE, PSNR, 11x11 ROI-masked SSIM)
            report = evaluate.evaluate_cohort(manifest, pred_dir, splits=["val"], acquisition="RDC", data_range=2000.)
            self.assertEqual(report["num_cases"], 1)
            self.assertTrue(np.isfinite(report["mean"]["mae_hu"]))
            self.assertTrue(np.isfinite(report["mean"]["psnr_db"]))
            self.assertTrue(np.isfinite(report["mean"]["ssim"]))

            # Cross-check 11x11 local masked SSIM against scipy implementation if installed
            try:
                from scipy.ndimage import binary_erosion, uniform_filter
            except ImportError:
                return
            a = np.asarray(pred_vol[1], dtype=np.float64)
            b = np.asarray(np.load(rows[1]["target_hu_npy"])[1], dtype=np.float64)
            m = mask[1]
            centers = binary_erosion(m, structure=np.ones((11, 11), bool), border_value=0)
            a_hu, b_hu = a.copy(), b.copy()
            a, b = (a+1000.)/2000., (b+1000.)/2000.
            ux, uy = uniform_filter(a, size=11), uniform_filter(b, size=11)
            vx = (uniform_filter(a * a, size=11) - ux * ux)
            vy = (uniform_filter(b * b, size=11) - uy * uy)
            vxy = (uniform_filter(a * b, size=11) - ux * uy)
            ref_score = ((2 * ux * uy + .01**2) * (2 * vxy + .03**2)) / (
                (ux * ux + uy * uy + .01**2) * (vx + vy + .03**2)
            )
            ref_ssim = float(ref_score[centers].sum() / int(centers.sum()))
            got_sum, got_cnt = evaluate.local_masked_ssim_2d(a_hu, b_hu, m)
            self.assertEqual(got_cnt, int(centers.sum()))
            self.assertAlmostEqual(got_sum / got_cnt, ref_ssim, places=12)


if __name__ == "__main__":
    unittest.main()
