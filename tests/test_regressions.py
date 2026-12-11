"""Regression checks for worker spawning, ablations, geometry, and evaluation selection."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

import evaluate
import infer
import prepare
import train
from highpitch.dataset import (
    ImagePairDataset, JointJsonl5SliceDataset, SinoPair5SliceDataset,
    VolumeInputDataset, make_path_mapper, pair_sino_image_records,
)
from highpitch.dual_domain import Reconstructor
from highpitch.fbp import build_fbp, geometry_bundle_for_pair
from highpitch.unet import UNetPrimitive
from test_highpitch import make_fixture, make_train_config


class LinearFBP(nn.Module):
    def forward(self, sino):
        return sino * 0.001 + 0.0192


class RegressionTests(unittest.TestCase):
    def fixture(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        manifest, rows = make_fixture(root)
        return root, manifest, rows

    def checkpoint(self, root, stage):
        model = UNetPrimitive(5, 5, 2)
        for tensor in model.state_dict().values():
            tensor.zero_()
        cfg = dict(stage=stage, acquisition="RDC", pitch=3.2, base=2,
                   multi_slice_k=5, residual=True, hu_scale=1000.0, mu_water=0.0192)
        ckpt = dict(stage=stage, config=cfg, model=model.state_dict())
        path = root / f"{stage}.pt"
        torch.save(ckpt, path)
        return path

    def test_windows_spawn_joint_dataset_with_path_mapping(self):
        root, _, rows = self.fixture()
        row = {k: v.replace(str(root), "/remote") if isinstance(v, str) else v for k, v in rows[0].items()}
        ds = JointJsonl5SliceDataset(pair_sino_image_records([row], [row]),
                                    mapper=make_path_mapper([f"/remote={root}"]))
        expected = ds[0]["sino_input"]  # Warm the mmap cache before Windows worker spawning.
        loader = DataLoader(ds, batch_size=1, num_workers=1, multiprocessing_context="spawn")
        batches = list(loader)
        self.assertEqual([int(b["z"][0]) for b in batches], [1, 2])
        torch.testing.assert_close(batches[0]["sino_input"][0], expected)

    def test_layout_and_aliases_mapping_across_stages(self):
        root, manifest, rows = self.fixture()
        # Explicit layout supports arbitrary detector sizes; no 576x736 shape guessing.
        for layout in ("zmajor", "view_u_z"):
            row = dict(rows[0], sino_layout=layout)
            for old, new in (("reprojected_sinogram_zmajor_npy", "input_reprojected_sinogram_npy"),
                             ("gt06_sinogram_zmajor_npy", "target_sinogram_npy"),
                             ("input_hu_npy", "input_fbp_hu_npy"),
                             ("target_hu_npy", "target_fbp_hu_npy")):
                original = row.pop(old)
                arr = np.load(original)
                if "sinogram" in old and layout == "view_u_z":
                    arr = arr.transpose(1, 2, 0)
                path = root / f"{layout}_{new}.npy"
                np.save(path, arr)
                row[new] = str(path).replace(str(root), "/remote")
            mapper = make_path_mapper([f"/remote={root}"])
            for stage, ds in (
                ("A", SinoPair5SliceDataset([row], mapper=mapper)),
                ("B", ImagePairDataset([row], mapper=mapper)),
                ("C", JointJsonl5SliceDataset(pair_sino_image_records([row], [row]), mapper=mapper)),
            ):
                cfg = SimpleNamespace(stage=stage, multi_slice_k=5, hu_scale=1000.0, pitch=3.2)
                inputs = VolumeInputDataset(row, cfg, mapper=mapper)
                keys = ("sino_input", "image_input") if stage == "C" else ("input",)
                for key in keys:
                    torch.testing.assert_close(inputs[0][key], ds[0][key], rtol=0, atol=0)
            cfg = train.load_config(make_train_config(root, "A", manifest))
            cfg.path_map = [f"/remote={root}"]
            train_ds, _ = train.build_datasets(cfg, [row], [row])
            torch.testing.assert_close(train_ds[0]["input"], inputs[0]["sino_input"])

    def test_stage_a_preflight_rejects_ms5_only_manifest(self):
        root, manifest, rows = self.fixture()
        for row in rows:
            row["ms5_reprojected_sinogram_npy"] = row.pop("reprojected_sinogram_zmajor_npy")
            row["ms5_gt06_sinogram_npy"] = row.pop("gt06_sinogram_zmajor_npy")
        manifest.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        with self.assertRaises(KeyError):
            train.check_manifest(train.load_config(make_train_config(root, "A", manifest)))

    def test_legacy_alias_layout_is_shared_with_explicit_override(self):
        root, _, rows = self.fixture()
        path = root / "legacy_sino.npy"
        np.save(path, np.broadcast_to(np.arange(4, dtype=np.float32)[:, None, None], (4, 576, 736)))
        row = dict(rows[0], input_reprojected_sinogram_npy=str(path), target_sinogram_npy=str(path), sino_layout="zmajor")
        row.pop("reprojected_sinogram_zmajor_npy")
        row.pop("gt06_sinogram_zmajor_npy")
        ds_a = SinoPair5SliceDataset([row])
        ds_c = JointJsonl5SliceDataset(pair_sino_image_records([row], [row]))
        cfg = SimpleNamespace(stage="C", multi_slice_k=5, hu_scale=1000., pitch=3.2)
        inputs = VolumeInputDataset(row, cfg)
        self.assertEqual(len(ds_a), len(inputs))
        torch.testing.assert_close(ds_a[0]["input"], ds_c[0]["sino_input"], rtol=0, atol=0)
        torch.testing.assert_close(ds_a[0]["input"], inputs[0]["sino_input"], rtol=0, atol=0)
        self.assertFalse(VolumeInputDataset(dict(row, sino_layout="view_u_z"), cfg).sino_zmajor)

    def test_r2_r3_target_free_cli_and_geometry_precedence(self):
        root, manifest, rows = self.fixture()
        a, b = self.checkpoint(root, "A"), self.checkpoint(root, "B")
        bundle = root / "explicit.npz"
        np.savez(bundle, g2d_meta=dict(nx=32, ny=32))
        row = {k: v for k, v in rows[0].items() if "target" not in k and "gt06" not in k}
        row["geometry_bundle"] = str(root / "unused_manifest.npz")
        manifest.write_text(json.dumps(row), encoding="utf-8")
        config_path = root / "infer.json"
        config_path.write_text(json.dumps(dict(checkpoint=str(root / "old.pt"),
                                               manifest=str(root / "old.jsonl"),
                                               out_dir=str(root / "old-output"))), encoding="utf-8")
        seen = []

        def fake_builder(path, device):
            seen.append(path)
            return LinearFBP().to(device)

        for name, flags in (
            ("R2", ["--checkpoint", str(a), "--fbp"]),
            ("R3", ["--sino-checkpoint", str(a), "--image-checkpoint", str(b)]),
        ):
            out = root / name
            with patch("highpitch.fbp.build_fbp", side_effect=fake_builder), contextlib.redirect_stdout(io.StringIO()):
                infer.main(["--config", str(config_path)] + flags + ["--manifest", str(manifest), "--out-dir", str(out),
                                    "--geometry-bundle", str(bundle), "--device", "cpu"])
            prediction = np.load(out / "case_0/prediction.npy")
            sino = np.load(rows[0]["reprojected_sinogram_zmajor_npy"])
            expected = ((sino[1:3] * 0.001 + 0.0192) / 0.0192 - 1) * 1000
            np.testing.assert_allclose(prediction[1:3], expected, atol=1e-5)
            self.assertTrue(np.isnan(prediction[[0, 3]]).all())
        self.assertEqual(seen, [bundle, bundle])
        self.assertFalse((root / "old-output").exists())
        pair = pair_sino_image_records([row], [row])[0]
        cfg = SimpleNamespace(geometry_bundle=None, geometry_bundle_template=str(root / "{case}.npz"))
        self.assertEqual(geometry_bundle_for_pair(pair, cfg), root / "case_0.npz")
        combined = Reconstructor.from_pair_checkpoints(a, b).to("meta")
        self.assertEqual(combined.device.type, "meta")
        with self.assertRaisesRegex(ValueError, "Stage A"):
            Reconstructor.from_pair_checkpoints(b, a)

    def test_stage_c_training_freezes_weights_and_bn_buffers(self):
        root, _, rows = self.fixture()
        # Use nonzero pretrained branches to exercise training gradients.
        a, b = self.checkpoint(root, "A"), self.checkpoint(root, "B")
        for path in (a, b):
            ckpt = torch.load(path, weights_only=False)
            ckpt["model"] = UNetPrimitive(5, 5, 2).state_dict()
            torch.save(ckpt, path)
        geometry = root / "geometry.npz"
        geometry.touch()
        for frozen in ("sino", "image"):
            cfg = dict(stage="C", acquisition="RDC", pitch=3.2, sino_manifest="manifest.jsonl",
                       image_manifest="manifest.jsonl", sino_init=str(a), image_init=str(b),
                       train_splits=["train"], val_splits=["val"], out_dir=str(root / frozen),
                       base_sino=2, base_image=2, residual_sino=True, residual_image=True,
                       sino_weight=0.02, sino_grad_weight=0.01, image_weight=1.0,
                       image_loss_channels="center", device="cpu", workers=1, batch_size=1,
                       val_batch_size=1, epochs=1, max_train_steps_per_epoch=1,
                       val_max_slices_per_case=1, geometry_bundle=str(geometry),
                       **{f"freeze_{frozen}": True})
            path = root / "C.json"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            config = train.load_config(path)
            with patch("train.make_fbp_getter", return_value=lambda _: LinearFBP()), contextlib.redirect_stdout(io.StringIO()):
                train.train(config)
            after = torch.load(root / frozen / "last.pt", weights_only=False)
            before = torch.load(a if frozen == "sino" else b, weights_only=False)["model"]
            for key, value in before.items():
                torch.testing.assert_close(value, after[f"{frozen}_model"][key], rtol=0, atol=0)
            active = "image" if frozen == "sino" else "sino"
            before_active = torch.load(b if active == "image" else a, weights_only=False)["model"]
            self.assertFalse(torch.equal(before_active["out_conv.weight"], after[f"{active}_model"]["out_conv.weight"]))
            log = json.loads((root / frozen / "metrics.jsonl").read_text(encoding="utf-8"))
            self.assertIn("final_center_global_ssim_monitor", log["validation"])

    def test_scheduler_uses_absolute_floor_per_branch(self):
        params = [nn.Parameter(torch.ones(())) for _ in range(2)]
        opt = torch.optim.Adam([dict(params=[params[0]], lr=1e-4), dict(params=[params[1]], lr=1e-5)])
        scheduler = train.make_scheduler(opt, epochs=10, warmup_epochs=3, lr=1e-4, lr_min=1e-6)
        for _ in range(10):
            opt.step()
            scheduler.step()
        np.testing.assert_allclose(scheduler.get_last_lr(), [1e-6, 1e-6], rtol=1e-12)

    def test_scheduler_resume_preserves_warmup_and_cosine(self):
        def make(legacy=False):
            opt = torch.optim.Adam([dict(params=[nn.Parameter(torch.ones(()))], lr=lr)
                                    for lr in (1e-4, 1e-5)])
            if legacy:
                def scale(epoch, base):
                    if epoch < 3:
                        return (epoch + 1) / 3
                    return 1e-6/base + (1-1e-6/base)*.5*(1+np.cos(np.pi*(epoch-3)/7))
                return opt, torch.optim.lr_scheduler.LambdaLR(opt, [lambda ep, base=g["lr"]: scale(ep, base)
                                                                   for g in opt.param_groups])
            return opt, train.make_scheduler(opt, epochs=10, warmup_epochs=3, lr=1e-4, lr_min=1e-6)

        for legacy in (False, True):
            for completed_epochs in (1, 3, 6):
                original, schedule = make(legacy)
                for _ in range(completed_epochs):
                    original.step(); schedule.step()
                opt_state, sched_state = copy.deepcopy(original.state_dict()), copy.deepcopy(schedule.state_dict())
                resumed, continued = make()
                resumed.load_state_dict(opt_state)
                train.restore_scheduler(continued, sched_state, warmup_epochs=3)
                for _ in range(completed_epochs, 10):
                    original.step(); schedule.step()
                    resumed.step(); continued.step()
                    np.testing.assert_allclose(continued.get_last_lr(), schedule.get_last_lr(), rtol=1e-12)

    def test_config_paths_are_shared_across_train_infer_and_prepare(self):
        root, _, _ = self.fixture()
        config = make_train_config(root, "B", root / "manifest.jsonl")
        raw = json.loads(config.read_text())
        raw["out_dir"] = "${HPCT_CONFIG_TEST}/training"
        config.write_text(json.dumps(raw))
        with patch.dict(os.environ, HPCT_CONFIG_TEST="results"):
            self.assertEqual(train.load_config(config).out_dir, root / "results/training")
            config.write_text(json.dumps(dict(manifest="manifest.jsonl", out_dir="${HPCT_CONFIG_TEST}/inference")))
            self.assertEqual(infer.load_inference_config(config).out_dir, root / "results/inference")
            self.assertEqual(prepare.resolve(root, "${HPCT_CONFIG_TEST}/projections.npy"), root / "results/projections.npy")

    def test_evaluation_intersection_masks_and_duplicate_filters(self):
        root, manifest, rows = self.fixture()
        mask_path = root / "mask.npy"
        np.save(mask_path, np.ones((4,32,32), bool))
        row = dict(rows[0], acquisition="RDC", mask_npy=str(mask_path))
        out = root / "pred" / "case_0"
        out.mkdir(parents=True)
        target = np.load(row["target_hu_npy"])
        pred = target.copy()
        pred[[0, 3]] += 100  # Excluded by valid_range despite full coverage.
        pred[1] += 2
        pred[2] += 4
        np.save(out / "prediction.npy", pred)
        np.save(out / "coverage.npy", np.ones(4, dtype=bool))
        manifest.write_text(json.dumps(row), encoding="utf-8")
        report = evaluate.evaluate_cohort(manifest, root / "pred", data_range=2000.)
        self.assertEqual(report["cases"][0]["slice_indices"], [1, 2])
        self.assertAlmostEqual(report["mean"]["mae_hu"], 3)
        np.save(out / "coverage.npy", np.array([True, True, False, True]))
        self.assertAlmostEqual(evaluate.evaluate_cohort(manifest, root / "pred", data_range=2000.)["mean"]["mae_hu"], 2)
        with self.assertRaisesRegex(FileNotFoundError, "ROI mask"):
            evaluate.evaluate_cohort(manifest, root / "pred", mask_dir=root / "missing", data_range=2000.)
        manifest.write_text("\n".join(json.dumps(r) for r in
                            (row, dict(row, pitch=2.4, pitch_key="p2p4"), dict(row, acquisition="ITF"))), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            evaluate.evaluate_cohort(manifest, root / "pred", data_range=2000.)
        report = evaluate.evaluate_cohort(manifest, root / "pred", pitch=3.2, acquisition="RDC", data_range=2000.)
        self.assertEqual(report["num_cases"], 1)

    def test_metric_parameters_and_nonfinite_roi_targets(self):
        vol = np.zeros((1, 32, 32), np.float32)
        for window, value_range in ((1, 2000), (10, 2000), (11, float("nan")), (11, 0)):
            with self.assertRaises(ValueError):
                evaluate.evaluate_volume(vol, vol, window_size=window, data_range=value_range)
        mask = np.zeros((32, 32), bool)
        mask[5:27, 5:27] = True
        target = vol.copy()
        target[0, 0, 0] = np.nan
        self.assertEqual(evaluate.evaluate_volume(vol, target, mask=mask, data_range=2000.)["ssim"], 1.0)
        target[0, 16, 16] = np.nan
        with self.assertRaisesRegex(ValueError, "target"):
            evaluate.evaluate_volume(vol, target, mask=mask, data_range=2000.)

    @unittest.skipUnless(os.environ.get("HPCT_TEST_CTORCH") == "1", "Set HPCT_TEST_CTORCH=1 for real CUDA FBP")
    def test_real_ctorch_dual_domain_forward_backward(self):
        root, _, _ = self.fixture()
        path = root / "geometry.npz"
        np.savez(path, g2d_meta=dict(nx=32, ny=32, dx=1., dy=1., nu=32, nView=32, du=2.),
                 g2d_viewAngles=np.linspace(0, 2*np.pi, 32, endpoint=False),
                 g2d_uOfst=np.array([0.]), g2d_SAD=np.array([500.]), g2d_SDD=np.array([1000.]))
        fbp = build_fbp(path, torch.device("cuda:0"))
        from highpitch.dual_domain import joint_forward, dual_domain_loss
        sino, image = UNetPrimitive(5, 5, 2).cuda(), UNetPrimitive(5, 5, 2).cuda()
        x = torch.rand(1, 5, 32, 32, device="cuda")
        batch = dict(sino_input=x, sino_target=torch.zeros_like(x),
                     image_input=torch.zeros_like(x), image_target=torch.zeros_like(x), pair_id=["case::3.2"])
        result = joint_forward(sino, image, batch, fbp_for_pair=lambda _: fbp, device=torch.device("cuda:0"))
        loss, _ = dual_domain_loss(result, SimpleNamespace(sino_weight=0., sino_grad_weight=0., image_weight=1.))
        loss.backward()
        for model in (sino, image):
            gradient = model.out_conv.weight.grad
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(float(gradient.abs().sum()), 0.)


if __name__ == "__main__":
    unittest.main()
