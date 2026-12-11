"""Input-contract and real CUDA preprocessing checks."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch

import prepare
from highpitch.fbp import build_fbp, build_projector
from highpitch.dataset import SinoPair5SliceDataset, ImagePairDataset, JointJsonl5SliceDataset, pair_sino_image_records


class PreparationTests(unittest.TestCase):
    def test_explicit_binary_layout_and_byte_count(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = np.arange(24, dtype="<f4").reshape(2, 3, 4)
            path = root / "projection.raw"
            data.tofile(path)
            spec = dict(path=path.name, format="raw", dtype="<f4", shape=[2,3,4],
                        units="line_integral", layout="v_u_view")
            actual = prepare.read_projection(spec, root)
            np.testing.assert_array_equal(actual, data.transpose(2,0,1))
            del actual
            with self.assertRaisesRegex(ValueError, "byte length"):
                prepare.read_projection(dict(spec, shape=[2,3,5]), root)
            with self.assertRaisesRegex(ValueError, "units"):
                prepare.read_projection(dict(spec, units="counts"), root)

    def fixture(self, root):
        n = 32
        bundle = root / "geometry.npz"
        angles = np.arange(n, dtype=np.float32) * (2*np.pi/n)
        meta = dict(nx=32, ny=32, dx=1., dy=1., nu=48, nView=n, du=2.)
        arrays = dict(g2d_viewAngles=angles, g2d_uOfst=np.array([0.]),
                      g2d_SAD=np.array([500.]), g2d_SDD=np.array([1000.]))
        np.savez(bundle, g2d_meta=json.dumps(meta), **arrays)
        z = 10 + np.arange(64, dtype=np.float32)*.25
        geom = dict(rotview=n, nu=48, nv=8, nz_rebinned=8, dsd=1000.,dso=500.,
                    du=2.,dv=2.,dv_rebinned=1.,pitch=8.,z_positions=z.tolist())
        u = np.arange(48, dtype=np.float32)-23.5
        data = np.broadcast_to(np.maximum(0, 1-u*u/400)[None,None,:], (64,8,48)).copy()
        data *= (1 + .1*np.sin(np.arange(64)*2*np.pi/n))[:,None,None]
        return bundle, meta, arrays, geom, data

    def test_geometry_preserves_absolute_z_and_rejects_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, meta, arrays, geom, data = self.fixture(root)
            _, z, _ = prepare.rebin_geometry(geom, root, data, meta, arrays)
            np.testing.assert_array_equal(z, np.arange(10,18))
            _, explicit_z, _ = prepare.rebin_geometry(dict(geom,output_z0_mm=11.),root,data,meta,arrays)
            np.testing.assert_array_equal(explicit_z,np.arange(11,19))
            with self.assertRaisesRegex(ValueError, "constant table feed"):
                prepare.rebin_geometry(dict(geom, pitch=9.), root, data, meta, arrays)
            with self.assertRaisesRegex(ValueError, "distances"):
                prepare.rebin_geometry(geom, root, data, meta, dict(arrays,g2d_SAD=np.array([501.])))

    @unittest.skipUnless(os.environ.get("HPCT_TEST_CTORCH") == "1", "Set HPCT_TEST_CTORCH=1 for CUDA preprocessing")
    def test_complete_gpu_pipeline_and_direct_operator_parity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bundle, _, _, geom, data = self.fixture(root)
            np.save(root / "projections.npy", data)
            scan = dict(projections=dict(path="projections.npy", units="line_integral",layout="view_v_u"),
                        rebin=geom,boundary_extrapolation=True,short_scan_weighting=True,wesarg_q=.1)
            cfg = dict(case="synthetic", split="test", acquisition="RDC",pitch=3.2,
                       out_dir="prepared", geometry_bundle=bundle.name,projection_algorithm="DD",
                       mu_water=.0192,batch_size=2,device="cuda:0",input=scan,
                       reference=dict(scan, boundary_extrapolation=False,short_scan_weighting=False),
                       valid_range=dict(start_inclusive=1,stop_exclusive=7))
            config = root / "prepare.json"
            config.write_text(json.dumps(cfg))
            record = prepare.prepare(config)
            out = root / "prepared/synthetic"
            receipt = json.loads((out / "preparation.json").read_text())
            self.assertTrue(receipt["complete"])
            weighted = np.load(out / "weighted_sinogram.npy")
            x = torch.from_numpy(weighted[:,:,2].copy())[None,None].cuda()
            fbp, projector = build_fbp(bundle, torch.device("cuda:0")), build_projector(bundle, torch.device("cuda:0"), "DD")
            with torch.inference_mode():
                mu = fbp(x)
                expected_hu = ((mu / .0192-1)*1000)[0,0].cpu().numpy()
                expected_sino = projector(mu)[0,0].cpu().numpy()
            np.testing.assert_allclose(np.load(record["input_hu_npy"])[2],expected_hu,atol=1e-3,rtol=1e-6)
            np.testing.assert_allclose(np.load(record["reprojected_sinogram_zmajor_npy"])[2],expected_sino,atol=1e-6,rtol=1e-6)
            np.testing.assert_array_equal(np.load(record["z_positions_mm_npy"]),np.arange(10,18))
            self.assertEqual(np.load(record["gt06_sinogram_zmajor_npy"]).shape,(8,32,48))
            for dataset in (SinoPair5SliceDataset([record]),ImagePairDataset([record]),
                            JointJsonl5SliceDataset(pair_sino_image_records([record],[record]))):
                self.assertEqual(len(dataset),6)
                self.assertTrue(all(torch.isfinite(value).all() for value in dataset[0].values() if isinstance(value,torch.Tensor)))
            del dataset
            # Absolute-z translation preserves samples when source and reconstruction grid move together.
            shifted=dict(geom,z_positions=(np.array(geom["z_positions"])+100).tolist(),output_z0_mm=110.)
            shifted_sino=prepare.rebin_v7_hayes(SimpleNamespace(**shifted),data,use_cos_tau=True,use_boundary_clamp=True)
            np.testing.assert_array_equal(shifted_sino,np.load(out/"rebinned_sinogram.npy"))
            # An inference manifest has no targets and refuses output reuse.
            cfg.pop("reference");cfg["out_dir"]="inference"
            config.write_text(json.dumps(cfg))
            inference = prepare.prepare(config)
            self.assertNotIn("target_hu_npy",inference)
            self.assertNotIn("gt06_sinogram_zmajor_npy",inference)
            with self.assertRaises(FileExistsError):
                prepare.prepare(config)


if __name__ == "__main__":
    unittest.main()
