"""Independent numerical checks for manuscript metric definitions and pairing."""
import copy
import unittest

import numpy as np
from scipy.ndimage import binary_erosion, uniform_filter
from scipy.stats import ttest_rel

import evaluate


class MetricProtocolTests(unittest.TestCase):
    def test_local_ssim_matches_population_moments_on_normalized_attenuation(self):
        rng=np.random.default_rng(42)
        a=rng.normal(0,300,(32,40));b=a+rng.normal(0,40,a.shape)
        m=np.zeros(a.shape,bool);m[2:30,3:37]=True
        x,y=(a+1000)/2000,(b+1000)/2000
        ux,uy=uniform_filter(x,11),uniform_filter(y,11)
        vx=np.maximum(uniform_filter(x*x,11)-ux*ux,0)
        vy=np.maximum(uniform_filter(y*y,11)-uy*uy,0)
        cov=uniform_filter(x*y,11)-ux*uy
        reference=((2*ux*uy+.01**2)*(2*cov+.03**2))/((ux*ux+uy*uy+.01**2)*(vx+vy+.03**2))
        centers=binary_erosion(m,structure=np.ones((11,11)),border_value=0)
        score,count=evaluate.local_masked_ssim_2d(a,b,m)
        self.assertEqual(count,int(centers.sum()))
        self.assertAlmostEqual(score/count,float(reference[centers].mean()),places=12)

    def test_reference_peak_scope_and_unified_patient_aggregation(self):
        target = np.full((3, 32, 32), 100., dtype=np.float64)
        target[2, 0, 0] = 4000  # Outside both selected slices and body mask.
        pred = target.copy()
        pred[0] += 2
        pred[1] += 6
        mask = np.zeros(target.shape, bool)
        mask[0] = True
        mask[1, 8:24, 8:24] = True
        rdc = evaluate.evaluate_volume(pred, target, mask=mask, slice_indices=[0, 1], protocol="RDC")
        itf = evaluate.evaluate_volume(pred, target, mask=mask, slice_indices=[0, 1], protocol="ITF")
        expected_mae = (2 * 1024 + 6 * 256) / 1280
        expected_rmse = np.sqrt((4 * 1024 + 36 * 256) / 1280)
        expected_psnr = 20 * np.log10(4000 / expected_rmse)
        # Constant local windows have zero variance. Pool all valid centers on both routes.
        scores = [(2 * .550 * .551 + .01**2) / (.550**2 + .551**2 + .01**2),
                  (2 * .550 * .553 + .01**2) / (.550**2 + .553**2 + .01**2)]
        counts = [22**2, 6**2]
        expected_ssim = np.average(scores, weights=counts)
        for result in (rdc, itf):
            self.assertEqual(result["psnr_peak_hu"], 4000)
            self.assertEqual(result["mae_psnr_patient_aggregation"], "voxel_pooled")
            self.assertAlmostEqual(result["mae_hu"], expected_mae)
            self.assertAlmostEqual(result["rmse_hu"], expected_rmse)
            self.assertAlmostEqual(result["psnr_db"], expected_psnr)
            self.assertAlmostEqual(result["ssim"], expected_ssim, delta=3e-12)
            self.assertEqual(result["ssim_centers"], sum(counts))
        self.assertEqual(rdc["ssim_protocol"], itf["ssim_protocol"])
        bad = pred.copy()
        bad[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Nonfinite prediction"):
            evaluate.evaluate_volume(bad, target, mask=mask, slice_indices=[0, 1])

    def test_same_local_ssim_for_both_routes_on_textured_volume(self):
        rng=np.random.default_rng(47)
        target=rng.normal(100,200,(3,32,40))
        pred=target+rng.normal(0,30,target.shape)
        mask=np.zeros(target.shape,bool)
        mask[0,1:30,2:38]=True
        mask[1,7:24,8:32]=True
        mask[2,3:29,4:36]=True
        rdc=evaluate.evaluate_volume(pred,target,mask=mask,protocol="RDC")
        itf=evaluate.evaluate_volume(pred,target,mask=mask,protocol="ITF")
        expected=[]
        for a,b,m in zip(pred,target,mask):
            x,y=(a+1000)/2000,(b+1000)/2000
            ux,uy=uniform_filter(x,11),uniform_filter(y,11)
            vx=np.maximum(uniform_filter(x*x,11)-ux*ux,0)
            vy=np.maximum(uniform_filter(y*y,11)-uy*uy,0)
            cov=uniform_filter(x*y,11)-ux*uy
            score=((2*ux*uy+.01**2)*(2*cov+.03**2))/((ux*ux+uy*uy+.01**2)*(vx+vy+.03**2))
            centers=binary_erosion(m,structure=np.ones((11,11)),border_value=0)
            expected.extend(score[centers].tolist())
        self.assertEqual(rdc["mae_hu"],itf["mae_hu"])
        self.assertEqual(rdc["psnr_db"],itf["psnr_db"])
        self.assertEqual(rdc["mae_psnr_patient_aggregation"],"voxel_pooled")
        self.assertEqual(itf["mae_psnr_patient_aggregation"],"voxel_pooled")
        self.assertEqual(rdc["ssim"],itf["ssim"])
        self.assertAlmostEqual(itf["ssim"],float(np.mean(expected)),places=12)
        self.assertEqual(itf["ssim_definition"],"local_11x11")
        self.assertEqual(itf["ssim_centers"],len(expected))

    def test_no_prediction_clipping(self):
        target=np.full((1,16,16),100.)
        pred=np.full_like(target,-1500.)
        result=evaluate.evaluate_volume(pred,target,mask=np.ones(target.shape,bool))
        self.assertEqual(result["mae_hu"],1600.)

    def test_paired_tests_use_unrounded_patients_and_reject_support_changes(self):
        ours,baseline={"cases":[]},{"cases":[]}
        target=np.full((1,16,16),500.)
        mask=np.ones(target.shape,bool)
        for i,(a,b) in enumerate([(1.,3.),(2.,5.),(3.,4.)]):
            shared=dict(case=str(i),pitch=3.2,acquisition="RDC",ssim_window_size=11,
                        reference_path=f"/data/{i}/target.npy",mask_path=f"/data/{i}/mask.npy",slice_indices=[0])
            ours["cases"].append(dict(shared,**evaluate.evaluate_volume(target+a,target,mask=mask)))
            baseline["cases"].append(dict(shared,**evaluate.evaluate_volume(target+b,target,mask=mask)))
        report=evaluate.paired_tests(ours,baseline)
        expected=ttest_rel([1.,2.,3.],[3.,5.,4.])
        self.assertAlmostEqual(report["metrics"]["mae_hu"]["p"],expected.pvalue)
        self.assertEqual(report["metrics"]["mae_hu"]["n"],3)
        bad=copy.deepcopy(baseline);bad["cases"][0]["mask_path"]="other_mask.npy"
        with self.assertRaisesRegex(ValueError,"mask_path"):
            evaluate.paired_tests(ours,bad)
        changed_slices=copy.deepcopy(baseline);changed_slices["cases"][0]["slice_indices"]=[1]
        with self.assertRaisesRegex(ValueError,"slice_indices"):
            evaluate.paired_tests(ours,changed_slices)
        old=copy.deepcopy(baseline)
        old["cases"][0].update(protocol_version="legacy-v1",ssim_definition="global_bbox8")
        with self.assertRaisesRegex(ValueError,"protocol_version"):
            evaluate.paired_tests(ours,old)
        agg=copy.deepcopy(baseline)
        agg["cases"][0]["mae_psnr_patient_aggregation"]="equal_slice_mean"
        with self.assertRaisesRegex(ValueError,"mae_psnr_patient_aggregation"):
            evaluate.paired_tests(ours,agg)


if __name__=="__main__":
    unittest.main()
