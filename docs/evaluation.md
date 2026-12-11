# Unified Evaluation Protocol

`evaluate.py` evaluates both RDC and ITF reconstructions under one shared protocol
(`unified-20261210-v3`). Cohort summaries report patient-level **Mean ± SD**
(`ddof=1` for multi-patient cohorts), and statistical comparisons use two-sided
patient-paired t-tests ($\alpha = 0.05$).

| Metric / Setting | Unified Definition (RDC & ITF) |
| --- | --- |
| MAE (HU) | Body-voxel pooled absolute error within each patient |
| RMSE (HU) | Body-voxel pooled root-mean-square error within each patient (audit field) |
| PSNR (dB) | $20 \log_{10}(\text{peak} / \text{RMSE})$ from patient body-voxel pooled RMSE |
| PSNR peak | Maximum HU of each patient's actual full reference CT volume (before mask or z selection) |
| SSIM input | `(HU + 1000) / 2000`, `L = 1.0` |
| SSIM region | `11×11` uniform sliding windows lying entirely inside the reference body mask and image |
| SSIM moments | Population variance/covariance (`K1 = 0.01`, `K2 = 0.03`) |
| SSIM implementation | `skimage.metrics.structural_similarity` (`win_size=11`, `gaussian_weights=False`, `use_sample_covariance=False`, `data_range=1.0`, `K1=0.01`, `K2=0.03`) |
| SSIM patient reduction | Equal average over all valid window centers pooled across retained slices |
| Cohort reduction | Equal-weight patient mean and sample SD (`ddof = 1`) |
| Statistical test | Two-sided patient-paired t-test on unrounded per-patient metrics ($\alpha = 0.05$) |

## Input & Pairing Requirements

- **Physical HU**: Inputs and targets are evaluated directly in physical HU with no prediction clipping or intensity masking.
- **Reference Body Mask**: A boolean reference-derived body mask is required (from `mask_npy` in the manifest, `--mask-dir/<case>.npy`, or `--mask` for single-volume CLI evaluation).
- **Slice Support**: Cohort evaluation uses the intersection of `valid_range` and `coverage.npy`. Missing or nonfinite values inside the selected support raise an error.
- **Support Signature**: Each evaluated patient records a `support_signature` binding the exact reference slices, body mask, and retained z indices. `--compare` requires matching patient IDs, acquisition, pitch, `support_signature`, `protocol_version`, `mae_psnr_patient_aggregation`, full SSIM protocol, and PSNR peak.
- **PSNR Peak Override**: The optional `--data-range` flag is intended only for explicit sensitivity checks or synthetic fixtures and is recorded in the output report. It does not alter SSIM normalization or constants.
- **Training-Time Monitor**: The Stage C validation `final_center_global_ssim_monitor` logged by `train.py` is a training monitoring quantity only and is not a substitute for final local masked evaluation.

## Usage Examples

```bash
# Cohort evaluation
python evaluate.py --manifest test.jsonl --pred-dir runs/predictions --splits test --pitch 3.2 --acquisition RDC --out runs/ours_metrics.json

# Cohort evaluation with two-sided patient-paired t-tests
python evaluate.py --manifest test.jsonl --pred-dir runs/predictions --splits test --pitch 3.2 --acquisition RDC --compare InputFBP=runs/input_metrics.json --out runs/ours_with_tests.json

# Single-case evaluation
python evaluate.py --pred prediction.npy --target reference.npy --mask body.npy --out single_case.json
```
