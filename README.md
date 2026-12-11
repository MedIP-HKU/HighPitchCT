# Efficient Dual-Domain Deep Learning Framework for High-Pitch CT Reconstruction

Official PyTorch implementation of **"Efficient Dual-Domain Deep Learning Framework for High-Pitch CT Reconstruction"**.

## Method Overview

High-pitch helical CT reduces radiation exposure and scan duration, but sparse longitudinal sampling introduces severe helical artifacts on single-source scanners. This repository implements an efficient dual-domain reconstruction framework:

1. **Helical Sinogram Preprocessing (`highpitch/rebin.py`)**: Single-slice rebinning (SSRB) converts helical cone-beam projections into 2D fan-beam sinograms, followed by detector-row boundary extrapolation (Hayes et al., 2021) and short-scan redundancy weighting (Wesarg et al., 2002).
2. **Separate Domain Pretraining (Stages A & B)**: Two 5-slice residual 2D U-Nets—**SinoNet** in the projection domain and **ImageNet** in the image domain (`highpitch/unet.py`)—are pretrained independently using $\ell_1 + 0.3\,\ell_\nabla$ gradient-difference loss.
3. **Joint Dual-Domain Fine-Tuning (Stage C, `highpitch/dual_domain.py`)**: SinoNet and ImageNet are coupled through a differentiable 2D fan-beam filtered back-projection (FBP) layer (`highpitch/fbp.py`, powered by `CTorch`), reconstructing the restored central sinogram slice to replace the center slice of the 5-slice image input stack before ImageNet refinement.

Both U-Nets take five consecutive slices as input and predict five residual output channels internally (preserving compatibility with saved checkpoints and multi-channel training supervision). Stages A and B supervise all five channels; Stage C supervises all five sinogram channels and, by default, the central image channel. Cross-domain differentiable FBP bridging in Stage C and final volume inference (`infer.py`) read out **only the central slice** per 5-slice window with no overlap averaging across adjacent windows, matching the manuscript's 5-input / 1-channel central-slice readout presentation (Section 2.3 and Figures 2–3).

## Repository Structure

```text
HighPitchCT/
├── README.md               # Method overview, data format, usage commands, and BibTeX
├── LICENSE                 # MIT License
├── requirements.txt        # Python & PyTorch dependencies (+ CuPy / CTorch notes)
├── pyproject.toml          # Editable package setup
├── configs/                # Stage A / B / C hyperparameter configs (RDC & ITF)
├── highpitch/              # Core method modules:
│   ├── unet.py             #   5-slice residual 2D U-Net (SinoNet & ImageNet)
│   ├── dual_domain.py      #   Stage C dual-domain forward pass, Eqs. (1)-(3) losses, Reconstructor
│   ├── fbp.py              #   CTorch differentiable 2D fan-beam FBP & HU conversion
│   ├── rebin.py            #   GPU helical SSRB rebinning + Wesarg short-scan weighting
│   └── dataset.py          #   JSONL manifest loader & Stage A / B / C / volume inference Datasets
├── train.py                # Staged training & ablation fine-tuning entry point
├── infer.py                # Target-free full-volume reconstruction inference
├── prepare.py              # Projection reading -> SSRB -> weighting -> FBP -> forward projection
├── evaluate.py             # Manuscript RDC/ITF metrics and patient-paired tests
├── docs/                   # Preparation contract and unified evaluation protocol
├── tools/                  # Synthetic CUDA preparation example
└── tests/                  # Unit and end-to-end smoke tests
```

## Requirements & Installation

- Python >= 3.10
- PyTorch >= 2.0, NumPy >= 1.23
- **CuPy** (`cupy-cuda11x` or `cupy-cuda12x`): required only when running GPU helical SSRB rebinning (`highpitch/rebin.py`).
- **[CTorch](https://github.com/JHU-AIAI-Shared/AIAI-CTorch-Public)** (Jiang et al., 2025): required for Stage C and Stage A + FBP inference (`CTorch.reconstructor.fbpreconstructor.FBPReconstructor`). The GPU smoke test uses Python 3.10, PyTorch 2.0.1+cu117, CuPy 10.6.0, CUDA 11.7, and an RTX 3070 Ti Laptop GPU.

```bash
pip install -r requirements.txt
pip install -e .
```

For the tested CUDA 11 environment, install the matching PyTorch/CuPy builds first, then CTorch (requires CUDA Toolkit and a C++ compiler; see its installation guide):

```bash
pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu117
pip install cupy-cuda11x==10.6.0 "numpy<2"
pip install git+https://github.com/JHU-AIAI-Shared/AIAI-CTorch-Public.git@main
```

## Data Format

`train.py`, `infer.py`, and `evaluate.py` consume UTF-8 `.jsonl` manifests (one JSON record per scan). Image volumes use `[Z, Y, X]` layout in raw Hounsfield Units (`HU`, normalized internally by `1000.0` with $\mu_{\text{water}} = 0.0192\text{ mm}^{-1}$); sinogram volumes use `[Z, View, U]` (or `[View, U, Z]`) in line-integral units.

```json
{
  "case": "case_001",
  "split": "train",
  "pitch": 3.2,
  "reprojected_sinogram_zmajor_npy": "/data/case_001/sino_input.npy",
  "gt06_sinogram_zmajor_npy": "/data/case_001/sino_target.npy",
  "input_hu_npy": "/data/case_001/image_input_hu.npy",
  "target_hu_npy": "/data/case_001/image_target_hu.npy",
  "geometry_bundle": "/data/geometry/case_001.npz",
  "mask_npy": "/data/case_001/roi_mask.npy",
  "valid_range": {"start_inclusive": 8, "stop_exclusive": 392}
}
```

- **Target fields** (`gt06_sinogram_zmajor_npy`, `target_hu_npy`) are only required for training/evaluation and are omitted during target-free `infer.py`.
- **Stage C Geometry Bundle (`.npz`)**: stores 2D fan-beam parameters for `CTorch`: `g2d_meta` (JSON/dict with `nx, ny, dx, dy, nu, nView, du`), `g2d_viewAngles` (`[nView]` rad), `g2d_uOfst` (mm), `g2d_SAD` (mm), and `g2d_SDD` (mm).
- Sinogram fields containing `zmajor` use `[Z, View, U]`; `reprojected_sinogram_npy` and `gt06_sinogram` use `[View, U, Z]`. Generic aliases require explicit `"sino_layout": "zmajor"` or `"view_u_z"`. Stage A and volume inference use 3D volumes; Stage C also supports pre-stacked `ms5_*` caches `[N, 5, View, U]` with optional `ms5_z_indices_npy`.
- Geometry selection uses the explicit bundle, then the configured template, then the manifest bundle. Each inference/evaluation output directory holds one pitch and acquisition per case.

## Usage

### 1. Helical Projection Preprocessing

Read calibrated flat-detector helical projections, rebin/extrapolate, apply short-scan weighting, reconstruct the initial HU image, and forward project its unchanged attenuation values into the network sinogram input:

```bash
python prepare.py --config configs/prepare_example.json
# Small self-contained synthetic CUDA example:
python tools/run_preparation_demo.py --out-dir runs/preparation_demo
```

The configuration template uses illustrative synthetic dimensions; replace them with the actual calibrated geometry. The nested `rebin.pitch` is table travel in **mm per rotation**; the top-level/training `pitch` is dimensionless scanner pitch. Input/reference physical z and fan geometry must match. An optional reference block produces training targets; omitting it produces a target-free inference manifest. See [preparation instructions](docs/preparation.md) for supported formats, acquisition-import boundaries, geometry checks and output receipts. Individual rebin/weight commands remain available through `python -m highpitch.rebin`.

### 2. Training (Stages A, B, and C)

The RDC/ITF pitch 3.2 templates in `configs/` use `AdamW`, `batch_size=4`, `100` epochs, `3`-epoch linear warm-up + cosine annealing to $10^{-6}$, base LR $10^{-4}$ for Stages A/B and $10^{-5}$ for Stage C. Scheduling uses PyTorch `LinearLR`, `CosineAnnealingLR` and `SequentialLR`. To use pitch 2.4 or 4.8, update `pitch`, manifest paths, A/B initialization checkpoint paths, and output directories together.

```bash
export HPCT_DATA_ROOT=/path/to/data
export HPCT_RUN_ROOT=/path/to/runs

# Optional preflight verification (checks file paths and patient-level split separation)
python train.py --config configs/rdc_p3p2_stageA.json --check-only

# Stage A (SinoNet) -> Stage B (ImageNet) -> Stage C (Joint fine-tuning)
python train.py --config configs/rdc_p3p2_stageA.json
python train.py --config configs/rdc_p3p2_stageB.json
python train.py --config configs/rdc_p3p2_stageC.json
```

In PowerShell, set the roots with `$env:HPCT_DATA_ROOT='D:/data'` and `$env:HPCT_RUN_ROOT='D:/runs'`.

| Ablation | Training / inference |
| --- | --- |
| R1: image only | Stage B checkpoint, ordinary inference |
| R2: sinogram + FBP | Stage A checkpoint, inference with `--fbp` |
| R3: separately pretrained cascade | `--sino-checkpoint A.pt --image-checkpoint B.pt`; no Stage C fine-tuning |
| R4: adapt SinoNet | Stage C with `"freeze_image": true` |
| R5: adapt ImageNet | Stage C with `"freeze_sino": true` |
| Full method | Stage C with both branches trainable |

Stages A/B select `best.pt` by validation `l1_all`; Stage C defaults to central-image MAE in HU. The Stage C `final_center_global_ssim_monitor` log value uses whole-slice global SSIM on up to the first `val_ssim_max_slices` slices (default 128). Use `evaluate.py` for final local ROI SSIM.

### 3. Volume Reconstruction Inference

Outputs are `<out_dir>/<case>/prediction.npy` and a boolean slice mask `coverage.npy`. Stage A exports line integrals; Stage B/C and Stage A with `--fbp` export HU. Uncovered slices contain NaN.

```bash
python infer.py --config configs/infer_stageC.json
# Or directly via CLI flags:
python infer.py --checkpoint runs/rdc_p3p2_stageC/best.pt --manifest test.jsonl --splits test --out-dir runs/predictions

# R2: Stage A followed by FBP (geometry in the manifest or explicit CLI override)
python infer.py --checkpoint runs/rdc_p3p2_stageA/best.pt --fbp --manifest test.jsonl --out-dir runs/R2

# R3: separately pretrained A+B cascade
python infer.py --sino-checkpoint runs/rdc_p3p2_stageA/best.pt --image-checkpoint runs/rdc_p3p2_stageB/best.pt --manifest test.jsonl --out-dir runs/R3
```

### 4. Quantitative Evaluation

Both RDC and ITF use the same unified patient-level evaluation protocol: body-voxel pooled **MAE (HU)** and **PSNR (dB)** (using each full reference volume's maximum HU as peak), and **local 11×11 SSIM** computed via `scikit-image` (`skimage.metrics.structural_similarity`, `win_size=11`, `gaussian_weights=False`, `use_sample_covariance=False`, `data_range=1.0`, `K1=0.01`, `K2=0.03`) on `(HU+1000)/2000` over windows entirely inside the reference body mask, pooled across retained slices within each patient. Cohort summaries report patient-level **Mean ± SD** (`ddof=1`), and statistical comparisons use two-sided patient-paired t-tests ($\alpha = 0.05$). A fixed boolean reference body mask is required; see [evaluation protocol](docs/evaluation.md) for full details.

```bash
# Cohort evaluation (Table 2 format)
python evaluate.py --manifest test.jsonl --pred-dir runs/predictions --splits test --pitch 3.2 --acquisition RDC --out runs/metrics.json

# Select one experiment from a mixed manifest; require an ROI mask for each case
python evaluate.py --manifest test.jsonl --pred-dir runs/predictions --pitch 3.2 --acquisition RDC --mask-dir masks --out runs/metrics.json

# Single-case evaluation
python evaluate.py --pred runs/predictions/case_001/prediction.npy --target gt_hu.npy --mask roi_mask.npy --protocol RDC

# Two-sided patient-paired t-tests against a report on the same reference/support:
python evaluate.py --manifest test.jsonl --pred-dir runs/predictions --pitch 3.2 --acquisition RDC --compare InputFBP=runs/input_metrics.json --out runs/paired_metrics.json
```

Evaluation uses the intersection of predicted coverage and the manifest's half-open `valid_range`. A boolean reference body mask is required (from `mask_npy` in the manifest, `--mask-dir` with `<case>.npy` overriding manifest masks, or `--mask` for single-case evaluation). Cohort SD uses `ddof=1` for multiple patients. Comparisons should use the same cases, masks, and evaluated slice indices (recorded in the report).

### 5. Running Tests

```bash
python -m unittest discover -s tests -v
```

To include real CTorch forward/backward validation in a CUDA environment, set `HPCT_TEST_CTORCH=1` (PowerShell: `$env:HPCT_TEST_CTORCH='1'`) before running the tests. Default tests cover Windows worker spawning, Stage B training/resume, Stage C frozen weights and BatchNorm buffers, R2/R3 inference, and evaluation selection.

## Citation

```bibtex
@article{zeng2026highpitch,
  title   = {Efficient Dual-Domain Deep Learning Framework for High-Pitch CT Reconstruction},
  author  = {Zeng, Ziyi and Lee, Hoyeon},
  journal = {Medical Image Analysis},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
