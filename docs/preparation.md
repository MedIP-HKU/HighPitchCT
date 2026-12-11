# Data preparation

Run `python prepare.py --config configs/prepare_example.json` in a CUDA environment
with CuPy and CTorch installed. Config paths are relative to the config file;
environment variables are expanded. Use a fresh output directory for each run.

The input is **calibrated flat-detector helical line integrals**, with geometry
and view order supplied by the acquisition adapter. Supported files are `.npy`,
`.npz` with an explicit `key`, and raw binary with explicit `dtype`, `shape`,
`offset_bytes` and axis `layout`. Counts, curved-detector vendor projections,
and reconstructed DICOM CT slices are not interchangeable with this input.
Vendor calibration, curved-to-flat detector remapping and generation of ITF
helical measurements must be performed by the acquisition-specific importer.
No patient or scanner-specific DICOM private-tag decoder is bundled.

The processing chain is:

1. Read and validate line integrals and physical geometry.
2. SSRB, with the requested detector-boundary extrapolation policy.
3. Select short-scan angular support and apply Wesarg redundancy weighting.
4. CTorch voxel FBP, producing attenuation in mm^-1.
5. Convert the initial reconstruction to HU for the image branch, and forward
   project the **original attenuation array** for the sinogram branch. This
   step performs no intensity clipping, air replacement or spatial masking.

`projection_algorithm` must explicitly select `DD`, `SF` or `voxel`. It is
recorded in the receipt and must match the data used to train a checkpoint.
FBP and forward projection share the supplied fan-beam geometry bundle.
There is no automatic image flip, rotation, resampling or registration.
`flip_sinogram_u` is an explicit detector-coordinate adapter if the source
conversion requires it; determine it from acquisition geometry, never target error.

The migrated SSRB kernel supports constant table feed, uniformly sampled full
rotations, and a centered flat detector/image. Nonzero detector or image offsets
are rejected. `rebin.pitch` is **table travel in mm per rotation**; the top-level
`pitch` is dimensionless scanner pitch. Source z positions are physical mm;
the output starts at the first source z (or explicit `output_z0_mm`) and uses
`dv_rebinned` spacing. An explicit common output origin lets input/reference
scans with different trajectory starts reconstruct the same physical planes. Both
absolute z and geometry consistency are checked. Do not discard trajectory origins.

Each scan writes `rebinned_sinogram.npy`, `weighted_sinogram.npy` in `[view,u,z]`,
`input_hu.npy` in `[z,y,x]`, `input_reprojection.npy` in `[z,view,u]`, physical
`z_positions_mm.npy`, geometric `has_data.npy`, and a train/infer-compatible
`manifest.jsonl`. `preparation.json` marks successful completion and records
the config, input paths, projection algorithm and geometry, without scanning
input or output files for content hashes. A failed run has
no completion receipt; choose a fresh output directory before retrying.

An optional `reference` block processes low-pitch measurements using the same
image grid. Its own boundary and weighting policies are explicit; the template
uses measured/OOB-zero SSRB and unweighted FBP. Its reconstructed image and
measured fan sinogram become training targets. Input/reference physical z must
agree exactly within 1e-6 mm. Without this block the manifest has no target fields.
`valid_range` is required and must be fixed from geometric support, not metrics.
The same retained slices and reference-derived body mask are used for evaluation.

Concatenate the per-case manifest lines into training/validation/test manifests;
keep patient splits independent. Training consumes these arrays unchanged.

## Synthetic CUDA example

`python tools/run_preparation_demo.py --out-dir runs/preparation_demo`
creates a small asymmetric synthetic cylinder, prepares inputs and reference,
and writes an evaluation report for the initial FBP. It validates code plumbing
with real CUDA operators. It does not establish patient-data equivalence or
reproduce manuscript tables.
