# Cortical BOLD and fourth-ventricle signals in an acquired resting-state scan

This example follows one baseline resting-state fMRI run from anatomical masks to measured signals and lag estimates. It uses public OpenNeuro dataset **ds006623 v1.0.0**, participant **sub-02**, **task-rest run-1**. The authors provide the slice-time- and motion-corrected functional series in the participant’s T1-weighted space, anatomical labels, registration transforms, and a motion estimate for every acquired volume. Data are available under CC0. [Dataset](https://doi.org/10.18112/openneuro.ds006623.v1.0.0) · [Dataset paper](https://doi.org/10.1038/s41597-025-06442-2) · [Dataset version and license](https://github.com/OpenNeuroDatasets/ds006623/blob/1.0.0/dataset_description.json)

## Locate the two regions on MRI

![An axial functional image with green cortical voxels, a magnified axial functional slice with orange ventricular voxels, and a sagittal structural image showing the anatomical ventricular outline and the sampled region.](sampling-masks.png)

The green overlay shows cerebral cortex. The orange voxels sample the lower fourth ventricle. On the matched sagittal T1 image, the orange contour follows the full FreeSurfer ventricular label and the fill indicates the portion selected on the coarser functional grid. The native EPI has 21 oblique slices with 6 mm spacing. The authors’ resampled T1-space EPI grid has 44 × 56 × 26 voxels at 3.438 × 3.438 × 6 mm. The frontal, posterior and inferior limits of the grid constrain the tissue sampled.

- **Cortical mask.** The program maps the authors’ FreeSurfer left and right cerebral cortex labels (3 and 42) into each functional voxel with the supplied FreeSurfer-to-T1 image transform. It samples a regular 5 × 5 × 7 grid of subvoxel centers. At least 88 of 175 samples must lie in the cortex and the voxel must be inside the supplied functional brain mask. **6,189 voxels** passed. [Cortical mask NIfTI](cortex-mask.nii.gz)
- **Fourth-ventricle mask.** The same occupancy rule yielded 16 functional voxels for FreeSurfer label 15. After mapping centers back through the authors’ EPI-reference-to-T1 transform, **11 voxels** fell in the lowest four native slice positions (−0.5 ≤ slice coordinate < 3.5). Their average fourth-ventricle occupancy was **79.6%**. The two masks had zero overlap. [Fourth-ventricle mask NIfTI](ventricle-mask.nii.gz) · [Sampling code](geometry.py)
- **Inferior coverage.** All 11 ventricular centers were at native slice coordinates **1.585–2.731**, with slice 0 the lowest. Zero qualifying voxel centers were on slice 0. These signals measure ventricular fMRI intensity. The available spatial coverage and partial-volume mixing limit an interpretation in terms of inflowing CSF. The intensity correlation between the transferred native reference and published T1-space EPI reference was **0.863** within their positive brain support. This checks alignment at the image level. Manual ventricular ground truth was unavailable. [Spatial measurements](summary.json) · [Acquisition-edge CSF methodology, Fultz et al.](https://doi.org/10.1126/science.aax5440)

## Extract the signals and check motion

![Measured cortical and fourth-ventricle traces before and after filtering across the first 120 seconds. The lower panel shows framewise displacement for the whole run, its 0.30 mm threshold, and seven excluded frames.](measured-traces.png)

The functional file contained **770 volumes at TR = 0.8 s**. This analysis discards the first 10 volumes, standardizes each eligible voxel by its own mean and population standard deviation across the remaining 760 frames, and averages within each region. Both masks retained every selected voxel. Denoting voxel intensity by $x_v(t)$ and mask size by $N$, the signal is $s(t)=N^{-1}\sum_v (x_v(t)-\bar{x}_v)/\sigma_v$. Cortical and ventricular amplitudes therefore depend on how coherently their voxels fluctuate.

The repository’s processing code removes a linear trend and applies its zero-phase, second-order 0.01–0.10 Hz Butterworth bandpass to both continuous traces. The authors’ framewise displacement exceeded the example’s 0.30 mm cutoff on seven frames. **753 frames** (602.4 s of retained sampling) were eligible for endpoint pairing. Censored frames remain on the original time grid during filtering and differentiation, so a transient can affect adjacent samples. This analysis used the published preprocessed BOLD series without additional global-signal regression. [Measured traces, original frame numbers, motion and censor flags](traces.csv) · [Core analysis](../../coupling.py)

## Read the lag estimates

![Cortical BOLD and negative-derivative correlation curves against the fourth-ventricle signal over integer-frame lags from minus to plus 9.6 seconds, with the available pair count at every lag below.](lag-and-pairs.png)

The calculation compares cortical signal at frame $i$ with ventricular signal at $i+k$. Both frames must pass the censor rule. Positive lag means the ventricular sample occurs later. The repository evaluates 25 integer-frame offsets inside ±10 s. Open circles mark the minimum BOLD correlation and maximum negative-derivative correlation.

| Quantity | Lag | Pearson r | Usable pairs |
| --- | ---: | ---: | ---: |
| Minimum cortical BOLD correlation | −3.2 s | −0.2342 | 742 |
| Maximum negative BOLD derivative correlation | +0.8 s | +0.2496 | 746 |
| Cortical BOLD correlation nearest +3 s | +3.2 s | +0.0982 | 742 |

In this run the strongest anticorrelation paired an **earlier ventricular** sample with a cortical sample 3.2 s later. At the preselected positive lag nearest +3 s, the correlation was weakly positive. The estimated correlations describe one run with an 11-voxel ventricular region. The peak search, temporal autocorrelation, residual motion and grid resolution all affect interpretation. Inference about physiological direction, volumetric flow or disease would require additional measurements. [All lag values and pair counts](lag-curve.csv) · [Numerical summary](summary.json) · [Method context, Han et al.](https://doi.org/10.1371/journal.pbio.3001233)

For an acquisition intentionally positioned to detect inflow, the companion example applies this lag estimator to published sleep and wake recordings. [Sleep and wake lag curves](../sleep-wake/README.md)

## Reproduce the results

From the repository root, run the following with Python 3.9 or later.

```sh
python3 run_example.py
```

This command downloads and verifies the ten source files, builds both masks on the acquired functional grid, then regenerates all traces, statistics and figures in `run/example/resting-state/`. Open `sampling-masks.png` there for the anatomical overlay. The same command processes the released sleep/wake signals. The first run requires internet access and about 1 GB of disk space for the environment, input files and temporary uncompressed series. Subsequent runs reuse the verified downloads in `.example-cache/`. [Source URLs and hashes](inputs.json) · [Sampling code](geometry.py) · [Reanalysis script](measure.py)

For your own motion-corrected fMRI and aligned T1 MRI, the same entry point can generate anatomical labels and functional sampling masks locally in a single run. [Personal MRI instructions](../../README.md#run-your-own-mri)

The published analysis used NumPy, NiBabel, SciPy and Matplotlib. An independent reconstruction from the source images reproduced both voxel masks, the 760 frame-level traces and flags, and both correlation curves and counts at all 25 lags.

Huang and colleagues released the original data and the authors’ fMRIPrep and FreeSurfer derivatives. Fardin Sk Mehr’s example selects the anatomical samples, applies this repository’s lag estimator and visualizes the results. The dataset authors request acknowledgement of three associated studies. [Huang et al., 2018](https://doi.org/10.1038/s41598-018-31436-z) · [Huang et al., Cell Reports, 2021](https://doi.org/10.1016/j.celrep.2021.109081) · [Huang et al., NeuroImage, 2021](https://doi.org/10.1016/j.neuroimage.2021.118042) · [Esteban et al., fMRIPrep](https://doi.org/10.1038/s41592-018-0235-4)
