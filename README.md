# BOLD–CSF coupling in resting-state fMRI

Compute lagged correlations between the mean gray-matter BOLD signal and a cerebrospinal fluid (CSF) signal from the same fMRI run. The acquired-data examples follow a resting-state scan from anatomical masks to a lag curve and reanalyze published sleep/wake recordings. A synthetic example checks whether the analysis recovers a known delay.

I use this analysis in my glymphatic imaging research to study how the timing and strength of BOLD–CSF coupling relate to amyloid burden and cognition. [Research project and methods guide](https://fardinsamadikh.github.io/assets/research-code/bold-csf/)

## Resting-state MRI from anatomical masks to a lag curve

[![Cortical gray matter and the fourth-ventricle sampling mask overlaid on the acquired resting-state functional MRI.](walkthrough/acquired/sampling-masks.png)](walkthrough/acquired/README.md)

In one public baseline resting-state run, 753 of 760 analyzed frames passed motion screening. The lowest BOLD–CSF correlation was **−0.234 at −3.2 s**. With this repository’s sign convention, the CSF sample precedes the BOLD sample at that lag. At the available lag nearest +3 s, the correlation was **+0.098 at +3.2 s**. This conventional scan sampled the lower fourth ventricle above the acquisition edge. [Masks, time courses, motion and lag results](walkthrough/acquired/README.md) · [Source dataset](https://doi.org/10.18112/openneuro.ds006623.v1.0.0)

## Coupling in published sleep and wake recordings

[![Median measured BOLD–CSF and negative-derivative–CSF lag curves for the released sleep and wake segments.](walkthrough/sleep-wake/sleep-wake-coupling.png)](walkthrough/sleep-wake/README.md)

Fultz and colleagues used an acquisition designed to detect CSF inflow at the fourth ventricle. Applying this repository’s analysis to all 176 sleep and 45 wake segments gave a sleep median BOLD–CSF curve with a minimum of **−0.707 at −3.0 s**. Each segment contributes equally to the curves. [State curves, data and reproduction steps](walkthrough/sleep-wake/README.md) · [Published signals](https://doi.org/10.6084/m9.figshare.9992054.v1)

## Illustrated synthetic workflow

Follow a synthetic 4-D fMRI scan from gray-matter and inferior CSF masks through voxel standardization, filtering, motion censoring and the final lag estimate. [Read the five-step walkthrough](walkthrough/README.md)

[![Synthetic fMRI phantom with a cortical gray-matter shell and an inferior CSF sampling channel shown in sagittal and axial sections.](walkthrough/01-masks.png)](walkthrough/README.md)

## Recovering a known delay

The synthetic CSF trace is an inverted copy of BOLD delayed by five frames. At 0.607 seconds per frame, that gives an expected lag of **+3.035 seconds**. The analysis recovered this lag with **r = −0.99935** across **338 usable frame pairs**. Swapping the input order moved the minimum to **−3.035 seconds**.

![Synthetic BOLD and CSF traces with two shaded censor intervals, followed by lag curves with minima at +3.035 seconds for BOLD then CSF and −3.035 seconds when the inputs are reversed.](figures/synthetic-delay.png)

The upper panel shows an excerpt of the filtered traces. The lower panel uses all 395 frames in the 240-second analysis window, with 351 retained frames available for pairing. Both endpoints must pass the censor mask at each lag. This example checks timing, sign and pair counting in a constructed signal. Physiological interpretation requires measured fMRI signals and assessment of motion and CSF sampling.

The [lag-curve CSV](figures/synthetic-lag-curve.csv) contains the correlation and pair count at every tested lag for both input orders. To regenerate the figure and CSV from the repository root, run:

```sh
python -m pip install -r requirements.txt "matplotlib>=3.7,<4"
python plot_synthetic_delay.py
```

## Run the example

Use Python 3.9 or later. Run these commands from this directory.

```sh
python -m pip install -r requirements.txt
python -m unittest -v test_coupling
python test_coupling.py --write-example synthetic.csv
python coupling.py --traces synthetic.csv --tr-seconds 0.607 --window-seconds 240 --out example
```

After dependency installation the example and tests run offline. The example generates an inverted CSF signal five frames after BOLD. In `example/summary.json`, the BOLD minimum occurs at **+3.035 seconds**. The optional 240-second window retains the first 395 frames at this TR. `curve.csv` contains each signed lag, Pearson correlation and count of usable frame pairs for both signal comparisons.

## Use your own input

Give the program one unfiltered value per frame in a CSV with the header `bold,csf,good_frame`. Use 1 for a retained frame and 0 for a censored frame. All rows must be present in their original, regular time order. Alternatively, supply a 4-D NIfTI and two nonoverlapping, binary masks aligned to the same voxel grid.

```sh
python coupling.py --fmri bold.nii.gz --gm-mask cortical_gray_matter.nii.gz \
    --csf-mask inferior_csf.nii.gz --good-frames keep.txt \
    --tr-seconds 0.607 --out run_results
```

For the NIfTI example, supply a motion-corrected run after initial-volume removal and a headerless `keep.txt` containing one 0 or 1 for every volume. Specify TR in seconds. The program checks it against the header when the NIfTI declares supported time units. Inspect registration, gray-matter coverage, the CSF mask and the inferior acquisition boundary separately. The sampled CSF region changes the physiological interpretation of the curve.

## Signal processing

1. Within each mask, standardize each voxel’s time course using its full-run mean and population standard deviation. Exclude voxels with nonfinite samples or a standard deviation at or below 1e-8. Average the standardized traces across surviving voxels. The optional analysis window truncates these ROI traces after voxel standardization.
2. Linearly detrend each complete ROI trace, then apply a second-order Butterworth bandpass from 0.01 to 0.10 Hz in both directions. Filtering requires finite samples. Censored frames stay in place during filtering, so a motion artifact can influence neighboring filtered samples.
3. At lag `k` frames, compare `BOLD[i]` with `CSF[i + k]`. A positive lag means CSF follows BOLD. Keep each pair only if both original endpoints pass the supplied censor mask. Dropping frames before pairing changes their physical time separation.
4. Repeat with the negative time derivative of filtered BOLD in signal units per second. Compute the derivative on the regular timeline before applying the endpoint mask. The derivative and the filter can therefore depend on neighboring frames.
5. Evaluate every integer-frame lag within ±10 seconds. Require 50 usable pairs and nonzero sample variance at each lag. The summary reports the minimum BOLD correlation, maximum negative-derivative correlation, and BOLD correlation nearest +3 seconds. It records an edge flag for extrema at either end of the search. Tied extrema within 1e-12 use the earliest lag. Unavailable correlations are blank in the CSV and null in JSON.

The original analysis also screened motion and scan duration before comparing participants. This example accepts a supplied censor mask and reports usable duration. It provides within-run descriptive measurements. Estimating between-participant effects, assessing motion quality and validating a CSF inflow interpretation require additional analysis.
