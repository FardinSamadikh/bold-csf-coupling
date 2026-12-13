# BOLD–CSF coupling during sleep and wakefulness

Fultz and colleagues placed the lower edge of a fast fMRI acquisition at the fourth ventricle to detect signal from incoming CSF. Their public release contains measured cortical gray-matter BOLD and CSF signals and an EEG-derived signal. This example runs the repository’s lag calculation on the two fMRI signals in **every released segment**. It uses the authors’ sleep and wake labels. [Original study](https://doi.org/10.1126/science.aax5440) · [Versioned ROI data](https://doi.org/10.6084/m9.figshare.9992054.v1)

![Median correlation curves and interquartile ranges for 176 sleep and 45 wake segments. The BOLD–CSF minimum occurs at negative lag, and the negative-derivative–CSF maximum occurs at positive lag in both groups.](sleep-wake-coupling.png)

## Read the curves

Each point is the median of within-segment Pearson correlations at that lag. Positive lag pairs the BOLD sample, or its negative time derivative, with a **later** CSF sample. The dotted line marks the repository’s prespecified +3 s readout. Shaded bands describe variation across segments. An extremum below refers to the peak or trough of the *median curve*.

| Released state | Segments | Lowest median BOLD–CSF r | Median BOLD–CSF r at +3 s | Highest median −dBOLD/dt–CSF r |
| --- | ---: | ---: | ---: | ---: |
| Sleep | 176 | −0.707 at −3.0 s | +0.050 | +0.754 at +2.0 s |
| Wake | 45 | −0.543 at −3.6 s | +0.201 | +0.643 at +2.2 s |

The sleep-group median BOLD–CSF curve reaches its trough when the CSF sample is taken 3.0 s **before** the BOLD sample. The strongest sleep-group median association with decreasing BOLD occurs when the CSF sample is taken 2.0 s **after** the negative derivative. Choosing the BOLD level or its rate of change therefore answers different timing questions. [All lags, quartiles and frame-pair counts](state-curves.csv)

## From released signals to measurements

1. Read the versioned `sleepdata.mat`. The authors released 221 segments with 450 samples each on an interpolated 0.2 s grid, giving a 90 s window per segment. MATLAB channels 2 and 3 are the cortical BOLD and CSF signals. Every segment is finite. The deposit supplies sleep/wake codes at the segment level.
2. For each segment independently, the repository linearly detrends and applies its zero-phase 0.01–0.10 Hz Butterworth filter to each signal. It computes the negative BOLD derivative on this regular timeline. Filtering a 90 s segment gives limited support near 0.01 Hz and makes the endpoints sensitive to the filter. This is a reanalysis using this repository’s settings.
3. At each 0.2 s lag between −10 and +10 s, correlate only overlapping samples in the same segment. The release supplies no frame-level censor flags, so all released samples are used. At +3 s there are 435 pairs per segment. Interpolated samples do not represent independent acquisitions.
4. Summarize correlations separately by state, with equal weight per segment. The release contains no participant IDs for balancing repeated segments. These are **segment-level descriptions**. Estimating a participant-level sleep effect would require participant identifiers and an analysis accounting for repeated measures.

The resting-state example shows how to extract both regional signals from a 4-D MRI and inspect the fourth-ventricle mask relative to the lower acquisition edge. [Anatomical masks and resting-state signals](../acquired/README.md)

## Reproduce

From the repository root, run the following with Python 3.9 or later.

```sh
python3 run_example.py
```

This command retrieves the authors' versioned data, verifies its SHA-256, computes every within-segment lag curve and writes `run/example/sleep-wake/sleep-wake-coupling.png` and `state-curves.csv`. It also reconstructs the acquired resting-state MRI example. Subsequent runs reuse the downloaded inputs. [Resting-state masks and methods](../acquired/README.md)

The data authors are Nina Fultz, Giorgio Bonmassar, Kawin Setsompop, Robert Stickgold, Bruce Rosen, Jonathan Polimeni and Laura Lewis. Fardin Sk Mehr’s repository applies its own signal processing, summarizes the segments by state, and plots the resulting curves. The input signals and this derived figure and table are available under CC BY 4.0. [Source data](https://doi.org/10.6084/m9.figshare.9992054.v1) · [License record](https://api.datacite.org/dois/10.6084/m9.figshare.9992054.v1) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Analysis code](measure.py)
