# From a 4-D fMRI scan to BOLD–CSF coupling

This guide runs the repository’s NIfTI command on a geometric phantom. It takes two masks and a 4-D image through signal extraction, filtering, censoring and lag estimation. The phantom contains an inverted signal delayed by **five frames**, so the expected BOLD–CSF lag is known before analysis. All images and measurements below come from synthetic data. The acquired-data guides show the same analysis on measured signals. [Resting-state scan](acquired/README.md) · [Sleep and wake recordings](sleep-wake/README.md)

## 1. Select cortical gray matter and inferior CSF

For comparison with the phantom, my portfolio’s study figure shows the native BOLD image, the cortical gray-matter and fourth-ventricle masks, and the extracted time courses. [See the study workflow on MRI](https://fardinsamadikh.github.io/assets/research/bold-csf-workflow.png)

![Three phantom sections show the cortical gray-matter shell in turquoise and an inferior CSF channel in orange. The lowest axial slice contains the CSF sampling region.](01-masks.png)

The input has 34 × 38 × 25 voxels, 2.5 mm isotropic spacing, 420 frames and a repetition time (TR) of 0.607 s. The outer shell models a cortical gray-matter (GM) mask. A small channel reaching the bottom of the image models an inferior CSF sampling region. The backdrop is generated anatomy. The simple geometry makes slice location, mask support and overlap easy to inspect.

For a real run, inspect the masks **on the actual functional image**. Check gray-matter registration, motion and partial volume at the CSF boundary. The location of the inferior acquisition edge matters if the research question involves inflow-sensitive signal. The code checks shape, affine, mask values and overlap. A matching grid alone cannot establish anatomical accuracy.

## 2. Standardize voxels before computing the regional mean

![Three GM voxels have different raw intensity levels. Their standardized traces follow a common time course, overlaid with the mean from all usable GM voxels.](02-voxel-means.png)

For each voxel $v$, the extractor takes the mean $\mu_v$ and population standard deviation $\sigma_v$ over all 420 frames. It forms $z_v(t) = (x_v(t)-\mu_v)/\sigma_v$ and averages these traces within each mask. For gray matter this gives $B(t) = \frac{1}{N_{GM}}\sum_{v\in GM} z_v(t)$. The same calculation in the CSF mask gives $C(t)$. This step gives voxels with different raw intensity scales comparable weight.

One of the 3,520 GM voxels was deliberately held constant. The extractor returns **3,519 usable GM voxels** and **72 CSF voxels**. A nonfinite sample anywhere in a voxel’s series, or a temporal standard deviation at or below $10^{-8}$, excludes that voxel.

## 3. Filter both traces and form the negative BOLD derivative

![GM and CSF plots overlay the extracted, detrended and bandpassed traces. A third plot shows the negative derivative of filtered BOLD, which becomes positive when BOLD falls.](03-filter-derivative.png)

The 240-second window uses the first $\lfloor240/0.607\rfloor = 395$ samples from each extracted trace. The code removes the linear trend in this window, then applies a second-order Butterworth bandpass with cutoffs of 0.01 and 0.10 Hz, forward and backward. The colored traces are the filtered signals $B_f$ and $C_f$.

For the derivative comparison, the code calculates $D_i = -(B_{f,i+1}-B_{f,i-1})/(2\,TR)$ at interior frames. It uses one-sided differences at the ends. A falling BOLD signal gives a positive derivative indicator, in standardized signal units per second. Both filtering and differentiation use the complete regular timeline, so motion at a censored frame can affect neighboring samples.

## 4. Keep valid endpoint pairs on the original clock

![At a five-frame shift, pairs 96 to 101 and 100 to 105 lose an endpoint inside a censored block. Pair 98 to 103 keeps both endpoints across the same block.](04-censor-pairs.png)

At lag $k$, the pair is $B_{f,i}$ and $C_{f,i+k}$. A positive lag means CSF follows BOLD. Both endpoints must be in range, finite and marked good. For example, frames 100–102 are censored. At $k=5$, frames 98 and 103 form a valid pair separated by 3.035 s, even though three intervening frames were censored. Removing frames first would change that physical separation.

Of the 395 frames, **355 pass** the supplied synthetic censor mask. At zero lag, they yield 355 pairs. At +5 frames, **339 pairs** satisfy both endpoint checks. Real input uses a supplied run-specific frame-quality mask.

## 5. Read the extremum, fixed lag and pair count together

![Teal BOLD–CSF correlation reaches its minimum at +3.035 seconds, while the purple negative-derivative curve peaks later. A second panel gives the number of usable pairs at each lag.](05-lag-qc.png)

At each integer-frame lag within ±10 seconds, the code computes Pearson correlation across the valid pairs. It requires at least 50 pairs and variation in both signals. The TR places 33 sampleable lags from −9.712 through +9.712 s on this grid.

| Measurement | Lag | Pearson r | Usable pairs |
| --- | ---: | ---: | ---: |
| Minimum of BOLD–CSF correlation | +3.035 s | −0.99178 | 339 |
| BOLD–CSF at the frame nearest +3 s | +3.035 s | −0.99178 | 339 |
| Maximum of negative-derivative–CSF correlation | +7.284 s | +0.86393 | 325 |

Both extrema lie inside the search window. The BOLD minimum recovers the known delay. Its coincidence with the fixed-lag estimate follows from the synthetic construction. The derivative answers a different timing question because it tracks the slope of BOLD. Its peak need not occur at the delay built into the CSF trace. For measured runs, inspect both curves, pair counts, boundary flags, ROI coverage and usable duration before interpreting the summary. The simulation measures signal timing and does not estimate CSF flow velocity or clearance. [All 33 lag rows](curve.csv) · [CLI summary](summary.json)

## Published methods and project choices

Fultz and colleagues studied non-REM sleep with simultaneous EEG and fast fMRI. They placed the lower imaging boundary at the fourth ventricle to capture inflow-sensitive CSF changes and examined their relationship to cortical BOLD dynamics. Their work motivates attention to acquisition geometry and BOLD derivatives. [Fultz et al., *Science*, 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC7309589/)

Han and colleagues analyzed resting-state ADNI scans, examined lagged BOLD–CSF correlations, and used the correlation at +3 s in their Alzheimer disease analyses. Their study motivates reporting a prespecified lag alongside an exploratory extremum. This repository implements its own voxel standardization, temporal window, filter, frame-pair censoring and minimum-pair threshold. Reproducing either publication would also require its acquisition, preprocessing and statistical analysis. [Han et al., *PLOS Biology*, 2021](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.3001233)

## Reproduce the walkthrough

Run from the repository root in a Python environment. The script writes the five figures, CSV and JSON beside this guide. The default run generates its NIfTI inputs in a temporary directory. Add `--save-inputs phantom-run` to keep the generated scan, masks, frame flags and CLI outputs in a new directory for inspection.

```sh
python -m pip install -r requirements.txt "matplotlib>=3.7,<4"
python walkthrough/make_walkthrough.py
python -m unittest -v
```

To rerun the underlying CLI after saving the inputs:

```sh
python coupling.py --fmri phantom-run/fmri.nii --gm-mask phantom-run/gm.nii \
  --csf-mask phantom-run/csf.nii --good-frames phantom-run/keep.txt \
  --tr-seconds 0.607 --window-seconds 240 --out phantom-run/recheck
```
