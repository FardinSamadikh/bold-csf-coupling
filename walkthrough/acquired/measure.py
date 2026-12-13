"""Run the repository's coupling analysis on one measured OpenNeuro baseline run."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np

from geometry import select, same_grid
from figures import draw_anatomy, draw_traces, draw_lags

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from coupling import bandpass, extract_nifti, lag_curve, summarize
from run_example import ensure_file

DISCARD = 10
FD_LIMIT = 0.30


def check_inputs(cache, download):
    cache.mkdir(parents=True, exist_ok=True)
    for name, info in json.loads((HERE / "inputs.json").read_text()).items():
        ensure_file(cache / name, info["url"], info["sha256"], download=download)


def analyze(cache, out):
    out.mkdir(parents=True, exist_ok=True)
    ref, brain, cortex, ventricle, spatial = select(cache, out)
    tr = float(json.loads((cache / "bold.json").read_text())["RepetitionTime"])
    with (cache / "motion.tsv").open() as f:
        motion = list(csv.DictReader(f, delimiter="\t"))
    fd = np.array([np.nan if row["framewise_displacement"] == "n/a"
                   else float(row["framewise_displacement"]) for row in motion])
    # An uncompressed temporary image supports the core extractor's repeated short reads.
    with TemporaryDirectory() as temp:
        full = Path(temp) / "full.nii"
        with gzip.open(cache / "bold.nii.gz", "rb") as src, full.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        image = nib.load(full)
        if not same_grid(image, ref) or image.shape[3] != len(fd):
            raise ValueError("Functional series, reference and motion file disagree")
        gm, csf, counts = extract_nifti(full, out / "cortex-mask.nii.gz", out / "ventricle-mask.nii.gz",
                                        tr, discard=DISCARD)
    draw_anatomy(cache, ref, brain, cortex, ventricle, out)
    write_results(gm, csf, counts, fd[DISCARD:], tr, DISCARD, spatial, out)


def write_results(gm, csf, counts, fd, tr, discard, spatial, out, credit=None):
    has_motion = fd is not None
    if has_motion:
        good = np.isfinite(fd) & (fd <= FD_LIMIT)
    else:
        fd = np.full(len(gm), np.nan)
        good = np.ones(len(gm), dtype=bool)
    filtered_gm, filtered_csf = bandpass(gm, tr), bandpass(csf, tr)
    rows = lag_curve(filtered_gm, filtered_csf, good, tr)
    summary = summarize(rows, tr)
    summary.update(spatial=spatial, tr_s=tr, input_frames=len(good) + discard, initial_frames_removed=discard,
                   frames=len(good), good_frames=int(good.sum()), good_duration_s=float(good.sum()*tr),
                   excluded_by_motion=int((~good).sum()) if has_motion else None,
                   fd_threshold_mm=FD_LIMIT if has_motion else None, minimum_pairs=50,
                   max_fd_mm=float(np.nanmax(fd)) if np.isfinite(fd).any() else None,
                   mean_fd_mm=float(np.nanmean(fd)) if np.isfinite(fd).any() else None,
                   gm_csf_voxels=counts)
    with (out / "traces.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("bold", "csf", "good_frame", "original_frame", "time_after_discard_s", "fd_mm"))
        for i in range(len(good)):
            writer.writerow((gm[i], csf[i], int(good[i]), i+discard, round(i*tr,3),
                             fd[i] if np.isfinite(fd[i]) else ""))
    with (out / "lag-curve.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    draw_traces(gm, csf, filtered_gm, filtered_csf, fd, good, tr, FD_LIMIT, out, credit, discard)
    draw_lags(rows, summary, out, credit)



if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    check_inputs(args.cache, args.download)
    analyze(args.cache, args.output)
