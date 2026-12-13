"""Compute BOLD–CSF lag curves on the original acquisition timeline."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, detrend, sosfiltfilt


def bandpass(signal, tr):
    """Linearly detrend, then filter the complete, regularly sampled trace."""
    x = np.asarray(signal, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Filtering requires a finite, one-dimensional trace.")
    if not np.isfinite(tr) or not 0 < tr < 5:
        raise ValueError("The 0.10 Hz upper cutoff requires 0 < TR < 5 seconds.")
    sos = butter(2, [0.01, 0.10], btype="bandpass", fs=1 / tr, output="sos")
    if np.ptp(x) == 0:
        return np.zeros_like(x)
    return sosfiltfilt(sos, detrend(x))


def frame_flags(values):
    """Validate an explicit keep/discard flag for every original frame."""
    values = np.asarray(values)
    if values.ndim != 1 or not np.isin(values, [0, 1]).all():
        raise ValueError("good_frame must contain only 0 and 1.")
    return values.astype(bool)


def lag_curve(bold, csf, good, tr, max_seconds=10.0, min_pairs=50):
    """Compare BOLD[i] to CSF[i+k]. Positive k means CSF follows BOLD."""
    bold = np.asarray(bold, dtype=float)
    csf = np.asarray(csf, dtype=float)
    good = frame_flags(good)
    if bold.ndim != 1 or bold.shape != csf.shape or bold.shape != good.shape:
        raise ValueError("Two traces and one flag are required for every frame.")
    if not np.isfinite(tr) or tr <= 0 or not np.isfinite(max_seconds) or max_seconds < 0:
        raise ValueError("TR must be positive and the lag window nonnegative.")
    if len(bold) < 3 or min_pairs < 3:
        raise ValueError("Provide at least three frames and request at least three pairs.")
    limit = int(np.floor(max_seconds / tr + 1e-12))
    if limit >= len(bold):
        raise ValueError("The lag window must be shorter than the run.")
    negative_derivative = -np.gradient(bold, tr)
    rows = []
    for shift in range(-limit, limit + 1):
        first = max(0, -shift)
        stop = min(len(bold), len(bold) - shift)
        a = slice(first, stop)
        b = slice(first + shift, stop + shift)
        row = {"lag_frames": shift, "lag_s": shift * tr}
        for label, signal in (("bold", bold), ("negative_derivative", negative_derivative)):
            keep = good[a] & good[b] & np.isfinite(signal[a]) & np.isfinite(csf[b])
            x, y = signal[a][keep], csf[b][keep]
            count = len(x)
            valid = count >= min_pairs and np.ptp(x) > 0 and np.ptp(y) > 0
            row[label + "_n"] = count
            row[label + "_r"] = float(np.corrcoef(x, y)[0, 1]) if valid else None
        rows.append(row)
    return rows


def summarize(rows, tr):
    summary = {}
    for label, criterion in (("bold", min), ("negative_derivative", max)):
        scores = [(r[label + "_r"], r) for r in rows if r[label + "_r"] is not None]
        if not scores:
            summary[label] = None
            continue
        best = criterion(r for r, _ in scores)
        row = next(row for r, row in scores if abs(r - best) <= 1e-12)
        summary[label] = {"r": row[label + "_r"], "lag_s": row["lag_s"],
                          "pairs": row[label + "_n"], "window_edge": row in (rows[0], rows[-1])}
    # On an exact half-frame tie, use the later frame.
    nearest = int(np.floor(3 / tr + 0.5))
    row = next((r for r in rows if r["lag_frames"] == nearest), None)
    summary["fixed_nearest_3s"] = None if row is None else {
        "lag_s": row["lag_s"], "r": row["bold_r"], "pairs": row["bold_n"]}
    return summary


def extract_nifti(image_path, gm_mask, csf_mask, tr, discard=0):
    """Standardize each usable voxel across time, then average within each ROI."""
    import nibabel as nib

    image = nib.load(str(image_path))
    if len(image.shape) != 4:
        raise ValueError("BOLD input must be a 4-D NIfTI.")
    _, time_unit = image.header.get_xyzt_units()
    unit_seconds = {"sec": 1.0, "msec": 0.001, "usec": 0.000001}
    if time_unit in unit_seconds:
        header_tr = image.header.get_zooms()[3] * unit_seconds[time_unit]
        if not np.isclose(header_tr, tr, rtol=1e-4, atol=1e-6):
            raise ValueError("The NIfTI time spacing and --tr-seconds disagree.")
    masks = []
    for path in (gm_mask, csf_mask):
        roi = nib.load(str(path))
        if roi.shape != image.shape[:3] or not np.allclose(roi.affine, image.affine, rtol=0, atol=1e-4):
            raise ValueError("Each ROI must occupy the same spatial grid as the BOLD image.")
        values = np.asarray(roi.dataobj)
        if not np.isin(values, [0, 1]).all() or not np.any(values):
            raise ValueError("Provide a nonempty binary ROI mask.")
        masks.append(values.astype(bool))
    if np.any(masks[0] & masks[1]):
        raise ValueError("Gray matter and CSF masks overlap.")

    if discard < 0 or discard >= image.shape[3]:
        raise ValueError("Initial-volume discard must leave at least one frame.")
    frames = image.shape[3] - discard
    voxels = [np.empty((int(m.sum()), frames), dtype=np.float32) for m in masks]
    for start in range(0, frames, 16):
        span = slice(start, min(start + 16, frames))
        chunk = np.asarray(image.dataobj[..., slice(discard + span.start, discard + span.stop)], dtype=np.float32)
        for samples, mask in zip(voxels, masks):
            samples[:, span] = chunk[mask]

    traces, counts = [], []
    for samples in voxels:
        finite = samples[np.all(np.isfinite(samples), axis=1)].astype(float)
        if not len(finite):
            raise ValueError("An ROI contains no finite voxel time series.")
        sd = finite.std(axis=1, keepdims=True)
        valid = sd[:, 0] > 1e-8
        if not np.any(valid):
            raise ValueError("An ROI has no usable temporal variance.")
        selected = finite[valid]
        traces.append(((selected - selected.mean(axis=1, keepdims=True)) / sd[valid]).mean(axis=0))
        counts.append(int(valid.sum()))
    return traces[0], traces[1], counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--traces", type=Path, help="CSV with bold,csf,good_frame columns")
    source.add_argument("--fmri", type=Path, help="4-D fMRI after initial-volume removal")
    parser.add_argument("--gm-mask", type=Path)
    parser.add_argument("--csf-mask", type=Path)
    parser.add_argument("--good-frames", type=Path, help="One 0 or 1 per fMRI frame, no header")
    parser.add_argument("--tr-seconds", type=float, required=True)
    parser.add_argument("--window-seconds", type=float, help="Use the first floor(window/TR) frames")
    parser.add_argument("--out", required=True, type=Path, help="Directory for curve.csv and summary.json")
    args = parser.parse_args()
    if not 0 < args.tr_seconds < 5:
        parser.error("Use a TR strictly between 0 and 5 seconds for this filter.")
    counts = None
    try:
        if args.traces:
            if any((args.gm_mask, args.csf_mask, args.good_frames)):
                parser.error("Supply masks and a flag file only with --fmri.")
            with args.traces.open(newline="") as source_file:
                table = list(csv.DictReader(source_file))
            bold, csf, flags = (np.array([float(row[key]) for row in table])
                                for key in ("bold", "csf", "good_frame"))
        else:
            if not all((args.gm_mask, args.csf_mask, args.good_frames)):
                parser.error("--fmri requires both ROI masks and --good-frames.")
            bold, csf, counts = extract_nifti(args.fmri, args.gm_mask, args.csf_mask, args.tr_seconds)
            flags = np.atleast_1d(np.loadtxt(args.good_frames))
        good = frame_flags(flags)
        if len(good) != len(bold):
            raise ValueError("Frame count and censor file length disagree.")
        if args.window_seconds is not None:
            if not np.isfinite(args.window_seconds) or args.window_seconds <= 0:
                raise ValueError("The requested window must be finite and positive.")
            end = int(np.floor(args.window_seconds / args.tr_seconds + 1e-12))
            if end > len(good):
                raise ValueError("The run is shorter than the requested window.")
            bold, csf, good = bold[:end], csf[:end], good[:end]
        rows = lag_curve(bandpass(bold, args.tr_seconds), bandpass(csf, args.tr_seconds), good, args.tr_seconds)
        summary = summarize(rows, args.tr_seconds)
        summary.update(tr_s=args.tr_seconds, frames=len(good), good_frames=int(good.sum()),
                       good_duration_s=float(good.sum() * args.tr_seconds), minimum_pairs=50,
                       gm_csf_voxels=counts)
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "curve.csv").open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
