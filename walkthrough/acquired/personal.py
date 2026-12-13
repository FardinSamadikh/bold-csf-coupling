"""Derive functional sampling masks from a subject's aligned structural MRI."""
import argparse
import csv
import gzip
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np

from geometry import sample_tissues
from figures import GOLD, GREEN, heading, layer, plt
from measure import extract_nifti, write_results

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from automatic_regions import segment


def repetition_time(image, supplied):
    conversions = {"sec": 1., "msec": .001, "usec": .000001}
    units = image.header.get_xyzt_units()[1]
    header = image.header.get_zooms()[3] * conversions[units] if units in conversions else None
    if supplied is not None and header is not None and not np.isclose(supplied, header, rtol=1e-4):
        raise ValueError("The supplied TR and the NIfTI header time spacing disagree.")
    tr = supplied if supplied is not None else header
    if tr is None or not np.isfinite(tr) or not 0 < tr < 5:
        raise ValueError("A positive TR below 5 s is required. Set --tr-seconds when time units are missing.")
    return float(tr)


def native_slice_axis(image, requested):
    axis = image.header.get_dim_info()[2]
    if requested is not None:
        chosen = "ijk".index(requested)
        if axis is not None and axis != chosen:
            raise ValueError("--slice-axis disagrees with the NIfTI slice dimension.")
        axis = chosen
    if axis is None:
        raise ValueError("Supply --slice-axis i, j or k from the acquisition metadata for the inferior-edge mask.")
    code = nib.aff2axcodes(image.affine)[axis]
    if code not in ("S", "I"):
        raise ValueError("Inferior-edge sampling requires an axial or near-axial acquisition. "
                         "Use --csf-region fourth-ventricle for a whole ventricular signal.")
    return axis, code


def read_motion(path, frames, discard):
    if path is None:
        return None
    with path.open(newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        if not reader.fieldnames or "framewise_displacement" not in reader.fieldnames:
            raise ValueError("The confounds TSV must contain 'framewise_displacement' in mm.")
        values = []
        for row in reader:
            v = (row["framewise_displacement"] or "").strip().lower()
            values.append(float(v) if v not in ("", "n/a", "nan") else np.nan)
    fd = np.array(values, dtype=float)
    if len(fd) != frames or np.isinf(fd).any() or (fd[np.isfinite(fd)] < 0).any():
        raise ValueError("Expected one framewise displacement value in mm per original frame.")
    return fd[discard:]


def draw_masks(reference, cortex, csf, affine, out):
    # Reorient only the display. Save and analyze masks on the original functional grid.
    def display(volume):
        return nib.as_closest_canonical(nib.Nifti1Image(volume.astype(np.float32), affine))
    image = display(reference)
    signal, gm, vent = (np.asarray(im.dataobj) for im in (image, display(cortex), display(csf)))
    spacing = image.header.get_zooms()[:3]
    p = np.argwhere(vent > 0)
    selected = p[np.argmin(np.linalg.norm(p - p.mean(0), axis=1))]
    lo, hi = np.percentile(signal[gm > 0], [2, 99])
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.8))
    fig.subplots_adjust(left=.045, right=.98, bottom=.13, top=.77, wspace=.09)
    heading(fig, "Cortical and ventricular sampling masks",
            "Motion-corrected functional MRI · gray matter in teal · fourth ventricle in amber",
            "Subject-specific regional masks · inspect alignment before interpreting the time series")
    for ax, axis, index, title, left, right in zip(axes, (2, 1, 0), selected[::-1],
                                                   ("Axial", "Coronal", "Sagittal"),
                                                   ("L", "L", "P"), ("R", "R", "A")):
        ax.imshow(np.take(signal, index, axis=axis).T, origin="lower", cmap="gray",
                  vmin=lo, vmax=hi, interpolation="nearest")
        layer(ax, np.take(gm, index, axis=axis).T > 0, GREEN, .32)
        layer(ax, np.take(vent, index, axis=axis).T > 0, GOLD, .95)
        horizontal, vertical = [i for i in range(3) if i != axis]
        ax.set_aspect(spacing[vertical] / spacing[horizontal])
        ax.set_title(f"{title} · {left} to {right}")
        ax.set_axis_off()
    fig.savefig(out / "sampling-masks.png", dpi=150)
    plt.close(fig)


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    epi = nib.load(args.fmri)
    structural = nib.load(args.t1)
    if len(epi.shape) != 4 or len(structural.shape) != 3:
        raise ValueError("Expected one 4-D motion-corrected fMRI series and one 3-D anatomical image.")
    if any(im.header.get_xyzt_units()[0] != "mm" for im in (epi, structural)):
        raise ValueError("The functional and structural NIfTI spatial units must be millimeters.")
    tr = repetition_time(epi, args.tr_seconds)
    remaining = epi.shape[3] - args.discard
    if remaining < 50 or remaining <= int(10 / tr):
        raise ValueError("The run must retain at least 50 frames and span the ±10 s lag search after discard.")
    fd = read_motion(args.confounds, epi.shape[3], args.discard)
    edge = native_slice_axis(epi, args.slice_axis) if args.csf_region == "inferior-edge" else None
    seg_path = args.output / "anatomical-labels.nii.gz"
    segment(args.t1, seg_path, args.cache, parcellate=False, threads=2)
    labels = nib.load(seg_path)
    transform = np.linalg.solve(labels.affine, epi.affine)
    cortex, whole, _, samples = sample_tissues(epi.shape[:3], labels, transform)
    reference = np.asarray(epi.dataobj[..., args.discard], dtype=np.float32)
    signal = np.isfinite(reference) & (reference != 0)
    cortex &= signal
    whole &= signal
    csf = whole.copy()
    if edge:
        axis, code = edge
        keep = np.arange(epi.shape[axis]) < 4
        if code == "I":
            keep = keep[::-1]
        broadcast = [1, 1, 1]
        broadcast[axis] = len(keep)
        csf &= keep.reshape(broadcast)
    if not cortex.any() or not whole.any():
        raise ValueError("No usable cortical or fourth-ventricle samples. Check structural alignment and EPI coverage.")
    if not csf.any():
        raise ValueError("The four inferior acquired slices contain no ventricular samples at ≥50% "
                         "anatomical occupancy. --csf-region fourth-ventricle measures the entire "
                         "sampled fourth ventricle if that is the intended measurement.")
    paths = []
    for name, mask in (("cortex-mask", cortex), ("ventricle-mask", csf)):
        path = args.output / (name + ".nii.gz")
        image = nib.Nifti1Image(mask.astype(np.uint8), epi.affine)
        image.header.set_xyzt_units("mm")
        nib.save(image, path)
        paths.append(path)
    with TemporaryDirectory() as temp:
        series = args.fmri
        if args.fmri.name.endswith(".gz"):
            series = Path(temp) / "bold.nii"
            with gzip.open(args.fmri, "rb") as src, series.open("wb") as target:
                shutil.copyfileobj(src, target)
        gm, vent, counts = extract_nifti(series, *paths, tr, discard=args.discard)
    spatial = dict(source="T1 SynthSeg anatomical labels in shared NIfTI world coordinates",
                   grid=list(epi.shape[:3]), spacing_mm=list(map(float, epi.header.get_zooms()[:3])),
                   subvoxel_samples=list(samples), csf_region=args.csf_region,
                   cortical_voxels=int(cortex.sum()), full_ventricle_voxels=int(whole.sum()),
                   selected_ventricle_voxels=int(csf.sum()), mask_overlap_voxels=int((cortex & csf).sum()),
                   native_slice_axis="ijk"[edge[0]] if edge else None,
                   framewise_displacement_provided=fd is not None)
    if edge:
        indices = np.where(csf)[edge[0]]
        spatial["inferior_edge_voxels"] = int(np.count_nonzero(indices == (0 if edge[1] == "S" else epi.shape[edge[0]]-1)))
    draw_masks(reference, cortex, csf, epi.affine, args.output)
    write_results(gm, vent, counts, fd, tr, args.discard, spatial, args.output,
                  credit="Subject-specific cortical and fourth-ventricle fMRI signals")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fmri", type=Path, required=True)
    parser.add_argument("--t1", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csf-region", choices=("inferior-edge", "fourth-ventricle"), required=True)
    parser.add_argument("--discard", type=int, required=True)
    parser.add_argument("--confounds", type=Path)
    parser.add_argument("--slice-axis", choices=("i", "j", "k"))
    parser.add_argument("--tr-seconds", type=float)
    run(parser.parse_args())
