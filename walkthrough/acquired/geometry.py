"""Sample anatomical label occupancy on the functional grid."""
from itertools import product

import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform, map_coordinates


def itk_pull(path):
    fields = dict(line.split(": ", 1) for line in path.read_text().splitlines() if ": " in line)
    if not fields["Transform"].startswith("AffineTransform_"):
        raise ValueError("Expected an ITK affine")
    terms = np.fromstring(fields["Parameters"], sep=" ")
    center = np.fromstring(fields["FixedParameters"], sep=" ")
    if len(terms) != 12 or len(center) != 3:
        raise ValueError("Unexpected affine dimensions")
    affine = np.eye(4)
    affine[:3, :3] = terms[:9].reshape(3, 3)
    affine[:3, 3] = terms[9:] + center - affine[:3, :3] @ center
    flip = np.diag([-1., -1., 1., 1.])
    return flip @ affine @ flip


def same_grid(image, ref):
    return image.shape[:3] == ref.shape and np.allclose(image.affine, ref.affine, rtol=0, atol=1e-4)


def sample_tissues(shape, anatomy, voxel_transform):
    """Majority anatomical label occupancy in each EPI voxel, including oblique grids."""
    voxels = np.indices(shape).reshape(3, -1).T
    centers = nib.affines.apply_affine(voxel_transform, voxels)
    labels = np.asarray(anatomy.dataobj)
    cortex_count = np.zeros(shape, dtype=np.uint16)
    ventricle_count = np.zeros_like(cortex_count)
    samples = (5, 5, 7)
    offsets = [(np.arange(n) + 0.5) / n - 0.5 for n in samples]
    for offset in product(*offsets):
        coords = (centers + voxel_transform[:3, :3] @ offset).T
        inside = map_coordinates(labels, coords, order=0, mode="constant").reshape(shape)
        cortex_count += (inside == 3) | (inside == 42)
        ventricle_count += inside == 15
    threshold = int(np.ceil(np.prod(samples) / 2))
    return cortex_count >= threshold, ventricle_count >= threshold, ventricle_count, samples


def select(cache, output):
    ref = nib.load(cache / "ref.nii.gz")
    mask = nib.load(cache / "mask.nii.gz")
    native = nib.load(cache / "native.nii.gz")
    aseg = nib.load(cache / "aseg.mgz")
    if not same_grid(mask, ref) or nib.aff2axcodes(ref.affine) != ("R", "A", "S"):
        raise ValueError("Unexpected T1-space functional grid")
    if nib.aff2axcodes(native.affine)[2] != "S":
        raise ValueError("Expected native slice index to increase superiorly")
    brain = np.asarray(mask.dataobj) > 0
    voxels = np.indices(ref.shape).reshape(3, -1).T
    to_aseg = np.linalg.inv(aseg.affine) @ itk_pull(cache / "fsxfm.txt") @ ref.affine
    cortex, ventricle, ventricle_count, samples = sample_tissues(ref.shape, aseg, to_aseg)
    cortex &= brain
    ventricle &= brain
    to_native = np.linalg.inv(native.affine) @ itk_pull(cache / "epixfm.txt") @ ref.affine
    native_z = nib.affines.apply_affine(to_native, voxels)[:, 2].reshape(ref.shape)
    csf = ventricle & (native_z >= -0.5) & (native_z < 3.5)
    if not cortex.any() or not csf.any() or (cortex & csf).any():
        raise ValueError("Empty or overlapping sampling masks")
    for name, roi in (("cortex-mask", cortex), ("ventricle-mask", csf)):
        image = nib.Nifti1Image(roi.astype(np.uint8), ref.affine)
        image.header.set_xyzt_units("mm")
        nib.save(image, output / (name + ".nii.gz"))
    transferred = affine_transform(native.get_fdata(), to_native, output_shape=ref.shape, order=1)
    ref_data = ref.get_fdata()
    keep = brain & (transferred > 0) & (ref_data > 0)
    metrics = dict(grid=list(ref.shape), spacing_mm=list(map(float, ref.header.get_zooms())),
                   native_grid=list(native.shape), subvoxel_samples=list(samples),
                   cortical_voxels=int(cortex.sum()), full_ventricle_voxels=int(ventricle.sum()),
                   selected_ventricle_voxels=int(csf.sum()), mask_overlap_voxels=int((cortex & csf).sum()),
                   bottom_slice_selected=int(np.count_nonzero(csf & (native_z < .5))),
                   native_slice_range=[float(native_z[csf].min()), float(native_z[csf].max())],
                   mean_ventricle_fraction=float(ventricle_count[csf].mean()/np.prod(samples)),
                   ref_alignment_intensity_r=float(np.corrcoef(ref_data[keep],transferred[keep])[0,1]))
    return ref, brain, cortex, csf, metrics
