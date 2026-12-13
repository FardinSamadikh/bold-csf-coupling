"""Offline checks with generated traces and tiny synthetic NIfTI files."""
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import nibabel as nib
import numpy as np

from coupling import bandpass, extract_nifti, frame_flags, lag_curve, summarize


def synthetic():
    tr, n, delay = 0.607, 600, 5
    rng = np.random.default_rng(42)
    t = np.arange(n) * tr
    bold = np.sin(2 * np.pi * 0.042 * t) + 0.6 * np.sin(2 * np.pi * 0.078 * t) + 0.1 * rng.normal(size=n)
    csf = -np.roll(bold, delay)
    csf[:delay] = 0
    good = np.ones(n, dtype=bool)
    good[:20] = good[-20:] = good[150:153] = good[200:221] = False
    return tr, bold, csf, good


def save_example(path):
    _, bold, csf, good = synthetic()
    np.savetxt(path, np.column_stack([bold, csf, good]), header="bold,csf,good_frame",
               fmt=["%.12g", "%.12g", "%i"], delimiter=",", comments="")


class CouplingTests(unittest.TestCase):
    def test_lag_direction_and_censoring(self):
        tr, x, y, g = synthetic()
        rows = lag_curve(x, y, g, tr)
        plus = next(row for row in rows if row["lag_frames"] == 5)
        self.assertEqual(plus["bold_n"], int(np.sum(g[:-5] & g[5:])))
        self.assertAlmostEqual(plus["bold_r"], -1.0)
        self.assertAlmostEqual(summarize(rows, tr)["bold"]["lag_s"], 3.035)
        self.assertAlmostEqual(summarize(lag_curve(y, x, g, tr), tr)["bold"]["lag_s"], -3.035)

    def test_derivative_extremum(self):
        tr, x, _, g = synthetic()
        dy = np.roll(-np.gradient(x, tr), 3)
        feature = summarize(lag_curve(x, dy, g, tr), tr)["negative_derivative"]
        self.assertAlmostEqual(feature["lag_s"], 3 * tr)
        self.assertAlmostEqual(feature["r"], 1.0)

    def test_degenerate_inputs(self):
        tr, x, y, g = synthetic()
        self.assertIsNone(summarize(lag_curve(x, y, g & False, tr), tr)["bold"])
        self.assertIsNone(lag_curve(np.ones(len(x)), y, g, tr)[0]["bold_r"])
        with self.assertRaises(ValueError):
            frame_flags([1, 2, 0])
        with self.assertRaises(ValueError):
            bandpass([0, np.nan, 1], tr)

    def test_nifti_extraction_and_grid_check(self):
        tr, x, y, _ = synthetic()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data = np.zeros((2, 2, 2, len(x)), dtype=np.float32)
            data[0, 0, 0] = 100 + 2 * x
            data[0, 0, 1] = 80 + x
            data[1, 1, 0] = 40 + y
            gm = np.zeros(data.shape[:3], dtype=np.uint8)
            gm[0, 0] = 1
            gm[0, 1, 0] = 1  # A constant masked voxel must be excluded.
            csf = np.zeros_like(gm)
            csf[1, 1, 0] = 1
            image = nib.Nifti1Image(data, np.eye(4))
            image.header.set_xyzt_units("mm", "sec")
            image.header.set_zooms((1, 1, 1, tr))
            nib.save(image, root / "bold.nii")
            nib.save(nib.Nifti1Image(gm, np.eye(4)), root / "gm.nii")
            nib.save(nib.Nifti1Image(csf, np.eye(4)), root / "csf.nii")
            x_hat, y_hat, counts = extract_nifti(root / "bold.nii", root / "gm.nii", root / "csf.nii", tr)
            self.assertEqual(counts, [2, 1])
            np.testing.assert_allclose(x_hat, (x-x.mean())/x.std(), atol=5e-6)
            np.testing.assert_allclose(y_hat, (y-y.mean())/y.std(), atol=5e-6)
            cropped_x, cropped_y, counts = extract_nifti(
                root / "bold.nii", root / "gm.nii", root / "csf.nii", tr, discard=10)
            self.assertEqual(counts, [2, 1])
            for observed, original in [(cropped_x, x), (cropped_y, y)]:
                after_discard = original[10:]
                np.testing.assert_allclose(observed, (after_discard - after_discard.mean()) / after_discard.std(),
                                           atol=5e-6)
            with self.assertRaisesRegex(ValueError, "time spacing"):
                extract_nifti(root / "bold.nii", root / "gm.nii", root / "csf.nii", 1)
            with self.assertRaisesRegex(ValueError, "overlap"):
                extract_nifti(root / "bold.nii", root / "gm.nii", root / "gm.nii", tr)
            nib.save(nib.Nifti1Image(csf, np.diag([2, 1, 1, 1])), root / "csf.nii")
            with self.assertRaisesRegex(ValueError, "spatial grid"):
                extract_nifti(root / "bold.nii", root / "gm.nii", root / "csf.nii", tr)

    def test_cli_filtered_example(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            save_example(root / "synthetic.csv")
            subprocess.run([sys.executable, str(Path(__file__).with_name("coupling.py")),
                            "--traces", str(root / "synthetic.csv"), "--tr-seconds", "0.607",
                            "--window-seconds", "240", "--out", str(root)], check=True)
            summary = json.loads((root / "summary.json").read_text())
            self.assertEqual(summary["frames"], 395)
            self.assertAlmostEqual(summary["bold"]["lag_s"], 3.035)
            self.assertLess(summary["fixed_nearest_3s"]["r"], -0.96)
            with (root / "curve.csv").open() as source:
                self.assertEqual(len(list(csv.DictReader(source))), 33)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--write-example":
        save_example(Path(sys.argv[2]))
    else:
        unittest.main()
