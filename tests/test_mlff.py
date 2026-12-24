import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import mlff

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/co-300k"


class Workflow(unittest.TestCase):
    def test_example(self):
        _, names, counts, _ = mlff.validate(EXAMPLE)
        self.assertEqual((names, counts), (["O", "Si", "Co"], [36, 18, 18]))
        tags = mlff.tags(EXAMPLE / "INCAR")
        self.assertEqual(float(tags["POTIM"]) * int(tags["NSW"]), 10000)
        self.assertEqual(tags["ISPIN"], "1")

    def test_freshness_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "smoke"
            mlff.prepare(EXAMPLE, d, True)
            self.assertEqual(mlff.tags(d / "INCAR")["NSW"], "20")
            with self.assertRaises(FileExistsError):
                mlff.prepare(EXAMPLE, d, False)
            (d / "ML_AB").touch()
            with self.assertRaisesRegex(ValueError, "fresh"):
                mlff.validate(d)

    def test_nonorthogonal_image(self):
        cell = np.array([[10, 0, 0], [-5, 8.66, 0], [0, 0, 10]])
        a = np.array([[[0.49, -0.49, 0]]])
        self.assertTrue(mlff.contacts(a, np.zeros_like(a), cell, 5.1).item())
        self.assertFalse(mlff.contacts(a, np.zeros_like(a), cell, 4.9).item())

    def test_truncated_trajectory(self):
        with self.assertRaises(ValueError):
            list(mlff.frames(io.StringIO("Direct configuration= 1\n0 0 0\n"), 2))

    def test_reference_consistency(self):
        ref = json.loads((EXAMPLE / "reference.json").read_text())
        self.assertEqual(ref["frames_total"] - ref["discarded"], 18000)
        self.assertAlmostEqual(ref["cutoff_MM_A"], 1.15 * 2.507)
        self.assertEqual(ref["frames_total"], int(mlff.tags(EXAMPLE / "INCAR")["NSW"]))

    def test_smoke_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "smoke"
            mlff.prepare(EXAMPLE, d, True)
            for name in ("ML_ABN", "ML_FFN", "CONTCAR"):
                (d / name).write_text("test fixture")
            (d / "OUTCAR").write_text("General timing and accounting informations for this job")
            (d / "ML_LOGFILE").write_text("REGR 1\nSTATUS 20\n")
            (d / "OSZICAR").write_text("DAV: 120\n")
            with self.assertRaisesRegex(ValueError, "NELM"):
                mlff.check(d)
            (d / "OSZICAR").write_text("".join(f"{i} T= 0\n" for i in range(1,21)))
            with self.assertRaisesRegex(ValueError, "temperature"):
                mlff.check(d)


if __name__ == "__main__":
    unittest.main()
