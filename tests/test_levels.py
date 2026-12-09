# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 In Ho Jeung
"""Per-level threshold (efpmot.track.levels): P4 / P5 scores divided by r, P3 unchanged, r = 1 the identity.

usage: python -B tests/test_levels.py
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from efpmot.track.levels import R_GRID, rescale  # noqa: E402


class TestLevels(unittest.TestCase):
    def test_rescale(self):
        d = np.array([[0, 0, 10, 20, 0.30, 0, 0],    # P3: unchanged
                      [5, 5, 15, 30, 0.30, 0, 1],    # P4: 0.30 / 0.5 = 0.60
                      [1, 2, 30, 60, 0.80, 2, 2]],   # P5: 0.80 / 0.5, capped at 1
                     np.float32)
        out = rescale(d, 0.5)
        self.assertEqual(out.shape, (3, 6))
        np.testing.assert_allclose(out[:, 4], [0.30, 0.60, 1.0], rtol=1e-6)
        np.testing.assert_array_equal(out[:, :4], d[:, :4])
        np.testing.assert_array_equal(out[:, 5], d[:, 5])
        np.testing.assert_array_equal(rescale(d, 1.0), d[:, :6])   # r = 1 changes nothing
        np.testing.assert_array_equal(d[:, 4], np.float32([0.30, 0.30, 0.80]))   # the input is not modified
        self.assertEqual(rescale(np.zeros((0, 7), np.float32), 0.8).shape, (0, 6))
        self.assertEqual(R_GRID[0], 1.0)

    def test_rejects(self):
        with self.assertRaises(ValueError):
            rescale(np.zeros((2, 6), np.float32), 0.8)   # a cache without the level column
        for r in (0.0, -0.5, 1.5):
            with self.assertRaises(ValueError):
                rescale(np.zeros((1, 7), np.float32), r)


if __name__ == "__main__":
    unittest.main()
