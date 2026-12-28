#!/usr/bin/env python3
"""Unit tests for tools/convert/stq.py (synthetic, no GPU)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stq  # noqa: E402


class TestStq(unittest.TestCase):
    def test_stq_weight_uses_f16_view(self) -> None:
        rng = np.random.default_rng(42)
        it, ot, n = 128 // 16, 128 // 16, 32
        trellis = rng.integers(0, 65536, size=(it, ot, n), dtype=np.uint16)
        suh = rng.normal(0, 0.1, size=(128,)).astype(np.float16)
        svh = rng.normal(0, 0.1, size=(128,)).astype(np.float16)
        w = stq.weight(trellis, suh, svh, n)
        self.assertEqual(w.shape, (128, 128))
        self.assertTrue(np.all(np.isfinite(w)))
        # Without .view('<f2'), raw uint16 bits would blow norm up by ~10^4
        self.assertLess(float(np.max(np.abs(w))), 20.0)


if __name__ == "__main__":
    unittest.main()
