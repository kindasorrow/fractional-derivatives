"""Быстрая проверка: python tests/test_basic.py"""
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from soe import methods
from soe.fde import l1_full, l1_soe
from soe.kernel import max_rel_error


def test_jiang_accuracy():
    w, s = methods.jiang_nodes(0.5, 1e-3, 1.0, 10, 12, 2.0, 1.0, 1e-10)
    assert max_rel_error(w, s, 0.5) < 2e-10


def test_geometric_and_fit():
    w, s = methods.geometric_fit(0.5, 24, 1e-3, 1.0)
    assert max_rel_error(w, s, 0.5) < 1e-6
    w2, s2 = methods.direct_fit(0.5, 20, 1e-3, 1.0)
    assert max_rel_error(w2, s2, 0.5) < 1e-5


def test_fast_l1_matches_full_l1():
    # с очень точной суммой экспонент быстрая схема совпадает с L1 до ~1e-9
    N, a = 500, 0.6
    w, s = methods.jiang_nodes(a, 1.0 / N, 1.0, 10, 12, 2.0, 1.0, 1e-12)
    d = np.max(np.abs(l1_soe(a, N, w, s) - l1_full(a, N)))
    assert d < 1e-9, d


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
