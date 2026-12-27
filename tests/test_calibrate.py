import numpy as np

from cascadeguard.calibrate import risk, select_threshold


def test_certifies_only_safe_region():
    rng = np.random.default_rng(0)
    n = 2000
    s = rng.random(n)
    err_s = (rng.random(n) > s).astype(float)       # high score -> small model rarely wrong
    err_l = np.zeros(n)
    lam = select_threshold(s, err_s, err_l, alpha=0.05, delta=0.1)
    assert lam < np.inf and risk(s, err_s, err_l, lam) <= 0.05


def test_nothing_certified_when_small_is_useless():
    n = 500
    assert select_threshold(np.full(n, 0.5), np.ones(n), np.zeros(n), 0.05, 0.1) == np.inf
