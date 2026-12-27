import math

import numpy as np

from cascadeguard.multitier import risk, route, select_thresholds


def test_route_order():
    assert route([0.9, 0.1, 0.1], [0.0, 0.9, 0.1], 0.5, 0.5).tolist() == [0, 1, 2]


def test_mid_tier_saves_large_calls_and_stays_valid():
    rng = np.random.default_rng(0)
    n = 3000
    s1, s2 = rng.random(n), rng.random(n)
    e1 = (rng.random(n) > s1).astype(float)          # small model good only when s1 is high
    e2 = (rng.random(n) > 0.5 + s2 / 2).astype(float)  # mid model better
    eL = np.zeros(n)
    l1, l2 = select_thresholds(s1, s2, e1, e2, eL, alpha=0.1, delta=0.1)
    t = route(s1, s2, l1, l2)
    assert l2 < math.inf and (t == 1).any()           # the mid tier gets used
    assert risk(s1, s2, e1, e2, eL, l1, l2) <= 0.1
    assert (t == 2).mean() < 1.0


def test_escalates_all_when_both_useless():
    n = 400
    z = np.full(n, 0.5)
    assert select_thresholds(z, z, np.ones(n), np.ones(n), np.zeros(n), 0.05, 0.1) == (math.inf, math.inf)
