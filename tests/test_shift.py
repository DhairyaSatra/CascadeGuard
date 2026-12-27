import numpy as np

from cascadeguard.shift import drift_fallback, effective_sample_size, importance_weights


def test_weights_recover_target_mean():
    rng = np.random.default_rng(0)
    calib, live = rng.normal(0, 1, (3000, 1)), rng.normal(1, 1, (3000, 1))
    w = importance_weights(calib, live)
    assert abs((w * calib[:, 0]).sum() / w.sum() - 1) < 0.15      # reweighted calib mean ~ live mean


def test_ess_and_fallback():
    assert effective_sample_size(np.ones(100)) == 100
    assert effective_sample_size([1, 0, 0, 0]) == 1
    assert drift_fallback(5, 10, 0.3, 0.9) == 0.9 and drift_fallback(50, 10, 0.3, 0.9) == 0.3


def test_pooled_weights_are_bounded_and_balanced():
    import numpy as np
    from cascadeguard.shift import pooled_weights
    wc, wa = pooled_weights(np.array([0.5, 1.0, 40.0]), np.array([2.0, 40.0]))
    assert wa.max() < (3 + 2) / 2 + 1e-9            # an audited row can never weigh more than (n+m)/m
    assert np.allclose(pooled_weights(np.ones(4), np.ones(2))[0], 1.0)   # no shift: all weights 1
