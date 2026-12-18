"""Dataset samples and the error metrics used everywhere."""
import numpy as np

from fea_surrogate.baselines import field_metrics
from fea_surrogate.dataset import CLAMP_ZONE_MM, LOAD_MPA, peak_stress


def test_peak_stress_ignores_the_clamped_edge():
    points = np.array([[0.0, 0.0], [2.0, 10.0], [50.0, 20.0], [90.0, 5.0]])
    vm = np.array([999.0, 500.0, 80.0, 120.0])     # the first two are in the clamp zone
    peak, node = peak_stress(points, vm)
    assert peak == 120.0 and node == 3


def test_sample_has_consistent_fields(sample2d):
    s = sample2d
    n = len(s["points"])
    for key in ["sxx", "syy", "sxy", "von_mises"]:
        assert s[key].shape == (n,)
    assert np.isclose(np.linalg.norm(s["load"]), LOAD_MPA)
    away = s["points"][:, 0] > CLAMP_ZONE_MM
    assert np.isclose(s["peak"], s["von_mises"][away].max())
    assert s["holes"].shape == (2, 3)


def test_metrics_are_zero_for_a_perfect_prediction(sample2d):
    m = field_metrics(sample2d, sample2d["von_mises"].copy())
    assert m["rel_l2"] < 1e-12 and abs(m["peak_err"]) < 1e-9 and m["peak_dist"] == 0


def test_metrics_for_a_prediction_ten_percent_high(sample2d):
    m = field_metrics(sample2d, 1.1 * sample2d["von_mises"])
    assert np.isclose(m["rel_l2"], 0.1)
    assert np.isclose(m["peak_err"], 10.0)
    assert m["peak_dist"] == 0
