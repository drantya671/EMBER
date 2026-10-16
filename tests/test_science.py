import numpy as np
import pytest
from scipy.stats import norm
from ember.models import first_passage, GrowthModel, match_expected_count, LogisticBaseline
from ember.data import new_detection_target, geometry, features, samples_from_frames, FEATURE_NAMES
from ember.evaluation import scores, evaluate


def test_first_passage_matches_formula_where_direct_formula_is_safe():
    d = np.array([100., 400., 800.])
    r, s, t = 10., 100., 24.
    expected = norm.cdf((r*t-d)/(s*np.sqrt(t))) + np.exp(2*r*d/s**2)*norm.cdf((-r*t-d)/(s*np.sqrt(t)))
    np.testing.assert_allclose(first_passage(d, r, s), expected, rtol=1e-12)


def test_first_passage_no_drift_reflection_principle():
    d = np.array([0, 10, 100, 1000])
    np.testing.assert_allclose(first_passage(d, 0, 50), 2*norm.cdf(-d/(50*np.sqrt(24))))


def test_first_passage_extremes_and_equality():
    np.testing.assert_array_equal(first_passage([0, 240, 241, np.inf], 10, 0), [1, 1, 0, 0])
    np.testing.assert_array_equal(first_passage([0, 1, np.inf], 10, 1, hours=0), [1, 0, 0])
    p = first_passage([100, 24000, 100000, np.inf], 1000, .001)
    assert np.isfinite(p).all()
    assert p[0] == 1 and p[-1] == 0
    assert np.all(np.diff(p) <= 0)


@pytest.mark.parametrize("d,r,s,t", [(-1,1,1,24),(1,-1,1,24),(1,1,-1,24),(1,1,1,-1),(np.nan,1,1,24)])
def test_first_passage_rejects_bad_inputs(d,r,s,t):
    with pytest.raises(ValueError):
        first_passage(d,r,s,t)


def test_history_excludes_extinguished_and_reappearing_pixels():
    history = np.array([[[1,0,0]], [[0,1,0]]])
    y, mask = new_detection_target(history, np.array([[1,1,1]]))
    np.testing.assert_array_equal(mask, [[0,0,1]])
    np.testing.assert_array_equal(y, [[0,0,1]])


def test_unknown_mask_is_not_negative_label():
    y, mask = new_detection_target(np.zeros((1,1,2)), np.ones((1,2)), [[True,False]])
    assert y.tolist() == [[True,False]] and mask.tolist() == [[True,False]]


def test_geometry_uses_metres_and_handles_no_source():
    active = np.zeros((3,3), bool); active[1,1] = True
    d,e,n = geometry(active, (300,400))
    assert d[0,0] == 500 and d[1,2] == 400
    assert e[1,2] == 1 and n[0,1] == 1
    assert np.isinf(geometry(np.zeros((3,3)), (375,375))[0]).all()


def test_direction_encoding_has_both_components_and_correct_wind_sign():
    frame = np.zeros((23,3,3)); frame[6] = 3; frame[7] = 270
    frame[16] = 10
    active = np.zeros((3,3), bool); active[1,1] = True
    x,d = features(frame, active, (375,375))
    wi = FEATURE_NAMES.index("wind_toward_ms")
    assert x[1,2,wi] == pytest.approx(3)
    assert x[1,0,wi] == 0
    assert "wind_sin" in FEATURE_NAMES and "wind_cos" in FEATURE_NAMES


def frames_fixture():
    frames = np.zeros((3,23,4,4), dtype=float)
    frames[:,-1] = np.nan
    frames[0,-1,0,0] = 0  # midnight remains an observed detection
    frames[1,-1,0,:2] = 1330
    frames[2,-1,0,:3] = 1330
    frames[:,16] = 10
    return frames


def test_tiling_retains_all_pixels_and_event_counts():
    result = list(samples_from_frames("fire",2018,["2018-01-01","2018-01-02","2018-01-03"],frames_fixture(),tile_size=2))
    assert len(result) == 8
    first = result[:4]
    assert sum(s.y.sum() for s in first) == 1
    assert sum(s.eligible.sum() for s in first) == 15
    assert {s.growth_today for s in first} == {1}
    assert first[1].distance[0,0] == 750  # fire source outside this tile


def test_missing_day_is_not_a_24_hour_target():
    result = list(samples_from_frames("fire",2018,["2018-01-01","2018-01-03","2018-01-04"],frames_fixture(),tile_size=4))
    assert len(result) == 1 and result[0].day == "2018-01-03"


def test_future_frame_does_not_change_current_features():
    frames = frames_fixture()
    first = list(samples_from_frames("a",2018,["2018-01-01","2018-01-02","2018-01-03"],frames,tile_size=4))[0]
    frames[1,:22] = 99
    second = list(samples_from_frames("a",2018,["2018-01-01","2018-01-02","2018-01-03"],frames,tile_size=4))[0]
    np.testing.assert_array_equal(first.x,second.x)


def test_soft_count_allocation_preserves_ranking_and_sum():
    p = np.array([.001,.1,.3,.8])
    q = match_expected_count(p, 2.4)
    assert q.sum() == pytest.approx(2.4)
    assert np.all(np.diff(q)>0) and np.all((q>0)&(q<1))
    np.testing.assert_array_equal(match_expected_count(p,0),np.zeros(4))
    np.testing.assert_array_equal(match_expected_count(p,4),np.ones(4))


def test_growth_zero_days_and_capacity():
    model = GrowthModel().fit([0,1,0,5,3], [1,2,3,4,5], [1,0,5,3,0])
    pred = model.predict([0,100], [2,2], [0,2])
    assert np.isfinite(pred).all() and pred[0] == 0 and 0<=pred[1]<=2


def test_logistic_imputation_uses_training_only():
    x = np.array([[0,np.nan],[1,2],[2,3],[3,4]],float)
    model = LogisticBaseline().fit(x,[0,0,1,1])
    before = model.pipeline[0].statistics_.copy()
    model.predict([[100000,np.nan]])
    np.testing.assert_array_equal(before,model.pipeline[0].statistics_)


def test_all_zero_baseline_ap_is_prevalence_not_zero():
    result = scores([0,1,0,0], [0,0,0,0])
    assert result["ap"] == .25 and result["brier"] == .25
    assert scores([0,0],[0,0])["ap"] is None


def test_bootstrap_is_by_fire_and_reproducible():
    records = [("a",[0,1],[.1,.9]),("a",[1],[.8]),("b",[0,0],[.2,.3])]
    a = evaluate(records,30,123)
    assert a == evaluate(records,30,123)
    assert a["fires"] == 2 and a["pixels"] == 5
    assert a["bootstrap"]["brier"]["valid_replicates"] == 30
    assert a["bootstrap"]["ap"]["valid_replicates"] < 30
