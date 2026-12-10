import numpy as np
import pytest
import hashlib
import json
from pathlib import Path

from ember.case_review import threshold_review


def test_classification_uses_same_mask_and_stated_threshold():
    p = [[.2, .7, .8], [.1, 0., np.nan]]
    y = [[1, 0, 1], [0, 1, np.nan]]
    review = threshold_review(p, y, .7)
    assert review.counts == (1, 1, 2, 1)
    assert review.precision == .5
    assert review.recall == pytest.approx(1/3)
    np.testing.assert_equal(review.outcomes, [[2, 1, 3], [0, 2, np.nan]])
    assert threshold_review(p, y, 0).counts == (0, 2, 1, 2)


def test_no_source_and_no_observed_positives_do_not_invent_rates():
    review = threshold_review([[0, np.nan]], [[0, np.nan]], 0)
    assert review.counts == (1, 0, 0, 0)
    assert review.precision is None and review.recall is None


def test_mismatched_label_mask_is_reported():
    with pytest.raises(ValueError, match="eligibility mask"):
        threshold_review([[np.nan, .2]], [[0, 1]], .1)


def test_presentation_figures_match_bundled_case_and_checkpoint():
    folder = Path(__file__).resolve().parents[1] / "models" / "real-20261019"
    record = json.loads((folder / "validation-active-example.json").read_text())
    assert record["model_sha256"] == hashlib.sha256((folder / "models.joblib").read_bytes()).hexdigest()
    with np.load(folder / "validation-active-example.npz", allow_pickle=False) as case:
        assert str(case["issue_day"]) == record["issue_day"] == "2020-01-07"
        assert str(case["fire_id"]) == record["fire_id"]
        obs = case["Observed next day"]
        assert np.isfinite(obs).sum() == record["eligible_pixels"] == 98444
        assert np.nansum(obs) == record["observed_new"] == 33
        assert threshold_review(case["P"], obs, .20).counts == (98379, 32, 17, 16)
        for model in ("B0", "B1", "P", "T+B1"):
            assert np.nansum(case[model]) == pytest.approx(record["models"][model]["expected_count"])
