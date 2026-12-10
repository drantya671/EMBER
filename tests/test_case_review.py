import numpy as np
import pytest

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
