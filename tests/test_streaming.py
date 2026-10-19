import numpy as np
import pytest
from sklearn.metrics import average_precision_score
from ember.streaming import StreamingEvaluation, probability_bins, histogram_ap
from ember.data import samples_from_frames


def test_streaming_matches_quantized_ap_and_exact_brier():
    rng = np.random.default_rng(4)
    y = rng.random(3000) < .1
    p = rng.random(3000)
    stream = StreamingEvaluation()
    for i in range(3):
        sl = slice(i*1000,(i+1)*1000)
        stream.add(str(i),y[sl],{"B1":p[sl],"B0":np.zeros(1000)})
    result = stream.report(bootstrap=5)
    assert result["B1"]["ap"] == pytest.approx(average_precision_score(y,probability_bins(p)))
    assert result["B1"]["brier"] == pytest.approx(np.mean((p-y)**2))
    assert result["B0"]["ap"] == pytest.approx(y.mean())
    assert result["B1"]["pixels"] == 3000
    assert result["B1"]["fires"] == 3
    assert result["B1"]["bootstrap"]["ap"]["valid_replicates"] == 5


def test_histogram_no_positives_and_tied_predictions():
    assert np.isnan(histogram_ap([0,0],[2,4]))
    assert histogram_ap([1,1],[2,2]) == .5
    assert np.all(np.diff(probability_bins([0,1e-10,.1,.5,.9,1])) > 0)


def test_previous_year_history_excludes_old_detections():
    frames=[]
    for day in range(3):
        frame=np.zeros((23,3,3),dtype=np.float32)
        frame[-1]=np.nan
        if day in (0,2):
            frame[-1,1,1]=1200
        frames.append(frame)
    samples=list(samples_from_frames("event",2018,["2017-12-31","2018-01-01","2018-01-02"],frames))
    assert len(samples)==1
    assert samples[0].day=="2018-01-01"
    assert not samples[0].eligible[1,1]
    assert not samples[0].y.any()
    with pytest.raises(ValueError,match="later split"):
        list(samples_from_frames("event",2018,["2018-12-31","2019-01-01"],frames[:2]))
