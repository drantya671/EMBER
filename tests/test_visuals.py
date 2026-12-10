import numpy as np
import pytest
from ember.synthetic import demo_samples
from ember.pipeline import fit, predict_day
from ember.visuals import event_maps


@pytest.fixture(scope="module")
def visual_case():
    samples = list(demo_samples(42))
    models = fit(s for s in samples if s.split == "train")
    validation = [s for s in samples if s.split == "validation"]
    first = validation[0]
    tiles = [s for s in validation if (s.fire_id, s.day) == (first.fire_id, first.day)]
    return models, tiles


def test_map_coordinates_and_count_conservation(visual_case):
    models, tiles = visual_case
    maps = event_maps(models, tiles)
    _, predictions = predict_day(models, tiles)
    for name in predictions:
        assert maps[name].shape == (32, 32)
        assert np.nansum(maps[name]) == pytest.approx(predictions[name].sum())
    for s in tiles:
        r, c = (int(v[1:]) for v in s.tile.split("_"))
        region = np.s_[r:r+s.y.shape[0], c:c+s.y.shape[1]]
        np.testing.assert_array_equal(np.isfinite(maps["B1"][region]), s.eligible)
        np.testing.assert_array_equal(maps["Active on issue day"][region], s.today)
        np.testing.assert_array_equal(maps["Observed next day"][region][s.eligible], s.y[s.eligible])


def test_forecast_never_exposes_dummy_future_labels(visual_case):
    models, tiles = visual_case
    assert "Observed next day" not in event_maps(models, tiles, observed=False)


def test_app_real_default_and_prediction_error():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from pathlib import Path
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert app.sidebar.radio[0].value == "Saved validation"
    assert "Explore demo" not in app.sidebar.radio[0].options
    assert any("REAL DATA" in info.value for info in app.info)
    assert len(app.metric) == 3
    cases = next(r for r in app.radio if r.label == "Validation example")
    assert cases.value == "Active spread case"
    app.selectbox[1].select("Hits and misses").run()
    assert not app.exception
    assert any("Recall" in c.value for c in app.caption)
    next(r for r in app.radio if r.label == "Validation example").set_value("First validation day").run()
    app.selectbox[0].select("P").run()
    assert not app.slider  # P has no active source in the saved example.
    assert any("no active fire detections" in info.value for info in app.info)
    app.selectbox[0].select("B1").run()
    assert 0 < app.slider[0].max < .001
    app.slider[0].set_value(app.slider[0].max / 4).run()
    assert not app.exception
    app.sidebar.radio[0].set_value("Predict from observations").run()
    app.button[0].click().run()
    assert not app.exception
    assert "trust" in app.error[0].value
    app.sidebar.radio[0].set_value("Help").run()
    assert not app.exception


def test_app_prediction_with_geotiffs(tmp_path, visual_case):
    pytest.importorskip("streamlit")
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin
    from streamlit.testing.v1 import AppTest
    from pathlib import Path
    from ember.pipeline import save_models
    models, _ = visual_case
    model_dir = tmp_path / "model"
    save_models(models, model_dir)
    event_dir = tmp_path / "event"
    event_dir.mkdir()
    for day in (1, 2):
        frame = np.zeros((23, 5, 7), dtype=np.float32)
        frame[16] = 10
        frame[-1] = np.nan
        frame[-1, 2, :day] = 1200
        with rasterio.open(event_dir / f"2020-07-0{day}.tif", "w", driver="GTiff",
                           height=5, width=7, count=23, dtype="float32", crs="EPSG:32611",
                           transform=from_origin(300000, 4000000, 375, 375)) as ds:
            ds.write(frame)
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=60).run()
    app.sidebar.radio[0].set_value("Predict from observations").run()
    app.text_input[0].set_value(str(model_dir))
    app.text_input[1].set_value(str(event_dir))
    app.checkbox[0].check()
    app.button[0].click().run()
    assert not app.exception
    assert not app.error
    assert len(app.metric) == 3
    assert "Observed next day" not in app.selectbox[1].options
    assert any("2020-07-03" in c.value for c in app.caption)


def test_heatmap_preserves_bounds_and_low_probabilities():
    from ember.dashboard import heatmap
    grid = np.array([[0., .0002, np.nan], [.001, .002, 0.]])
    for contrast in [False, True]:
        fig = heatmap(grid, 'test', contrast=contrast)
        assert tuple(fig.layout.xaxis.range) == (-.5, 2.5)
        assert tuple(fig.layout.yaxis.range) == (1.5, -.5)
        assert fig.layout.yaxis.constrain == 'domain'
        assert fig.data[0].zmax == (.002 if contrast else 1)
        np.testing.assert_equal(fig.data[0].z, grid)
    assert heatmap(np.zeros((2, 3)), 'B0', True).data[0].zmax == 1


def test_uploaded_observations_validate_names(tmp_path):
    from ember.dashboard import save_observation_uploads
    from io import BytesIO
    def upload(name):
        f = BytesIO(b'example'); f.name = name; return f
    with pytest.raises(ValueError, match='at least two'):
        save_observation_uploads([upload('2020-01-01.tif')], tmp_path)
    with pytest.raises(ValueError):
        save_observation_uploads([upload('../2020-01-01.tif'), upload('2020-01-02.tif')], tmp_path)
    with pytest.raises(ValueError, match='unique'):
        save_observation_uploads([upload('2020-01-01.tif'), upload('2020-01-01.tif')], tmp_path)
    save_observation_uploads([upload('2020-01-01.tif'), upload('2020-01-02.tif')], tmp_path)
    assert len(list(tmp_path.glob('*.tif'))) == 2

