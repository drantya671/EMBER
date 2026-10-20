import numpy as np
import pytest

from ember.observations import read_layer, layer_figure


def test_original_layers_and_midnight_detection():
    rasterio = pytest.importorskip('rasterio')
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin
    data = np.zeros((23, 2, 3), dtype='float32')
    data[3] = [[-.5, 0, .7], [np.nan, .2, .3]]
    data[22] = [[np.nan, 0, 1234], [np.nan, np.nan, np.nan]]
    with MemoryFile() as memory:
        with memory.open(driver='GTiff', width=3, height=2, count=23,
                         dtype='float32', crs='EPSG:4326',
                         transform=from_origin(-120, 40, .01, .01)) as ds:
            ds.write(data)
        payload = memory.read()
    vegetation, metadata = read_layer(payload, 3)
    assert vegetation[0, 0] == -.5
    assert np.isnan(vegetation[1, 0])
    assert metadata['Band'] == 4
    fires, _ = read_layer(payload, 22)
    np.testing.assert_array_equal(fires, [[0, 1, 1], [0, 0, 0]])
    figure = layer_figure(vegetation, 3)
    assert figure.data[0].zmin == -.5
    assert tuple(figure.layout.yaxis.range) == (1.5, -.5)


def test_explorer_empty_state():
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(Path(__file__).parents[1] / 'app.py'), default_timeout=60).run()
    app.sidebar.radio[0].set_value('Explore observations').run()
    assert not app.exception
    assert any('Upload a YYYY-MM-DD.tif' in item.value for item in app.info)
