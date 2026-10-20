"""Read-only viewer for original WildfireSpreadTS observations."""
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ember.data import BANDS


LABELS = [name.replace('_', ' ').capitalize() for name in BANDS]
LABELS[:5] = ['Satellite M11', 'Satellite I2', 'Satellite I1',
              'Vegetation index NDVI', 'Vegetation index EVI2']
LABELS[10] = 'Energy release component (ERC)'
LABELS[15] = 'Drought index (PDSI)'
LABELS[16] = 'Land cover classes'
LABELS[22] = 'Active fire detections'


def read_layer(source, band):
    """Read one band, retaining negatives and missing values; no model needed."""
    import rasterio
    from rasterio.io import MemoryFile
    from contextlib import ExitStack

    with ExitStack() as stack:
        if isinstance(source, bytes):
            memory = stack.enter_context(MemoryFile(source))
            ds = stack.enter_context(memory.open())
        else:
            ds = stack.enter_context(rasterio.open(source))
        if ds.count != len(BANDS):
            raise ValueError('Choose an original 23-band WildfireSpreadTS GeoTIFF.')
        if not 0 <= band < len(BANDS):
            raise ValueError('Unknown observation layer.')
        values = ds.read(band + 1, masked=True).astype(float).filled(np.nan)
        values[~np.isfinite(values)] = np.nan
        metadata = {'CRS': str(ds.crs), 'Columns': ds.width, 'Rows': ds.height,
                    'Bounds': tuple(ds.bounds), 'Band': band + 1}
    if band == 22:
        # Original product uses NaN for non-detections, HHMM (including 0000)
        # for detections. Absence of detection is not proof of no fire.
        finite = values[np.isfinite(values)]
        if np.any((finite < 0) | (finite > 2359) | (finite % 100 >= 60) |
                  (finite != np.floor(finite))):
            raise ValueError('Fire band is not original HHMM/NaN encoding.')
        values = np.isfinite(values).astype(float)
    return values, metadata


def layer_figure(values, band):
    categorical = band in (16, 22)
    if band == 22:
        scale = [[0, '#182c37'], [.4999, '#182c37'], [.5, '#f25435'], [1, '#f25435']]
        lower, upper = 0, 1
        bar = dict(title='Detection', tickvals=[0, 1], ticktext=['Not detected', 'Detected'])
    elif band == 16:
        # Discrete IGBP class codes; colours do not imply increasing risk.
        colours = ['#005a32', '#238b45', '#41ab5d', '#74c476', '#a1d99b',
                   '#8c510a', '#bf812d', '#dfc27d', '#f6e8c3', '#80cdc1',
                   '#35978f', '#c2a5cf', '#762a83', '#e7d4e8', '#eeeeee', '#bdbdbd', '#2166ac']
        scale = [[v, c] for i, c in enumerate(colours)
                 for v in (i / 17, (i + 1) / 17)]
        lower, upper = .5, 17.5
        bar = dict(title='Class code', tickvals=list(range(1, 18)))
    else:
        finite = values[np.isfinite(values)]
        lower, upper = (float(finite.min()), float(finite.max())) if finite.size else (0, 1)
        if lower == upper:
            lower, upper = lower - .5, upper + .5
        scale, bar = 'Viridis', dict(title='Source value', tickformat='.4g')
    fig = go.Figure(go.Heatmap(z=values, zmin=lower, zmax=upper, colorscale=scale,
        colorbar=bar, zsmooth=False, hoverongaps=False,
        hovertemplate='Column %{x}<br>Row %{y}<br>Value %{z:.6g}<extra></extra>'))
    height, width = values.shape
    fig.update_layout(title=LABELS[band], height=600,
                      margin=dict(l=20, r=20, t=60, b=30), plot_bgcolor='#edf0f2',
                      paper_bgcolor='rgba(0,0,0,0)')
    fig.update_xaxes(range=[-.5, width - .5], constrain='domain', title='Pixel column')
    fig.update_yaxes(range=[height - .5, -.5], scaleanchor='x', constrain='domain', title='Pixel row')
    return fig


def explore_observations():
    st.subheader('Explore observations')
    st.write('Open daily satellite and environmental layers before predicting. No trained model is needed.')
    uploads = st.file_uploader('Upload daily GeoTIFFs from one fire event',
                              type=['tif'], accept_multiple_files=True, key='explore_uploads')
    st.caption('One file is enough to explore. Add several dates from the same event to switch between days. These uploads do not automatically become prediction inputs.')
    folder = st.text_input('Or use an event folder on this machine', '', key='explore_folder')
    if uploads:
        names = [u.name for u in uploads]
        if len(set(names)) != len(names):
            raise ValueError('Use unique daily files from just one event.')
        sources = {u.name: u for u in uploads}
    elif folder:
        sources = {p.name: p for p in sorted(Path(folder).expanduser().glob('*.tif'))}
        if not sources:
            st.info('No .tif files found. In Codespaces, upload files from your computer above.')
            return
    else:
        st.info('Upload a YYYY-MM-DD.tif file to begin. Your original files remain unchanged.')
        return
    filename = st.select_slider('Observation date / file', options=sorted(sources)) if len(sources) > 1 else next(iter(sources))
    st.caption(f'Viewing {filename}')
    label = st.selectbox('Observation layer', LABELS, index=22)
    band = LABELS.index(label)
    source = sources[filename]
    with st.spinner('Reading selected observation layer…'):
        values, metadata = read_layer(source.getvalue() if uploads else source, band)
    if band == 22:
        st.metric('Pixels with active-fire detections', f'{int(values.sum()):,}')
        st.info('Orange = detected on this date. Dark = no detection recorded; this does not prove absence of fire. Unlike prediction maps, earlier detections are not masked here.')
    elif band == 16:
        st.caption('Discrete land-cover class codes, not probabilities. Colours distinguish categories, not risk levels.')
    else:
        finite = values[np.isfinite(values)]
        if finite.size:
            a, b, c = st.columns(3)
            a.metric('Minimum source value', f'{finite.min():.6g}')
            b.metric('Maximum source value', f'{finite.max():.6g}')
            c.metric('Missing pixels', f'{np.isnan(values).sum():,}')
        else:
            st.info('This layer has no finite observations for this date.')
        st.caption('Original stored values; no unit conversion. Colours scale independently for each selected date and layer. Compare hover values, not colours, across days. Grey gaps mean missing values.')
    if 17 <= band <= 21:
        st.warning('Forecast input layer: visible for inspection, but excluded from model features until its timing is audited.')
    st.plotly_chart(layer_figure(values, band), width='stretch')
    st.caption('Hover to inspect a pixel; use the chart controls to zoom or save an image. This is the input pixel grid, not a street map or a prediction.')
    with st.expander('File and geographic information'):
        st.json(metadata)
