"""Single-user research application. Run locally or in a private Codespace."""
from datetime import date, timedelta, datetime
from io import BytesIO
from pathlib import Path
import json
import tempfile

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ember.data import forecast_samples, prepare, load_samples, FEATURE_NAMES
from ember.pipeline import fit, run_evaluation, save_models, load_models
from ember.visuals import event_maps
from ember.case_review import threshold_review


def heatmap(grid, title, contrast=False):
    finite = grid[np.isfinite(grid)]
    maximum = float(finite.max()) if finite.size else 0.0
    upper = maximum if contrast and maximum > 0 else 1.0
    fig = go.Figure(go.Heatmap(
        z=grid, zmin=0, zmax=upper,
        colorscale=[[0, "#182c37"], [.15, "#387e86"], [.45, "#e6b65c"], [1, "#f25435"]],
        colorbar={"title": "Probability", "tickformat": ".2g"}, hoverongaps=False,
        hovertemplate="Column %{x}<br>Row %{y}<br>Value %{z:.6g}<extra></extra>"))
    fig.update_layout(title=title, height=480, margin=dict(l=20, r=20, t=55, b=25),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#edf0f2")
    height, width = grid.shape
    fig.update_yaxes(range=[height - .5, -.5], autorange=False, scaleanchor="x",
                     constrain="domain", title="Pixel row")
    fig.update_xaxes(range=[-.5, width - .5], autorange=False, constrain="domain", title="Pixel column")
    return fig


def show_maps(maps, issue_day, event, synthetic):
    st.subheader("Next-day detection map")
    target = (date.fromisoformat(issue_day) + timedelta(days=1)).isoformat()
    st.caption(f"Event: {event} · Observations through {issue_day} · Predicting {target}")
    model = st.selectbox("Prediction model", ["B1", "P", "T+B1", "B0"])
    grid = maps[model]
    valid = np.isfinite(grid)
    maximum = float(grid[valid].max()) if valid.any() else 0.0
    if maximum > 0:
        threshold = st.slider("Highlight threshold", min_value=0.0, max_value=maximum,
                              value=maximum / 2, step=maximum / 1000, format="%.8g",
                              key=f"threshold-{event}-{issue_day}-{model}-{maximum:.12g}",
                              help="Range follows this map's maximum probability. Display filter only; not a safety threshold.")
        st.caption(f"Highlighting positive probabilities at least {threshold:.6g} ({threshold * 100:.6g}%). Slider maximum: {maximum:.6g}.")
    else:
        threshold = 0.0
        st.caption("Threshold unavailable: this map has no positive probabilities.")
    highlighted = valid & (grid > 0) & (grid >= threshold)
    a, b, c = st.columns(3)
    a.metric("Eligible pixels", f"{valid.sum():,}")
    b.metric("Expected new detections", f"{np.nansum(grid):,.1f}")
    c.metric("Pixels above threshold", f"{highlighted.sum():,}")
    st.caption("Expected detections = sum of model probabilities, not burned area. Grey cells are excluded or unavailable.")
    contrast = st.radio("Probability colour scale", ["Reveal low probabilities", "Fixed 0–1"], horizontal=True)
    if valid.any():
        st.caption(f"Actual probability range: {grid[valid].min():.6g} to {grid[valid].max():.6g}. Colour scaling changes display only, not predictions.")
        if np.max(grid[valid]) == 0:
            if model == "P" and not np.any(maps["Active on issue day"] == 1):
                st.info("P predicts zero everywhere because this issue day has no active fire detections. P spreads from an existing active source; it cannot predict a new ignition. The map is displaying the model output correctly.")
            elif model == "B0":
                st.info("B0 predicts zero for every previously undetected pixel by definition. Its uniform map is expected.")
            else:
                st.info("All eligible probabilities are zero for this model and day; the map is not missing.")
        elif not np.any(grid[valid] >= threshold):
            st.info("No pixels reach the selected threshold. Lower it to highlight smaller probabilities; a uniform highlight is not a missing map.")
    else:
        st.info("No eligible pixels are available in this frame.")
    review = None
    if "Observed next day" in maps:
        review = threshold_review(grid, maps["Observed next day"], threshold)
        tn, fp, fn, tp = review.counts
        precision = f"{review.precision:.1%}" if review.precision is not None else "undefined (no pixels flagged)"
        recall = f"{review.recall:.1%}" if review.recall is not None else "undefined (no new detections observed)"
        st.markdown("**Threshold results for this event and day**")
        st.write(f"{tp:,} hits · {fp:,} false alarms · {fn:,} missed detections · {tn:,} correct negatives")
        st.caption(f"Precision {precision} · Recall {recall}. Only eligible pixels enter these counts. "
                   "Changing the slider leaves the full-year validation scores unchanged.")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(heatmap(grid, f"{model} · probability", contrast == "Reveal low probabilities"), width="stretch")
    with right:
        layer = st.selectbox("Compare with", ["Threshold highlight", "Active on issue day"] +
                             (["Observed next day", "Hits and misses"] if review is not None else []))
        if layer == "Hits and misses":
            figure = heatmap(review.outcomes, layer)
            labels = ["Correct negative", "False alarm", "Missed", "Hit"]
            colors = ["#263840", "#dfb44e", "#d26555", "#41b3a5"]
            scale = [(v, color) for j, color in enumerate(colors) for v in (j/4, (j+1)/4)]
            figure.update_traces(zmin=-.5, zmax=3.5, colorscale=scale,
                                 colorbar=dict(title="Outcome", tickmode="array", tickvals=list(range(4)),
                                               ticktext=labels),
                                 hovertemplate="Column %{x}<br>Row %{y}<br>Outcome code %{z:.0f}<extra></extra>")
            st.caption("Hover codes: 0 correct negative · 1 false alarm · 2 missed · 3 hit. Grey gaps are excluded.")
        else:
            other = np.where(valid, highlighted.astype(float), np.nan) if layer == "Threshold highlight" else maps[layer]
            figure = heatmap(other, layer)
            figure.data[0].colorbar.title.text = "0 = no / 1 = yes"
        st.plotly_chart(figure, width="stretch")
    st.caption("Maps use the input pixel grid, not street-map coordinates. Observed next-day detections are shown only for retrospective evaluation.")
    data = BytesIO()
    np.savez_compressed(data, **maps, issue_day=issue_day, target_day=target,
                        fire_id=event, synthetic=synthetic)
    st.download_button("Download probability maps (.npz)", data.getvalue(),
                       file_name="ember-maps.npz", mime="application/octet-stream")


def comparison(metrics, synthetic):
    st.subheader("Model comparison")
    st.caption("Average precision: higher is better. Brier error: lower is better. All models use the same eligible pixels.")
    approximate = any(m.get("ap_method", "").startswith("quantized") for m in metrics.values())
    ap_title = "Average precision (approximate) ↑" if approximate else "Average precision ↑"
    counts = next(iter(metrics.values()))
    prevalence = counts.get("prevalence")
    if prevalence is not None:
        st.info(f"New detections occur in {prevalence:.3%} of eligible pixel-days. A constant-score baseline has AP {prevalence:.6g}. AP summarises precision across recall levels; it is not accuracy or precision at the map's highlight threshold.")
    cols = st.columns(2)
    for col, key, title in zip(cols, ["ap", "brier"], [ap_title, "Brier error ↓"]):
        names = list(metrics)
        values = [metrics[n][key] for n in names]
        fig = go.Figure(go.Bar(x=names, y=values, text=["N/A" if v is None else f"{v:.5g}" for v in values], textposition="outside", cliponaxis=False, hovertemplate="%{x}<br>Value %{y:.6g}<extra></extra>", marker_color=["#91a49b", "#c65332", "#dba94b", "#277b77"]))
        intervals = [metrics[n].get("bootstrap", {}).get(key, {}).get("ci95") for n in names]
        if all(ci is not None for ci in intervals) and all(v is not None for v in values):
            fig.update_traces(error_y=dict(type="data", symmetric=False,
                array=[max(0, ci[1] - v) for ci, v in zip(intervals, values)],
                arrayminus=[max(0, v - ci[0]) for ci, v in zip(intervals, values)], color="#203832"))
        fig.update_layout(title=title, height=340, margin=dict(l=20, r=20, t=55, b=20),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        col.plotly_chart(fig, width="stretch")
    st.caption("An absent AP bar means there were no positive detections. Error bars show 95% whole-fire bootstrap intervals where available; these and sample counts are included in the report.")
    st.download_button("Download evaluation report", json.dumps({"synthetic": synthetic, "metrics": metrics}, indent=2),
                       file_name="ember-evaluation.json", mime="application/json")


def trusted_models(folder, confirmed):
    if not confirmed:
        raise ValueError("Confirm that you created or trust the model before loading it.")
    models = load_models(Path(folder).expanduser())
    if models.get("schema") != 1 or tuple(models.get("features", ())) != FEATURE_NAMES:
        raise ValueError("This model is incompatible with the current input schema.")
    return models


def save_observation_uploads(uploads, directory):
    """Accept only unique original daily filenames; never use uploaded paths."""
    if len(uploads) < 2:
        raise ValueError("Upload at least two daily GeoTIFFs from the same event.")
    names = set()
    for upload in uploads:
        name = upload.name
        if Path(name).name != name or "/" in name or "\\" in name or not name.endswith(".tif"):
            raise ValueError("Use original YYYY-MM-DD.tif filenames without folder paths.")
        try:
            day = date.fromisoformat(name[:-4])
        except ValueError as exc:
            raise ValueError("Use original YYYY-MM-DD.tif filenames.") from exc
        if day.isoformat() + ".tif" != name or name in names:
            raise ValueError("Use one unique YYYY-MM-DD.tif file per day from the same event.")
        names.add(name)
    for upload in uploads:
        (directory / upload.name).write_bytes(upload.getvalue())


def main():
    st.set_page_config(page_title="EMBER · Fire research", page_icon="🔥", layout="wide")
    st.markdown("<style>.block-container{max-width:1450px;padding-top:2rem}h1{letter-spacing:-.04em}div[data-testid='stMetric']{background:#eeebe4;padding:18px;border-radius:12px;color:#203832;border-top:3px solid #c65332}</style>", unsafe_allow_html=True)
    st.sidebar.title("🔥 EMBER")
    st.sidebar.caption("Environmental Model for\nBurn Evaluation and Risk")
    local_file = Path(".ember-local.json")
    local = json.loads(local_file.read_text()) if local_file.exists() else {}
    model_default = local.get("model_folder", "models/real-20261019")
    raw_default = local.get("raw_folder", "data/raw")
    mode = st.sidebar.radio("Workspace", ["Saved validation", "Explore observations", "Predict from observations", "Train & validate", "Help"], key="real_workspace")
    st.sidebar.divider()
    st.sidebar.caption("Research software · next-day new active-fire detections. Not an operational warning system.")
    st.title("Wildfire prediction workspace")
    st.sidebar.link_button("Dataset on GitHub", "https://github.com/drantya671/EMBER/releases")
    st.sidebar.link_button("Dataset upload status", "https://github.com/drantya671/EMBER/actions/workflows/publish-dataset.yml")
    st.sidebar.caption("The trained checkpoint and saved results ship with the app. Full observations are separate release downloads.")
    try:
        if mode == "Saved validation":
            folder = st.text_input("Completed model run folder", model_default)
            report_path = Path(folder) / "validation.json"
            if report_path.exists():
                result = json.loads(report_path.read_text())
                if result.get("synthetic") is not False or result.get("split") != "validation":
                    raise ValueError("This workspace requires a real-data validation report.")
                st.info("REAL DATA · 2020 validation. Model selection uses these results; 2021 remains untouched.")
                st.caption(result.get("scope", "Validation dataset"))
                st.caption(result.get("note", ""))
                counts = next(iter(result["metrics"].values()))
                st.caption(f"Evaluated {counts.get('fires', '?')} fire events · {counts.get('pixels', 0):,} eligible pixel-days · {counts.get('positives', 0):,} new detections.")
                st.caption("B0 · persistence baseline  |  B1 · logistic model  |  P · stochastic spread  |  T+B1 · growth-adjusted logistic model")
                comparison(result["metrics"], result.get("synthetic", False))
                cases = {"Active spread case": ("validation-active-example.npz",
                             "First qualifying 2020 event/day in sorted event and date order with an active "
                             "source and an observed new detection the next day. Selected to illustrate the "
                             "controls. Use the full-year scores above to compare models."),
                         "First validation day": ("validation-example.npz",
                             "First event/day in the validation traversal, selected before scoring.")}
                available = [label for label, (filename, _) in cases.items() if (Path(folder)/filename).is_file()]
                if available:
                    case = st.radio("Validation example", available, horizontal=True) if len(available) > 1 else available[0]
                    filename, description = cases[case]
                    st.caption(description)
                    with np.load(Path(folder)/filename, allow_pickle=False) as a:
                        maps = {k:a[k] for k in ["B0","B1","P","T+B1","Observed next day","Active on issue day"]}
                        show_maps(maps,str(a["issue_day"]),str(a["fire_id"]),False)
            else:
                st.info("No completed validation report yet. Training progress appears below when available.")
                status_path = Path(folder) / "status.json"
                if status_path.exists():
                    status = json.loads(status_path.read_text())
                    st.write("Current stage:", status.get("phase", "unknown"))
                    if "event" in status:
                        st.progress(status["event"]/status["events"], text=f"Event {status['event']} of {status['events']} for {status['year']}")
                    if "error" in status:
                        st.error(status["error"])
                st.button("Refresh progress")
        elif mode == "Explore observations":
            from ember.observations import explore_observations
            explore_observations()
        elif mode == "Predict from observations":
            st.warning("Real-input research prediction. A trained model and at least two daily, original 23-band GeoTIFFs are required. Supply only observations available through the issue day.")
            uploads = st.file_uploader("Or upload daily observations from your computer", type=["tif"], accept_multiple_files=True,
                                       help="Original YYYY-MM-DD.tif files from ONE event, all available history through the issue day. Uploads take precedence over the folder below.")
            st.caption("In Codespaces, folder paths refer to the remote Codespace. Files on your Windows computer must be uploaded or copied there first. Include at least two days and all available earlier event history.")
            with st.form("forecast_inputs"):
                model_path = st.text_input("Trained model folder", model_default)
                event_path = st.text_input("Event observations folder", local.get("event_folder", "data/raw/2020/fire_23654679"))
                trust = st.checkbox("I created or trust this model file", help="Models use Python pickle; loading an untrusted model can execute code.")
                submit = st.form_submit_button("Generate prediction", type="primary")
            if submit:
                st.session_state.pop("forecast", None)
                with st.spinner("Reading observations and predicting…"):
                    models = trusted_models(model_path, trust)
                    if uploads:
                        with tempfile.TemporaryDirectory(prefix="ember-observations-") as temporary:
                            event_dir = Path(temporary) / "uploaded-event"
                            event_dir.mkdir()
                            save_observation_uploads(uploads, event_dir)
                            tiles = list(forecast_samples(event_dir))
                        event_path = "Uploaded observations (" + str(len(uploads)) + " daily files)"
                    else:
                        event_dir = Path(event_path).expanduser()
                        if not event_dir.is_dir() or len(list(event_dir.glob("*.tif"))) < 2:
                            raise ValueError(f"Found fewer than two daily .tif files in {event_dir.resolve()}. Upload original daily files above, or copy the event folder to this machine. A Git clone includes the model, not raw observations.")
                        tiles = list(forecast_samples(event_dir))
                    maps = event_maps(models, tiles, observed=False)
                    st.session_state.forecast = (maps, tiles[0].day, tiles[0].fire_id, model_path, event_path)
            if "forecast" in st.session_state:
                maps, day, event, source_model, source_event = st.session_state.forecast
                st.caption(f"Displayed run: model {source_model} · observations {source_event}. Submit again to apply changed paths.")
                show_maps(maps, day, event, False)
        elif mode == "Train & validate":
            with st.expander("How training and validation work", expanded=True):
                st.markdown((Path(__file__).resolve().parents[2] / "docs/APP_GUIDE.md").read_text(encoding="utf-8"))
            st.info("Use original WildfireSpreadTS data: 2018/2019 for training and 2020 for validation. The protected 2021 final test remains in the CLI workflow.")
            st.caption("Paths refer to the machine running this app (your Codespace when launched there). Start with a small, clearly labelled engineering subset; full data needs substantial disk, RAM and time.")
            with st.expander("1 · Prepare extracted GeoTIFFs"):
                with st.form("prepare"):
                    raw = st.text_input("Extracted data folder", raw_default)
                    prepared = st.text_input("New, empty prepared-data folder", "data/prepared")
                    prep = st.form_submit_button("Prepare 2018–2020")
                if prep:
                    with st.spinner("Preparing daily samples…"):
                        count = prepare(Path(raw).expanduser(), Path(prepared).expanduser())
                    st.success(f"Prepared {count:,} tiles in {prepared}.")
            with st.form("train"):
                data_path = st.text_input("Prepared data", "data/prepared")
                out = st.text_input("New model folder", "runs/model-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
                pixels = st.number_input("Maximum training pixels", min_value=100, max_value=5000000, value=150000, step=1000)
                train = st.form_submit_button("Train models & validate", type="primary")
            if train:
                st.session_state.pop("validation", None)
                if Path(out).exists() and any(Path(out).iterdir()):
                    raise ValueError("Choose a new empty model folder to preserve earlier experiments.")
                with st.spinner("Training on 2018/2019, then validating on 2020…"):
                    models = fit(load_samples(Path(data_path), "train"), max_pixels=int(pixels))
                    save_models(models, out)
                    metrics = run_evaluation(models, load_samples(Path(data_path), "validation"), bootstrap=200)
                    result = {"synthetic": False, "split": "validation", "metrics": metrics}
                    (Path(out) / "validation.json").write_text(json.dumps(result, indent=2, allow_nan=False))
                    st.session_state.validation = (out, metrics)
            if "validation" in st.session_state:
                folder, metrics = st.session_state.validation
                st.success(f"Model saved in {folder}. Use this folder on the prediction page.")
                comparison(metrics, False)
        else:
            st.subheader("Your first run")
            st.write("Start with Saved validation to inspect measured 2020 results and real observation maps. Predict from observations uses the included trained model and an original GeoTIFF event folder. The interface does not generate synthetic data.")
            st.subheader("Do I need the dataset?")
            st.write("Viewing the included validation results needs no large dataset download. New predictions need the relevant event observations. Retraining requires the full training partitions.")
            st.link_button("Open WildfireSpreadTS dataset", "https://zenodo.org/records/8006177")
            st.write("The original archive is about 48.4 GB compressed. Extract it into year/event/date.tif folders. It belongs on the app's machine, not necessarily on your laptop. The app does not automatically download it.")
            st.subheader("What am I looking at?")
            st.write("B1 learns from environmental features. P models an effective stochastic front. T+B1 adjusts B1 probabilities using predicted whole-event growth. B0 is the all-zero reference for previously undetected pixels.")
            st.write("Grey pixels are outside the candidate mask. A probability is a model estimate, not certainty. New detections are not the same thing as newly burned area. These models have not been validated for public safety decisions.")
            st.subheader("Why isn't .venv on GitHub?")
            st.write("It is a disposable installation of Python packages with machine-specific paths. Commit code and pyproject.toml; recreate .venv on each machine. The included trained checkpoint is tracked in models/. Keep large raw data and newly generated runs outside ordinary Git commits.")
    except (ValueError, OSError, KeyError, ImportError) as exc:
        st.error(f"Could not complete this step: {exc}")
        st.caption("Check the folder paths, installed geo dependencies, and original data format. Previously saved runs are preserved.")


if __name__ == "__main__":
    main()

