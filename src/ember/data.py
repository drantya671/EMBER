"""Causal labels, fixed tiles and a strict WildfireSpreadTS GeoTIFF reader."""
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
import json
import re

import numpy as np
from scipy.ndimage import distance_transform_edt

BANDS = (
    "M11", "I2", "I1", "NDVI", "EVI2", "precipitation", "wind_speed",
    "wind_direction", "minimum_temperature", "maximum_temperature", "ERC",
    "specific_humidity", "slope", "aspect", "elevation", "PDSI", "landcover",
    "forecast_precipitation", "forecast_wind_speed", "forecast_wind_direction",
    "forecast_temperature", "forecast_specific_humidity", "active_fire",
)
# Forecast channels deliberately excluded until their issue/valid time is audited.
CONTINUOUS = (0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 14, 15)
FEATURE_NAMES = tuple(BANDS[i] for i in CONTINUOUS) + (
    "wind_sin", "wind_cos", "aspect_sin", "aspect_cos",
) + tuple(f"landcover_{i}" for i in range(1, 18)) + (
    "distance_m", "has_active_fire", "wind_toward_ms", "upslope",
)
DISTANCE_COLUMN = FEATURE_NAMES.index("distance_m")


def split_year(year):
    if year in (2018, 2019):
        return "train"
    if year == 2020:
        return "validation"
    if year == 2021:
        return "test"
    raise ValueError(f"Unsupported year: {year}")


@dataclass
class Sample:
    fire_id: str
    year: int
    day: str
    tile: str
    x: np.ndarray                 # H,W,F, features known at issue time
    y: np.ndarray                 # H,W new detection on next observed day
    eligible: np.ndarray          # H,W, excludes prior detections / explicit unknowns
    distance: np.ndarray
    today: np.ndarray
    growth_today: float            # whole-event count, never per tile
    growth_next: float

    @property
    def split(self):
        return split_year(self.year)


def new_detection_target(history, tomorrow, valid=None):
    history = np.asarray(history, dtype=bool)
    tomorrow = np.asarray(tomorrow, dtype=bool)
    if history.ndim != 3 or history.shape[0] == 0 or history.shape[1:] != tomorrow.shape:
        raise ValueError("history must be nonempty T,H,W and tomorrow must be H,W")
    eligible = ~history.any(axis=0)
    if valid is not None:
        valid = np.asarray(valid, dtype=bool)
        if valid.shape != tomorrow.shape:
            raise ValueError("valid must match tomorrow")
        eligible &= valid
    return tomorrow & eligible, eligible


def geometry(active, pixel_size):
    """Distance and east/north unit vectors from nearest active source on full frame."""
    active = np.asarray(active, dtype=bool)
    if active.ndim != 2 or len(pixel_size) != 2 or np.any(np.asarray(pixel_size) <= 0):
        raise ValueError("Need a 2D map and positive (north-south, east-west) spacing")
    if not active.any():
        return np.full(active.shape, np.inf), np.zeros(active.shape), np.zeros(active.shape)
    d, nearest = distance_transform_edt(~active, sampling=pixel_size, return_indices=True)
    row, col = np.indices(active.shape)
    east = (col - nearest[1]) * pixel_size[1]
    north = -(row - nearest[0]) * pixel_size[0]
    denominator = np.where(d > 0, d, 1)
    return d, east / denominator, north / denominator


def features(frame, active, pixel_size):
    frame = np.asarray(frame, dtype=float)
    if frame.ndim != 3 or frame.shape[0] != 23 or frame.shape[1:] != active.shape:
        raise ValueError("Expected raw WildfireSpreadTS bands with shape 23,H,W")
    d, east, north = geometry(active, pixel_size)
    wd = np.deg2rad(frame[7])
    aspect = np.deg2rad(frame[13])
    # GRIDMET meteorological wind direction is where wind comes FROM.
    toward = np.maximum(0, -frame[6] * (np.sin(wd) * east + np.cos(wd) * north))
    # Aspect is downslope azimuth; reverse it for the uphill direction.
    uphill = np.maximum(0, -np.tan(np.deg2rad(frame[12])) *
                        (np.sin(aspect) * east + np.cos(aspect) * north))
    cover = frame[16]
    layers = [frame[i] for i in CONTINUOUS]
    layers += [np.sin(wd), np.cos(wd), np.sin(aspect), np.cos(aspect)]
    layers += [(cover == i).astype(float) for i in range(1, 18)]
    layers += [np.where(np.isfinite(d), d, np.nan),
               np.full(active.shape, float(active.any())), toward, uphill]
    x = np.stack(layers, axis=-1)
    x[~np.isfinite(x)] = np.nan
    return x.astype(np.float32), d


def tile_slices(shape, size=128):
    if not isinstance(size, int) or size < 1:
        raise ValueError("tile size must be a positive integer")
    for row in range(0, shape[0], size):
        for col in range(0, shape[1], size):
            yield f"r{row}_c{col}", (slice(row, row + size), slice(col, col + size))


def samples_from_frames(fire_id, year, dates, frames, pixel_size=(375., 375.), tile_size=128):
    """Stream (ISO date, raw 23-band frame) sequences; only hold adjacent days.

    NaN in the published fire band means no detection, NOT a known clear-sky
    observation. These are noisy detection labels, not physical negatives.
    Midnight detections (HHMM=0) are retained by testing finiteness.
    """
    split_year(year)
    previous = None
    seen = None
    last_day = None
    for day, frame in zip(dates, frames, strict=True):
        current_day = date.fromisoformat(day)
        if current_day.year > year:
            raise ValueError("Event extends into a later split year; quarantine this event")
        if last_day is not None and current_day <= last_day:
            raise ValueError("Dates must be unique and strictly increasing")
        frame = np.asarray(frame)
        if frame.ndim != 3 or frame.shape[0] != 23:
            raise ValueError("Expected 23 raw bands")
        fire_time = frame[-1]
        finite = np.isfinite(fire_time)
        if np.any(finite & ((fire_time < 0) | (fire_time > 2359) | (fire_time % 100 >= 60))):
            raise ValueError("Raw active-fire band must be HHMM with NaN for no detection")
        active = finite
        if seen is None:
            seen = np.zeros(active.shape, bool)
        if active.shape != seen.shape:
            raise ValueError("Event grid changed between days")
        growth = int((active & ~seen).sum())
        # Some original 2018 events include December 2017 context. Preserve that
        # history for the candidate mask, but never emit pre-split issue dates.
        if previous is not None and last_day.year == year and current_day - last_day == timedelta(days=1):
            prev_frame, prev_active, prev_seen, prev_growth = previous
            target = active & ~prev_seen
            eligible = ~prev_seen
            x, d = features(prev_frame, prev_active, pixel_size)
            for tile, sl in tile_slices(active.shape, tile_size):
                yield Sample(fire_id, year, last_day.isoformat(), tile,
                             x[sl], target[sl], eligible[sl], d[sl], prev_active[sl],
                             prev_growth, growth)
        seen |= active
        previous = (frame, active, seen.copy(), growth)
        last_day = current_day


def _pixel_size(ds):
    t = ds.transform
    if ds.crs is None or t.b != 0 or t.d != 0 or t.a <= 0 or t.e >= 0:
        raise ValueError("Require a north-up georeferenced grid")
    if ds.crs.is_projected:
        factor = ds.crs.linear_units_factor[1]
        return abs(t.e) * factor, t.a * factor
    if ds.crs.to_epsg() != 4326:
        raise ValueError("Geographic grids must be EPSG:4326; reproject other CRSs explicitly")
    # Local spherical approximation for this ~1-degree event extent; no degree/metre mix.
    latitude = (ds.bounds.bottom + ds.bounds.top) / 2
    return abs(t.e) * 111195.08, t.a * 111195.08 * np.cos(np.deg2rad(latitude))


def read_event(folder):
    import rasterio
    files = sorted(Path(folder).glob("*.tif"))
    if len(files) < 2:
        raise ValueError(f"Need at least two GeoTIFFs in {folder}")
    dates = []
    for file in files:
        match = re.match(r"(\d{4}-\d{2}-\d{2})(?:_|\.|$)", file.name)
        if not match:
            raise ValueError(f"Date missing in filename: {file.name}")
        dates.append(match[1])
    with rasterio.open(files[0]) as ds:
        grid = (ds.crs, ds.transform, ds.shape)
        spacing = _pixel_size(ds)

    def frames():
        for file in files:
            with rasterio.open(file) as ds:
                if ds.count != 23 or (ds.crs, ds.transform, ds.shape) != grid:
                    raise ValueError(f"Band count or spatial alignment differs: {file}")
                data = ds.read().astype(np.float32)
                # The original product encodes nondetections as NaN; do not silently
                # guess whether zeros in a modified/binarized product mean midnight.
                if not np.isnan(data[-1]).any():
                    raise ValueError("Expected original NaN/HHMM fire encoding; verify source product")
                if ds.nodata is not None and np.isfinite(ds.nodata):
                    raise ValueError("Finite nodata encoding is unsupported; verify source product")
                yield data
    return dates, frames(), spacing


def forecast_samples(folder, tile_size=128):
    """Build inputs at the last supplied day, without requiring tomorrow's labels."""
    dates, frames, spacing = read_event(folder)
    seen = None
    last_day = None
    for day, frame in zip(dates, frames, strict=True):
        current = date.fromisoformat(day)
        if last_day is not None and current <= last_day:
            raise ValueError("Dates must be unique and increasing")
        fire_time = frame[-1]
        active = np.isfinite(fire_time)
        if np.any(active & ((fire_time < 0) | (fire_time > 2359) | (fire_time % 100 >= 60))):
            raise ValueError("Invalid HHMM fire time")
        if seen is None:
            seen = np.zeros(active.shape, bool)
        growth = int((active & ~seen).sum())
        seen |= active
        last_day = current
    x, d = features(frame, active, spacing)
    for tile, sl in tile_slices(active.shape, tile_size):
        yield Sample(Path(folder).name, last_day.year, last_day.isoformat(), tile,
                     x[sl], np.zeros(active[sl].shape, bool), ~seen[sl], d[sl], active[sl], growth, 0)


def prepare(raw, out, tile_size=128, years=(2018, 2019, 2020)):
    """Write one compressed sample per tile. Test year is opt-in, even for preparation."""
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output must be empty to prevent mixing stale samples")
    out.mkdir(parents=True, exist_ok=True)
    count = 0
    manifest = []
    ids = set()
    for year in years:
        split_year(year)
        year_dir = Path(raw) / str(year)
        if not year_dir.is_dir():
            raise ValueError(f"Missing year directory: {year_dir}")
        for folder in sorted(year_dir.iterdir()):
            if not folder.is_dir():
                continue
            if folder.name in ids:
                raise ValueError("Duplicate event ID across years: resolve before splitting")
            ids.add(folder.name)
            dates, frames, spacing = read_event(folder)
            for s in samples_from_frames(folder.name, year, dates, frames, spacing, tile_size):
                path = out / f"{count:08d}.npz"
                np.savez_compressed(path, x=s.x, y=s.y, eligible=s.eligible,
                                    distance=s.distance, today=s.today)
                manifest.append({"file": path.name, "fire_id": s.fire_id, "year": year,
                                 "day": s.day, "tile": s.tile, "growth_today": s.growth_today,
                                 "growth_next": s.growth_next})
                count += 1
    if not count:
        raise ValueError("No consecutive daily samples found")
    (out / "manifest.json").write_text(json.dumps({"schema": 1, "features": FEATURE_NAMES,
        "label": "new_detection_since_record_start", "samples": manifest}, indent=2))
    return count


def load_samples(root, split=None):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["schema"] != 1 or tuple(manifest["features"]) != FEATURE_NAMES:
        raise ValueError("Prepared-data schema does not match this version")
    event_splits = {}
    seen = set()
    for row in manifest["samples"]:
        partition = split_year(row["year"])
        key = (row["fire_id"], row["day"], row["tile"])
        if key in seen:
            raise ValueError("Duplicate fire/day/tile")
        seen.add(key)
        old = event_splits.setdefault(row["fire_id"], partition)
        if old != partition:
            raise ValueError("Same event appears in multiple splits")
        if split is not None and partition != split:
            continue
        file = (root / row["file"]).resolve()
        if not file.is_relative_to(root.resolve()):
            raise ValueError("Sample path escapes data directory")
        with np.load(file, allow_pickle=False) as a:
            yield Sample(**{k: row[k] for k in ("fire_id", "year", "day", "tile", "growth_today", "growth_next")},
                         **{k: a[k] for k in ("x", "y", "eligible", "distance", "today")})
