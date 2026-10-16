"""Small deterministic synthetic fixture, never advertised as benchmark data."""
from datetime import date, timedelta
import numpy as np
from .data import samples_from_frames


def demo_samples(seed=42):
    rng = np.random.default_rng(seed)
    for year in (2018, 2019, 2020):
        for event in range(3):
            yy, xx = np.indices((32, 32))
            cy, cx = rng.integers(12, 20, size=2)
            distance = np.hypot(xx - cx, yy - cy)
            frames = []
            days = [(date(year, 7, 1) + timedelta(days=i)).isoformat() for i in range(6)]
            for day in range(6):
                f = rng.normal(0, .1, (23, 32, 32)).astype(np.float32)
                f[6], f[7], f[10], f[12], f[13], f[16] = 2., 270., 30. + day, 5., 180., 10.
                radius = 1. + day * (0.7 + .1 * event)
                active = (distance <= radius) & (distance >= max(0, radius - 1.8))
                f[-1] = np.where(active, 1330., np.nan)
                frames.append(f)
            yield from samples_from_frames(f"synthetic-{year}-{event}", year, days, frames, tile_size=16)
