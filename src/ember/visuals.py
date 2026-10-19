"""Map assembly shared by the visual app and its tests."""
import re
import numpy as np
from .pipeline import predict_day


def event_maps(models, tiles, observed=True):
    """Reassemble original pixel positions; masked pixels remain NaN."""
    _, predictions = predict_day(models, tiles)
    positions = []
    for s in tiles:
        match = re.fullmatch(r"r(\d+)_c(\d+)", s.tile)
        if not match:
            raise ValueError("Invalid tile coordinates")
        positions.append(tuple(map(int, match.groups())))
    shape = (max(r + s.y.shape[0] for s, (r, c) in zip(tiles, positions)),
             max(c + s.y.shape[1] for s, (r, c) in zip(tiles, positions)))
    maps = {name: np.full(shape, np.nan) for name in predictions}
    if observed:
        maps["Observed next day"] = np.full(shape, np.nan)
    maps["Active on issue day"] = np.full(shape, np.nan)
    occupied = np.zeros(shape, bool)
    offset = 0
    for s, (r, c) in zip(tiles, positions):
        region = np.s_[r:r+s.y.shape[0], c:c+s.y.shape[1]]
        if occupied[region].any():
            raise ValueError("Overlapping tiles")
        occupied[region] = True
        n = int(s.eligible.sum())
        for name, values in predictions.items():
            grid = np.full(s.y.shape, np.nan)
            grid[s.eligible] = values[offset:offset+n]
            maps[name][region] = grid
        if observed:
            maps["Observed next day"][region] = np.where(s.eligible, s.y.astype(float), np.nan)
        maps["Active on issue day"][region] = s.today.astype(float)
        offset += n
    return maps
