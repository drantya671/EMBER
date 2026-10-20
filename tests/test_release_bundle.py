import hashlib
import importlib.util
import json
from pathlib import Path
import pytest
from ember.pipeline import load_models

ROOT = Path(__file__).parents[1]


def test_published_checkpoint_is_real_and_intact():
    models = load_models(ROOT / "models/real-20261019")
    assert models["provenance"]["synthetic"] is False
    assert models["training_pixels"] == 1000000
    assert len(models["training_fires"]) == 250


def test_restore_checks_parts_and_refuses_overwrite(tmp_path):
    spec = importlib.util.spec_from_file_location("restore_dataset", ROOT/"scripts/restore_dataset.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pieces = [b"first chunk", b"second chunk"]
    data = b"".join(pieces)
    parts = []
    for n, chunk in enumerate(pieces):
        name = f"part{n}"
        (tmp_path/name).write_bytes(chunk)
        parts.append(dict(name=name, bytes=len(chunk), sha256=hashlib.sha256(chunk).hexdigest()))
    manifest = dict(parts=parts, bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), md5=hashlib.md5(data).hexdigest())
    (tmp_path/"dataset-manifest.json").write_text(json.dumps(manifest))
    output=tmp_path/"restored.zip"
    module.restore(tmp_path, output)
    assert output.read_bytes() == data
    with pytest.raises(ValueError, match="already exists"):
        module.restore(tmp_path, output)
    (tmp_path/"part1").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Damaged part"):
        module.restore(tmp_path, tmp_path/"bad.zip")
    assert not (tmp_path/"bad.zip").exists()
