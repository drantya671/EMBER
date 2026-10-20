"""Network-boundary tests for resumable dataset publishing."""
import hashlib
import importlib.util
import io
from pathlib import Path
from unittest.mock import patch
import pytest

spec = importlib.util.spec_from_file_location('publisher', Path(__file__).parents[1]/'scripts/publish_dataset.py')
publisher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publisher)

class Response(io.BytesIO):
    def __init__(self, data, status=206, range_header=None):
        super().__init__(data)
        self.status = status
        self.headers = {'Content-Range': range_header or f'bytes 10-12/{publisher.SIZE}'}

def test_range_retries_interrupted_transfer(tmp_path):
    with patch.object(publisher, 'urlopen', side_effect=[Response(b'a'), Response(b'abc')]) as get, patch.object(publisher.time, 'sleep'):
        publisher.download_part(tmp_path/'part', 10, 3, hashlib.sha256(b'abc').hexdigest())
    assert (tmp_path/'part').read_bytes() == b'abc'
    assert get.call_count == 2
    assert get.call_args.args[0].get_header('Range') == 'bytes=10-12'

@pytest.mark.parametrize('response', [Response(b'abc', status=200), Response(b'abc', range_header='bytes 0-2/3'), Response(b'xyz')])
def test_range_rejects_wrong_response(tmp_path, response):
    with patch.object(publisher, 'urlopen', return_value=response), pytest.raises(ValueError):
        publisher.download_part(tmp_path/'part', 10, 3, hashlib.sha256(b'abc').hexdigest())

