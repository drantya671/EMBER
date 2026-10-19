"""Verify the published archive and extract training/validation years only."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import time
import zipfile

p = argparse.ArgumentParser()
p.add_argument("--archive", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
status = a.out / "extraction-status.json"

def report(**values):
    values["updated_unix"] = time.time()
    tmp = status.with_suffix(".tmp")
    tmp.write_text(json.dumps(values, indent=2))
    tmp.replace(status)
    print(json.dumps(values), flush=True)

try:
    digest = hashlib.md5()
    total = a.archive.stat().st_size
    read = 0
    last = 0
    with a.archive.open("rb") as f:
        while chunk := f.read(16 * 1024 * 1024):
            digest.update(chunk)
            read += len(chunk)
            if time.monotonic() - last > 15:
                report(phase="verify_archive", bytes_read=read, total_bytes=total)
                last = time.monotonic()
    actual = digest.hexdigest()
    if actual != "dc1a04e63ccc70037b277d585b8fe761":
        raise ValueError(f"Archive checksum differs from Zenodo v1.0: {actual}")
    with zipfile.ZipFile(a.archive) as z:
        files = [i for i in z.infolist() if not i.is_dir() and
                 PurePosixPath(i.filename).parts[0] in {"2018", "2019", "2020"}]
        needed = sum(i.file_size for i in files)
        if shutil.disk_usage(a.out).free < needed + 10 * 1024**3:
            raise ValueError("Insufficient free space for extraction plus working margin")
        for index, info in enumerate(files, 1):
            path = (a.out / "raw" / info.filename).resolve()
            if not path.is_relative_to((a.out / "raw").resolve()):
                raise ValueError("Archive path escapes destination")
            path.parent.mkdir(parents=True, exist_ok=True)
            # Reading to EOF verifies the ZIP member CRC. Never trust an old partial file.
            tmp = path.with_suffix(".partial")
            with z.open(info) as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
            tmp.replace(path)
            if index % 100 == 0 or index == len(files):
                report(phase="extract", files_done=index, total_files=len(files), current=info.filename)
    report(phase="complete", archive_md5=actual, raw=str(a.out / "raw"),
           files=len(files), extracted_years=[2018, 2019, 2020], final_test_extracted=False)
except Exception as e:
    report(phase="failed", error=str(e))
    raise
