"""Mirror the unchanged original archive to a draft GitHub release, then verify/publish."""
import hashlib
import http.client
import json
import os
from pathlib import Path
import tempfile
import time
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

SOURCE = "https://zenodo.org/records/8006177/files/WildfireSpreadTS.zip?download=1"
SIZE = 48359369821
MD5 = "dc1a04e63ccc70037b277d585b8fe761"
CHUNK = 1536 * 1024 * 1024  # Each asset is below GitHub's 2 GiB limit.
TAG = "wildfirespreadts-v1.0"
NOTICE = """WildfireSpreadTS v1.0 — unchanged original archive split into numbered parts.

Authors: Sebastian Gerard, Yu Zhao, Josephine Sullivan (2023).
Source and citation: https://doi.org/10.5281/zenodo.8006177
License: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
The archive bytes are unchanged; only their packaging into download parts differs.
Includes 2018–2021. Storage of 2021 does not evaluate or unlock the final test.

Download all parts plus dataset-manifest.json. Reassemble in numeric order and verify
the recorded checksums using scripts/restore_dataset.py, then extract 2018–2020 with
scripts/extract_real_data.py. A normal Git clone does not download release assets.
"""


def main():
    repo = os.environ["GITHUB_REPOSITORY"]
    if repo != "drantya671/EMBER":
        raise ValueError("This publisher is scoped to drantya671/EMBER")
    token = os.environ["GITHUB_TOKEN"]
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
               "User-Agent": "EMBER-dataset-publisher", "X-GitHub-Api-Version": "2022-11-28"}

    def api(path, payload=None, method=None):
        data = json.dumps(payload).encode() if payload is not None else None
        request = Request(f"https://api.github.com/repos/{repo}/{path}", data=data,
                          headers={**headers, "Content-Type": "application/json"}, method=method)
        with urlopen(request, timeout=90) as response:
            return json.load(response)

    try:
        release = api(f"releases/tags/{TAG}")
    except HTTPError as exc:
        if exc.code != 404:
            raise
        release = api("releases", {"tag_name": TAG, "target_commitish": os.environ["GITHUB_SHA"],
                      "name": "WildfireSpreadTS v1.0 — original dataset", "body": NOTICE,
                      "draft": True, "prerelease": False})
    if not release["draft"]:
        print("Release already published; leaving it unchanged.", flush=True)
        return
    release_id = release["id"]

    def asset_upload(file, digest):
        for attempt in range(4):
            assets = api(f"releases/{release_id}/assets?per_page=100")
            existing = next((a for a in assets if a["name"] == file.name), None)
            if existing:
                if existing.get("digest") == "sha256:" + digest and existing["size"] == file.stat().st_size:
                    print(f"Verified existing {file.name}", flush=True)
                    return existing
                raise ValueError(f"Existing asset differs or lacks verification: {file.name}")
            connection = http.client.HTTPSConnection("uploads.github.com", timeout=300)
            try:
                with file.open("rb") as body:
                    connection.request("POST", f"/repos/{repo}/releases/{release_id}/assets?name={quote(file.name)}",
                                       body=body, headers={**headers, "Content-Type":"application/octet-stream",
                                                          "Content-Length":str(file.stat().st_size)})
                    response = connection.getresponse()
                    data = json.loads(response.read())
                if response.status != 201:
                    raise RuntimeError(f"Asset upload HTTP {response.status}")
                if data.get("digest") != "sha256:" + digest:
                    raise ValueError("GitHub asset digest differs from local bytes")
                return data
            except (OSError, RuntimeError):
                if attempt == 3:
                    raise
                time.sleep(10 * (attempt + 1))
            finally:
                connection.close()

    manifest = dict(source=SOURCE, source_doi="10.5281/zenodo.8006177", license="CC-BY-4.0",
                    archive="WildfireSpreadTS.zip", bytes=SIZE, md5=MD5, parts=[])
    md5, sha = hashlib.md5(), hashlib.sha256()
    received = 0
    with tempfile.TemporaryDirectory(prefix="ember-dataset-") as temp:
        with urlopen(Request(SOURCE, headers={"User-Agent":"EMBER-research-dataset-mirror"}), timeout=180) as source:
            while received < SIZE:
                part = Path(temp) / f"WildfireSpreadTS.zip.part{len(manifest['parts'])+1:03d}"
                part_hash, written = hashlib.sha256(), 0
                target_size = min(CHUNK, SIZE - received)
                with part.open("wb") as output:
                    while written < target_size:
                        block = source.read(min(8 * 1024 * 1024, target_size - written))
                        if not block:
                            raise ValueError("Source archive ended early")
                        output.write(block)
                        md5.update(block); sha.update(block); part_hash.update(block)
                        received += len(block); written += len(block)
                digest = part_hash.hexdigest()
                print(f"Downloaded {received}/{SIZE}; uploading {part.name}", flush=True)
                asset = asset_upload(part, digest)
                manifest["parts"].append(dict(name=part.name, bytes=written, sha256=digest,
                                              url=asset["browser_download_url"]))
                part.unlink()
            if source.read(1):
                raise ValueError("Source archive larger than expected")
        if md5.hexdigest() != MD5:
            raise ValueError("Original archive checksum mismatch; release stays draft")
        manifest["sha256"] = sha.hexdigest()
        file = Path(temp)/"dataset-manifest.json"
        file.write_text(json.dumps(manifest, indent=2))
        asset_upload(file, hashlib.sha256(file.read_bytes()).hexdigest())
        file = Path(temp)/"ATTRIBUTION.txt"
        file.write_text(NOTICE)
        asset_upload(file, hashlib.sha256(file.read_bytes()).hexdigest())
    api(f"releases/{release_id}", {"draft":False, "make_latest":"false",
        "body":NOTICE + f"\nVerified archive MD5: `{MD5}`.\n"}, method="PATCH")
    print(f"Published verified dataset: https://github.com/{repo}/releases/tag/{TAG}", flush=True)


if __name__ == "__main__":
    main()
