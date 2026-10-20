"""Verify downloaded release parts and reassemble the original ZIP (no extraction)."""
import argparse
import hashlib
import json
from pathlib import Path


def restore(folder, output):
    manifest = json.loads((folder / "dataset-manifest.json").read_text())
    if output.exists():
        raise ValueError("Output already exists; refusing to overwrite it")
    partial = output.with_name(output.name + ".partial")
    whole_sha, md5, size = hashlib.sha256(), hashlib.md5(), 0
    with partial.open("xb") as destination:
        for item in manifest["parts"]:
            if Path(item["name"]).name != item["name"]:
                raise ValueError("Unsafe part name")
            part_sha, part_size = hashlib.sha256(), 0
            with (folder / item["name"]).open("rb") as source:
                while block := source.read(8 * 1024 * 1024):
                    destination.write(block)
                    whole_sha.update(block); md5.update(block); part_sha.update(block)
                    part_size += len(block); size += len(block)
            if part_size != item["bytes"] or part_sha.hexdigest() != item["sha256"]:
                raise ValueError(f"Damaged part: {item['name']}; partial output retained")
            print(f"Verified {item['name']}", flush=True)
    if size != manifest["bytes"] or whole_sha.hexdigest() != manifest["sha256"] or md5.hexdigest() != manifest["md5"]:
        raise ValueError("Archive checksum mismatch; partial output retained")
    partial.rename(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("WildfireSpreadTS.zip"))
    args = parser.parse_args()
    print(restore(args.parts, args.out))
