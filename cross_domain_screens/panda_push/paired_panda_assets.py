"""Fetch the checksummed public assets, or unpack them into an isolated module directory."""
import argparse
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def get_files(spec, target):
    target.mkdir(parents=True, exist_ok=True)
    for entry in spec.values():
        path = target / entry["filename"]
        if path.exists() and digest(path) == entry["sha256"]:
            continue
        with tempfile.NamedTemporaryFile(dir=target, delete=False) as f:
            tmp = Path(f.name)
            try:
                with urllib.request.urlopen(entry["url"], timeout=120) as response:
                    shutil.copyfileobj(response, f)
                f.flush()
                if digest(tmp) != entry["sha256"]:
                    raise ValueError(f"Unexpected source checksum for {path.name}")
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)


def unpack(spec, target, modules):
    for entry in spec.values():
        if digest(target / entry["filename"]) != entry["sha256"]:
            raise ValueError(entry["filename"])
    modules.parent.mkdir(parents=True, exist_ok=True)
    identity = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    if modules.exists():
        if (modules / "asset_receipt").read_text().strip() != identity:
            raise ValueError("Existing environment was prepared with different assets")
        return
    with tempfile.TemporaryDirectory(dir=modules.parent) as temp:
        dest = Path(temp) / "modules"
        dest.mkdir()
        for name, entry in spec.items():
            src = target / entry["filename"]
            if name == "actor":
                continue
            if name == "gym":
                with tarfile.open(src) as archive:
                    for item in archive:
                        rel = Path(*Path(item.name).parts[1:])
                        if not item.isfile() or rel.parts[:1] != ("gym",) or ".." in rel.parts:
                            continue
                        path = dest / rel
                        path.parent.mkdir(parents=True, exist_ok=True)
                        with path.open("wb") as f:
                            shutil.copyfileobj(archive.extractfile(item), f)
            else:
                with zipfile.ZipFile(src) as archive:
                    archive.extractall(dest)
        (dest / "asset_receipt").write_text(identity + "\n")
        dest.rename(modules)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--unpack", type=Path)
    args = parser.parse_args()
    spec = json.loads(args.manifest.read_text())
    if args.unpack:
        unpack(spec, args.directory, args.unpack)
    else:
        get_files(spec, args.directory)
