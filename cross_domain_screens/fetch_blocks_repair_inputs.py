"""Download just the pinned Blocks World domain and official typed IPC 2000 instances."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1, sha256
import json
from pathlib import Path
from urllib.request import Request, urlopen

REV = "cf19edf7c53d1540ddbb396c642595e0926ee552"
SUBDIR = "ipc-2000/domains/blocks-strips-typed"
API = "https://api.github.com/repos/potassco/pddl-instances/contents"
RAW = f"https://raw.githubusercontent.com/potassco/pddl-instances/{REV}/{SUBDIR}"


def get(url, limit):
    with urlopen(Request(url, headers={"User-Agent": "research-annotation-fetch"}), timeout=30) as reply:
        data = reply.read(limit + 1)
    if not 0 < len(data) <= limit:
        raise ValueError("Out-of-range response size")
    return data


def main(dest):
    dest.mkdir(parents=True, exist_ok=True)
    listings = [json.loads(get(f"{API}/{SUBDIR}{suffix}?ref={REV}", 1_000_000)) for suffix in ("", "/instances")]
    rows = [r for listing in listings for r in listing if r["type"] == "file" and r["name"].endswith(".pddl")]
    if not 1 < len(rows) <= 150:
        raise ValueError("Unexpected number of official files")
    def download(row):
        name = row["name"]
        if Path(name).name != name:
            raise ValueError("Malformed filename")
        local = dest/name
        relative = Path(row["path"]).relative_to(SUBDIR).as_posix()
        data = local.read_bytes() if local.exists() else get(f"{RAW}/{relative}", 100_000)
        if sha1(f"blob {len(data)}\0".encode()+data).hexdigest() != row["sha"]:
            raise ValueError(f"Upstream Git blob mismatch for {name}")
        if not local.exists():
            partial = local.with_suffix(".partial")
            partial.write_bytes(data)
            partial.replace(local)
        return name, sha256(data).hexdigest()
    with ThreadPoolExecutor(max_workers=4) as pool:
        files = dict(pool.map(download, rows))
    receipt = dict(revision=REV, directory=SUBDIR, files=files)
    (dest/"manifest.json").write_text(json.dumps(receipt, sort_keys=True, indent=2)+"\n")
    print(len(files), "verified PDDL files,", sum((dest/f).stat().st_size for f in files), "bytes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    main(cli.parse_args().output)
