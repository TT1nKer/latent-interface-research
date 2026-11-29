"""Fetch fixed public source records for the human transfer experiments (standard library)."""

import argparse
import hashlib
import io
import json
import tarfile
import urllib.request
from pathlib import Path

from human_reward_world import HASHES
from human_temporal_data import MANIFEST_SHA, MODES


RICE = "25440dc5f8e7d663642406407cd0b181737d5bd7"
HO = "71087366041e8d2d0a532008f914989d6298ebc7"
HO_FILES = {"comdem-e1-trajs.pkl":"exp1-demon_trajs.pd.pkl","comdem-trials.pkl":"exp1-trials.pd.pkl"}


def get(url):
    request=urllib.request.Request(url,headers={"User-Agent":"temporal-demonstration-research"})
    with urllib.request.urlopen(request,timeout=60) as response:
        return response.read()


def store(path,body):
    if path.exists():
        if path.read_bytes()!=body:
            raise ValueError(f"Existing input differs: {path}")
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(body)


def rice_files(blob):
    names={"readme.md"}
    for g in range(1,5):
        names.add(f"constraint{g}/truth.txt")
        names.update(f"constraint{g}/{p}{g}_{m}" for p in range(1,6) for m in MODES)
    selected={}
    with tarfile.open(fileobj=io.BytesIO(blob),mode="r:gz") as archive:
        for record in archive:
            name=record.name.partition("/")[2]
            if record.isfile() and name in names:
                selected[name]=archive.extractfile(record).read()
    assert set(selected)==names
    files={p:hashlib.sha256(selected[p]).hexdigest() for p in sorted(selected)}
    manifest=(json.dumps({"tree":RICE,"files":files},indent=2)+"\n").encode()
    if hashlib.sha256(manifest).hexdigest()!=MANIFEST_SHA:
        raise ValueError("Upstream Rice release differs from the analysis inputs")
    selected["manifest.json"]=manifest
    return selected


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path,help="New or matching local directory for both archives")
    dest=parser.parse_args().directory
    blob=get(f"https://codeload.github.com/KavrakiLab/sobti2023-icra-data/tar.gz/{RICE}")
    for name,body in rice_files(blob).items():
        store(dest/"rice"/name,body)
    for name,upstream in HO_FILES.items():
        body=get(f"https://raw.githubusercontent.com/markkho/comdem-data-code/{HO}/experiments/data/{upstream}")
        if hashlib.sha256(body).hexdigest()!=HASHES[name]:
            raise ValueError(name)
        store(dest/"ho"/name,body)


if __name__=="__main__":
    main()
