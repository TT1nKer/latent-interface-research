"""Select fresh recording pairs and load the two released annotation panels."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import file_digest, sha256
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from analyze_holoassist_occurrence_transfer import compact, records
from select_assembly101_confirmation_cohort import recording_metadata

PROTOCOL = Path(__file__).with_name("occurrence_reliability_20261128.json")


def file_hash(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def digest(value):
    return sha256(json.dumps(value, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def pinned(path, expected):
    if file_hash(path) != expected:
        raise ValueError(f"Release hash mismatch for {path.name}")
    return path


def key(prefix, *parts):
    return sha256("|".join((prefix, *parts)).encode()).digest()


def assembly_pairs(assets):
    cfg = json.loads(PROTOCOL.read_text())["assembly"]
    discovery = assets / "assembly101_ambiguity"
    train = assets / "assembly101_train_confirm"
    old = recording_metadata(pinned(discovery / "val_coarse_assembly.txt", cfg["discovery_sha256"]))
    previous = recording_metadata(pinned(train / "val_coarse_assembly.txt", cfg["previous_confirmation_sha256"]))
    available = recording_metadata(pinned(train / "train_coarse_assembly.txt", cfg["training_split_sha256"]))
    excluded = set(old) | set(previous)
    groups = defaultdict(list)
    for name, row in available.items():
        if name not in excluded:
            groups[row["toy"]].append(name)
    pairs, used = [], set()
    for group, names in sorted(groups.items()):
        def people(name):
            row = available[name]
            return {row["participant"], row["recording_prefix_person"]}
        edges = [(a, b) for a, b in combinations(sorted(names), 2) if people(a).isdisjoint(people(b))]
        for a, b in sorted(edges, key=lambda edge: key("reliability-edge-v1", *edge)):
            if a not in used and b not in used:
                used.update((a, b))
                pairs.append((group, a, b))
    assert used.isdisjoint(excluded) and len(used) == 2 * len(pairs)
    receipt = dict(excluded_earlier_recordings=len(excluded), available_fresh_recordings=sum(map(len, groups.values())),
                   selected_pairs=len(pairs), selected_groups=len({g for g, _, _ in pairs}), pair_sha256=digest(pairs))
    return pairs, receipt


def parse_coarse(path):
    intervals = []
    for line in path.read_text().splitlines():
        if line.strip():
            start, end, label, *_ = line.split("\t")
            start, end = int(start), int(end)
            if label.strip() and label.strip().casefold() not in {"idle", "background"}:
                intervals.append((start, end, label.strip()))
    if not intervals:
        raise ValueError(f"Empty foreground annotation in {path.name}")
    return intervals


def coarse_name(name):
    return f"assembly_{name}.txt"


def fetch_assembly(assets):
    from fetch_assembly101_occurrence_inputs import COARSE_FOLDER, PublicFolder, fetch
    import requests

    pairs, receipt = assembly_pairs(assets)
    directory = assets / "occurrence_reliability" / "coarse"
    directory.mkdir(parents=True, exist_ok=True)
    index_path = assets / "assembly101_ambiguity" / "coarse_index_embedded.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
    else:
        folder = PublicFolder()
        with requests.get("https://drive.google.com/embeddedfolderview", params={"id": COARSE_FOLDER}, timeout=30) as response:
            response.raise_for_status()
            folder.feed(response.text)
        index = folder.index
    names = sorted(coarse_name(n) for _, a, b in pairs for n in (a, b))
    with TemporaryDirectory(dir=directory) as staging:
        def obtain(name):
            dest = directory / name
            if dest.exists():
                parse_coarse(dest)
                return
            tmp = Path(staging) / name
            fetch((tmp, index[name], 100_000))
            parse_coarse(tmp)
            tmp.replace(dest)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(obtain, names))
    print(json.dumps(dict(**receipt, coarse_files=len(names), bytes=sum((directory / n).stat().st_size for n in names))))


def load_assembly(assets):
    pairs, receipt = assembly_pairs(assets)
    roster = {n: group for group, a, b in pairs for n in (a, b)}
    fine = defaultdict(set)
    cfg = json.loads(PROTOCOL.read_text())["assembly"]
    source = pinned(assets / "assembly101_train_confirm" / "official_train.csv", cfg["training_fine_sha256"])
    with source.open(newline="") as handle:
        for row in csv.DictReader(handle):
            name = row["video"].partition("/")[0]
            if name in roster:
                if row["toy_id"] != roster[name]:
                    raise ValueError("Different toy in fine and coarse split")
                fine[name].add((int(row["start_frame"]), int(row["end_frame"]), row["verb_cls"], row["noun_cls"]))
    if set(fine) != set(roster):
        raise ValueError("Incomplete set of selected fine recordings")
    directory = assets / "occurrence_reliability" / "coarse"
    paths = {n: directory / coarse_name(n) for n in roster}
    coarse = {n: parse_coarse(path) for n, path in paths.items()}
    receipt.update(fine_sha256=cfg["training_fine_sha256"], coarse_file_count=len(paths),
                   coarse_manifest_sha256=digest({p.name: file_hash(p) for p in paths.values()}))
    return pairs, {n: sorted(events) for n, events in fine.items()}, coarse, receipt


def load_holo(assets):
    expected = json.loads(PROTOCOL.read_text())["holoassist"]["source_sha256"]
    source = pinned(assets / "holoassist_events" / "trainval.json", expected)
    seen, conflicts = {}, set()
    for row in records(source):
        name = row["video_name"]
        task, fine, coarse = compact(row)
        stamp = (task, digest((fine, coarse)))
        if name in seen and seen[name] != stamp:
            conflicts.add(name)
        seen[name] = stamp
    groups = defaultdict(list)
    for name, (task, _) in seen.items():
        if task and name not in conflicts:
            groups[task].append(name)
    pairs, excluded, fresh = [], set(), 0
    for task, names in sorted(groups.items()):
        old_order = sorted(names, key=lambda n: key("holoassist-event-v1", n))
        excluded.update(old_order[:40])
        fresh += len(old_order[40:])
        new_order = sorted(old_order[40:], key=lambda n: key("reliability-v1", n))
        pairs.extend((task, a, b) for a, b in zip(new_order[::2], new_order[1::2]))
    ids = {n for _, a, b in pairs for n in (a, b)}
    assert len(ids) == len(pairs) * 2 and excluded.isdisjoint(ids)
    fine, coarse = {}, {}
    for row in records(source):
        name = row["video_name"]
        if name in ids and name not in fine:
            _, fine[name], coarse[name] = compact(row)
    assert set(fine) == ids
    receipt = dict(source_sha256=expected, conflicting_ids=len(conflicts), excluded_earlier_recordings=len(excluded),
                   available_fresh_recordings=fresh, selected_pairs=len(pairs), selected_groups=len({g for g, _, _ in pairs}),
                   pair_sha256=digest(pairs))
    return pairs, fine, coarse, receipt


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Fetch the selected public Assembly101 coarse annotations")
    cli.add_argument("assets", type=Path)
    fetch_assembly(cli.parse_args().assets)
