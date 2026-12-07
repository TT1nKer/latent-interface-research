"""Write one row per start with the 0/1 success of every arm measured on a sealed panel."""
import argparse
import csv
import json
from pathlib import Path

from analyze_churn_control import SHARDS


def rows(directory, shards):
    out = {}
    for shard in range(shards):
        for line in (directory / f"shard_{shard}" / "per_seed.jsonl").read_text().splitlines():
            row = json.loads(line)
            out[row["seed"]] = row["arms"]
    return out


def export(task, directories, path):
    tables = [rows(d, SHARDS[task]) for d in directories]
    assert all(sorted(t) == sorted(tables[0]) for t in tables)
    names = []
    for table in tables:
        names += [n for n in next(iter(table.values())) if n not in names and not n.endswith("_repeat")]
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["seed", *names])
        for seed in sorted(tables[0]):
            merged = {}
            for table in tables:
                for name, arm in table[seed].items():
                    assert merged.setdefault(name, arm["success"]) == arm["success"], (seed, name)
            writer.writerow([seed, *[int(merged[n]) for n in names]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=SHARDS)
    parser.add_argument("out", type=Path)
    parser.add_argument("directories", type=Path, nargs="+")
    args = parser.parse_args()
    export(args.task, args.directories, args.out)
