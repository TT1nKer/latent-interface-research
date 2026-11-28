"""Exploratory suffix check after the registered 17-component completion screen."""
import argparse
from collections import defaultdict
from io import TextIOWrapper
from itertools import groupby
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from analyze_meccano_completion_history import FULL, N_PARTS, checksum, read_states


def repair_pairs(frames):
    """Find equal-history moments where one later needs a reinstall and the other stays correct."""
    states = [sum(1 << i for i, v in enumerate(values) if v == 1) for _, values in frames]
    try:
        finish = states.index(FULL)
    except ValueError:
        return []
    states = states[:finish+1]
    stable = states.copy()
    for t in range(finish-1, -1, -1):
        stable[t] &= stable[t+1]
    seen = 0
    timeline = []
    for t, state in enumerate(states):
        seen |= state
        timeline.append((seen, t))
    matches = []
    for history, block in groupby(timeline, key=lambda x: x[0]):
        times = [t for _, t in block]
        for part in range(N_PARTS):
            bit = 1 << part
            if not history & bit:
                continue
            missing = next((t for t in times if not states[t] & bit), None)
            stays = next((t for t in times if stable[t] & bit), None)
            if missing is not None and stays is not None:
                assert missing < stays <= finish
                matches.append(dict(component=part, missing_at=frames[missing][0], stable_at=frames[stays][0],
                                    complete_at=frames[finish][0]))
    return matches


def analyze(archive):
    by_split = defaultdict(lambda: dict(recordings=0, ever_fully_correct=0, with_witness=0, component_histories=0))
    example = None
    with ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            path = PurePosixPath(name)
            if len(path.parts) != 4 or path.name != "PSR_labels_raw.csv":
                continue
            split = path.parts[1]
            with z.open(name) as data, TextIOWrapper(data, encoding="utf-8-sig", newline="") as inp:
                frames = read_states(inp)
            matches = repair_pairs(frames)
            results = by_split[split]
            results["recordings"] += 1
            results["ever_fully_correct"] += any(all(v == 1 for v in row) for _, row in frames)
            results["with_witness"] += bool(matches)
            results["component_histories"] += len(matches)
            if matches and example is None:
                example = dict(split=split, **matches[0])
    totals = {k: sum(v[k] for v in by_split.values()) for k in next(iter(by_split.values()))}
    return dict(status="Post-hoc descriptive suffix check, limited to observations up to the first genuinely complete state. "
                "Each witness is two times in the same recording with identical ordered first-install history. In one, "
                "a previously correct queried component is missing and is later restored. In the other, it is already "
                "correct and stays correct through completion. The next mandatory action and the success of a controller are unobserved.",
                source_zip_sha256=checksum(archive), totals=totals, splits=by_split,
                first_witness_by_release_member_history_and_part=example)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    data = analyze(args.archive)
    with args.out.open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    print(json.dumps(data["totals"]))
