"""Check historical versus simultaneous completion on released MECCANO state rows."""
import argparse
from collections import Counter
import csv
from hashlib import file_digest
from io import TextIOWrapper
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

DESIGN = Path(__file__).with_name("meccano_completion_history_20261128.json")
N_PARTS = 17
FULL = (1 << N_PARTS) - 1


def checksum(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def read_states(stream):
    frames = {}
    for row in csv.reader(stream):
        frame, *components = row
        values = tuple(map(int, components))
        if len(values) != N_PARTS or not set(values) <= {-1, 0, 1}:
            raise ValueError(f"Unexpected component encoding at {frame}")
        ix = int(PurePosixPath(frame).stem)
        if ix in frames and frames[ix] != values:
            raise ValueError(f"Conflicting states at {frame}")
        frames[ix] = values
    if not frames:
        raise ValueError("Missing state sequence")
    return sorted(frames.items())


def assess(frames):
    seen = 0
    previous = None
    missing_before = 0
    ever_missing = False
    restored = False
    ambiguity = False
    first_check = None
    first_actual = None
    false_frames = 0
    first_witness = None
    for frame, state in frames:
        current = sum(1 << i for i, value in enumerate(state) if value == 1)
        updated = seen | current
        missing = updated & ~current
        restored |= bool(missing_before & current)
        ever_missing |= bool(missing)
        if updated == seen and previous is not None and current != previous:
            ambiguity = True
            if first_witness is None:
                first_witness = frame
        if updated == FULL and first_check is None:
            first_check = frame
        if current == FULL and first_actual is None:
            first_actual = frame
        false_frames += (updated == FULL and current != FULL)
        seen, previous, missing_before = updated, current, missing
    first_early = first_check is not None and first_actual != first_check
    return dict(annotated_frames=len(frames), ever_checklist_complete=first_check is not None,
                ever_currently_complete=first_actual is not None, finally_currently_complete=previous == FULL,
                false_whole_declaration=bool(false_frames), false_whole_annotation_rows=false_frames,
                first_declaration_too_early=first_early, once_correct_part_now_missing=ever_missing,
                ordered_first_history_has_two_current_states=ambiguity, missing_part_correct_again=restored,
                first_history_witness_frame=first_witness)


def analyze(archive):
    split_totals = {s: Counter() for s in ("train", "val", "test")}
    ids = set()
    per_record = []
    with ZipFile(archive) as z:
        for member in sorted(z.namelist()):
            parts = PurePosixPath(member).parts
            if len(parts) != 4 or parts[0] != "MECCANO_PSR_Annotations" or parts[-1] != "PSR_labels_raw.csv":
                continue
            split, name = parts[1:3]
            if split not in split_totals or name in ids:
                raise ValueError("Invalid split or reused physical recording")
            ids.add(name)
            with z.open(member) as raw, TextIOWrapper(raw, encoding="utf-8-sig", newline="") as stream:
                result = assess(read_states(stream))
            split_totals[split]["recordings"] += 1
            split_totals[split].update({k: int(v) for k, v in result.items() if k != "first_history_witness_frame"})
            per_record.append(dict(split=split, **result))
    if not all(split_totals.values()):
        raise ValueError("An official split is missing")
    totals = Counter()
    for counts in split_totals.values():
        totals.update(counts)
    splits_with_false = sum(s["false_whole_declaration"] > 0 for s in split_totals.values())
    keep = (totals["ever_checklist_complete"] >= 10 and totals["false_whole_declaration"] >= 5
            and splits_with_false >= 2 and split_totals["test"]["false_whole_declaration"] > 0)
    return dict(protocol_sha256=checksum(DESIGN), source_zip_sha256=checksum(archive), source_bytes=archive.stat().st_size,
                totals=totals, official_splits=split_totals, splits_with_false_whole=splits_with_false,
                promote_whole_goal_screen=keep, per_record_in_release_order=per_record)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    report = analyze(args.archive)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(report["totals"]))
