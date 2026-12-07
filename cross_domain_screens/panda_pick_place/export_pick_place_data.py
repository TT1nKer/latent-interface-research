"""Package the pick-and-place demonstrations, trajectories and receipts without cluster paths."""
import argparse
import csv
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "panda_push"))
from analyze_paired_panda import file_sha as digest  # noqa: E402

SHARDS, PER_ARCHIVE = 24, 4
PILOTS, TARGETS = ("pilot_1", "pilot_2"), ("target_1", "target_2", "target_3", "target_4")


def write_archive(path, files):
    with zipfile.ZipFile(path, "w") as archive:
        for filename, source in sorted(files):
            info = zipfile.ZipInfo(filename, date_time=(2026, 12, 6, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED if source.suffix == ".npz" else zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            with source.open("rb") as raw, archive.open(info, "w") as packed:
                shutil.copyfileobj(raw, packed)
    with zipfile.ZipFile(path) as archive:
        if archive.testzip():
            raise ValueError(f"Invalid archive {path.name}")


def portable(source, target, **replace):
    """The execution receipts key one source file by its absolute cluster path. Keep only file names."""
    record = json.loads(source.read_text())
    names = {Path(key).name: sha for key, sha in record["sources"].items()}
    assert len(names) == len(record["sources"])
    record.update(sources=names, **{f"execution_{target.stem}_sha256": digest(source)}, **replace)
    assert "/global/" not in json.dumps(record) and "/home/" not in json.dumps(record)
    target.write_text(json.dumps(record, indent=2) + "\n")
    return target


def public_receipts(evaluation, fit, gate, diagnostic, folder):
    collection = portable(fit / "collection.json", folder / "collection.json")
    gate_record = portable(gate, folder / "gate.json")
    diagnostic_record = portable(diagnostic, folder / "diagnostic.json")
    execution = json.loads((fit / "fit.json").read_text())
    assert execution["collection_sha256"] == digest(fit / "collection.json") and execution["gate_sha256"] == digest(gate)
    fit_record = portable(fit / "fit.json", folder / "fit.json", collection_sha256=digest(collection),
                          execution_collection_sha256=execution["collection_sha256"],
                          gate_sha256=digest(gate_record), execution_gate_sha256=execution["gate_sha256"])
    reports = []
    for index in range(SHARDS):
        source = evaluation / f"shard_{index}" / "report.json"
        report = json.loads(source.read_text())
        assert report["fit_sha256"] == digest(fit / "fit.json")
        report.update(execution_report_sha256=digest(source), execution_fit_sha256=report["fit_sha256"],
                      fit_sha256=digest(fit_record))
        path = folder / f"report_{index}.json"
        path.write_text(json.dumps(report, indent=2) + "\n")
        reports.append(path)
    return fit_record, collection, gate_record, diagnostic_record, reports


def write_outcomes(path, evaluation):
    output = []
    for i in range(SHARDS):
        for line in (evaluation / f"shard_{i}" / "per_seed.jsonl").read_text().splitlines():
            row = json.loads(line)
            arms = row["arms"]
            base = arms["published"]
            result = {"seed": row["seed"], "turn": (row["seed"] - 763000) // 1024,
                      "initial_sha256": row["initial_sha256"], "initial_distance_m": base["initial_distance"],
                      "goal_z_m": base["goal_height"], "eligible": int(base["success"]),
                      "published_settling_step": "" if base["settling_step"] is None else base["settling_step"]}
            for name, values in arms.items():
                if name.endswith("_repeat"):
                    continue
                result[name + "_success"] = int(values["success"])
                result[name + "_final_distance_m"] = values["final_distance"]
            for group, names in (("pilot", PILOTS), ("target", TARGETS)):
                result[group + "_any_regression"] = (int(any(not arms[n]["success"] for n in names))
                                                     if base["success"] else "")
            output.append(result)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)


def export(evaluation, fit, gate, diagnostic, out):
    out.mkdir(parents=True, exist_ok=True)
    names = []
    with tempfile.TemporaryDirectory() as temp:
        fit_record, collection, gate_record, diagnostic_record, reports = public_receipts(
            evaluation, fit, gate, diagnostic, Path(temp))
        setup = [("pick_place/fit/fit.json", fit_record), ("pick_place/fit/collection.json", collection),
                 ("pick_place/gate/gate.json", gate_record), ("pick_place/teacher/diagnostic.json", diagnostic_record),
                 *[(f"pick_place/fit/{p.name}", p) for p in sorted(fit.glob("demo_*.npz"))]]
        for part, first in enumerate(range(0, SHARDS, PER_ARCHIVE)):
            files = setup if part == 0 else []
            for i in range(first, first + PER_ARCHIVE):
                files = files + [(f"pick_place/eval/shard_{i}/report.json", reports[i])] + [
                    (f"pick_place/eval/shard_{i}/{name}", evaluation / f"shard_{i}" / name)
                    for name in ("per_seed.jsonl", "trajectories.npz")]
            names.append(f"pick_place_3072_{'abcdef'[part]}.zip")
            write_archive(out / names[-1], files)
    write_outcomes(out / "outcomes_3072.csv", evaluation)
    names.append("outcomes_3072.csv")
    manifest = {name: {"sha256": digest(out / name), "bytes": (out / name).stat().st_size} for name in names}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("evaluation", "fit", "gate", "diagnostic", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    export(args.evaluation, args.fit, args.gate, args.diagnostic, args.out)
