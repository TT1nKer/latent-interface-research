"""Package only the generated PandaPush observations, demonstrations and measurement receipts."""
import argparse
import csv
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

from paired_panda_assets import digest


def write_archive(path, files):
    with zipfile.ZipFile(path, "w") as archive:
        for filename, source in sorted(files):
            info = zipfile.ZipInfo(filename, date_time=(2026, 11, 29, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED if source.suffix == ".npz" else zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            with source.open("rb") as raw, archive.open(info, "w") as packed:
                shutil.copyfileobj(raw, packed)
    with zipfile.ZipFile(path) as archive:
        if archive.testzip():
            raise ValueError(f"Invalid archive {path.name}")


def fit_files(fit, prefix, fit_record=None):
    files = [fit / "collection.json", fit_record or fit / "fit.json", *sorted(fit.glob("demo_*.npz"))]
    return [(f"{prefix}/fit/{p.name}", p) for p in files]


def shard_files(evaluation, shards, prefix, public_reports=None):
    files = []
    for i in shards:
        for name in ("report.json", "per_seed.jsonl", "trajectories.npz"):
            source = evaluation / f"shard_{i}" / name
            if public_reports is not None and name == "report.json":
                source = public_reports[i]
            files.append((f"{prefix}/eval/shard_{i}/{name}", source))
    return files


def public_receipts(evaluation, fit, folder):
    # The execution recorded the script's absolute path inside a university home directory.
    # Retain commitments to the execution receipts and link public shards to the portable fit record.
    original = fit / "fit.json"
    receipt = json.loads(original.read_text())
    sources = {Path(key).name: sha for key, sha in receipt["sources"].items()}
    assert len(sources) == len(receipt["sources"])
    receipt.update(sources=sources, execution_fit_sha256=digest(original))
    clean_fit = folder / "fit.json"
    clean_fit.write_text(json.dumps(receipt, indent=2) + "\n")
    clean_hash = digest(clean_fit)
    reports = []
    for index in range(8):
        source = evaluation / f"shard_{index}" / "report.json"
        report = json.loads(source.read_text())
        assert report["fit_sha256"] == receipt["execution_fit_sha256"]
        report.update(execution_report_sha256=digest(source),
                      execution_fit_sha256=receipt["execution_fit_sha256"], fit_sha256=clean_hash)
        path = folder / f"report_{index}.json"
        path.write_text(json.dumps(report, indent=2) + "\n")
        reports.append(path)
    return clean_fit, reports


def write_outcomes(path, evaluation, shards, study):
    output = []
    for i in shards:
        data = evaluation / f"shard_{i}" / "per_seed.jsonl"
        for line in data.read_text().splitlines():
            row = json.loads(line)
            arms = row["arms"]
            result = {"seed": row["seed"], "initial_sha256": row["initial_sha256"],
                      "initial_distance_m": arms["published"]["initial_distance"]}
            for name, values in arms.items():
                if name.endswith("_repeat"):
                    continue
                result[name + "_success"] = int(values["success"])
                result[name + "_final_distance_m"] = values["final_distance"]
            if study == "fragility":
                eligible = arms["published"]["success"]
                result["eligible"] = int(eligible)
                for group, names in (("pilot", ("pilot_1", "pilot_2")),
                                     ("target", ("target_1", "target_2", "target_3", "target_4"))):
                    result[group + "_any_regression"] = int(any(not arms[n]["success"] for n in names)) if eligible else ""
            output.append(result)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)


def export(base_eval, base_fit, followup_eval, followup_fit, out):
    out.mkdir(parents=True, exist_ok=True)
    write_archive(out / "paired_128.zip", fit_files(base_fit, "base") + shard_files(base_eval, range(4), "base"))
    with tempfile.TemporaryDirectory() as temp:
        fit_record, reports = public_receipts(followup_eval, followup_fit, Path(temp))
        write_archive(out / "paired_1024_a.zip", fit_files(followup_fit, "fragility", fit_record)
                      + shard_files(followup_eval, range(4), "fragility", reports))
        write_archive(out / "paired_1024_b.zip", shard_files(followup_eval, range(4, 8), "fragility", reports))
    write_outcomes(out / "outcomes_128.csv", base_eval, range(4), "base")
    write_outcomes(out / "outcomes_1024.csv", followup_eval, range(8), "fragility")
    manifest = {name: {"sha256": digest(out / name), "bytes": (out / name).stat().st_size}
                for name in ("paired_128.zip", "paired_1024_a.zip", "paired_1024_b.zip",
                             "outcomes_128.csv", "outcomes_1024.csv")}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base_eval", "base_fit", "followup_eval", "followup_fit", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    export(args.base_eval, args.base_fit, args.followup_eval, args.followup_fit, args.out)
