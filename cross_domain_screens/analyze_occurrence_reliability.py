"""Score the registered two-corpus, answer-blind repeated-action alignment test."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path
import random
from statistics import mean

from analyze_assembly101_occurrences import identify_marked_occurrences
from occurrence_reliability_inputs import PROTOCOL, digest, file_hash, load_assembly, load_holo
from occurrence_reliability_matchers import COMPARATORS, POLICIES, fractional_credit, predict

METHODS = (*COMPARATORS, "selector", "best_policy_given_answer", "uniform")


def score_panel(loader, assets):
    pairs, fine, coarse, provenance = loader(assets)
    roles, _ = identify_marked_occurrences(fine, coarse)
    rows = []
    for group, a, b in pairs:
        keys = sorted(roles[a].keys() & roles[b].keys())
        if not keys:
            continue
        events = (fine[a], fine[b])
        tokens = [[event[2:] for event in seq] for seq in events]
        indices = [{event: i for i, event in enumerate(seq)} for seq in events]
        marks = [{k: indices[s][roles[n][k][2]] for k in keys} for s, n in enumerate((a, b))]
        preds = predict(tokens)
        pair_id = digest((a, b))
        for k in keys:
            for side in (0, 1):
                i, gold = marks[side][k], marks[1-side][k]
                assert tokens[side][i] == tokens[1-side][gold] == k[:2]
                winners, selected, n_other, count = preds[side][i]
                credits = {name: fractional_credit(winners[name], gold) for name in COMPARATORS}
                credits["selector"] = mean(credits[m] for m in selected)
                credits["best_policy_given_answer"] = max(credits[m] for m in POLICIES)
                credits["uniform"] = Fraction(1, count)
                rows.append(dict(group=group, pair=pair_id, side=side, source_index=i, target_index=gold,
                                 n_candidates=count, available_calibration_nouns=n_other, chosen=list(selected),
                                 policies_disagree=len({winners[m] for m in POLICIES}) > 1,
                                 correct_credit={m: str(credits[m]) for m in METHODS}))
    return rows, provenance


def group_means(rows):
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["group"]].append(row)
    def rates(items):
        return {m: float(mean(Fraction(r["correct_credit"][m]) for r in items)) for m in METHODS}
    return {g: dict(n=len(items), pairs=len({r["pair"] for r in items}), rates=rates(items))
            for g, items in sorted(by_group.items())}, rates(rows) if rows else {}


def summarize(rows, provenance):
    groups, micro = group_means(rows)
    macro = {m: mean(g["rates"][m] for g in groups.values()) for m in METHODS} if groups else {}
    best = max((macro[m] for m in COMPARATORS), default=None)
    return dict(provenance=provenance, directed_markers=len(rows), groups=len(groups),
                contributing_recording_pairs=len({r["pair"] for r in rows}), micro=micro, macro=macro,
                best_comparators=[m for m in COMPARATORS if macro and abs(macro[m]-best) < 1e-12],
                primary_difference=macro["selector"]-best if macro else None,
                markers_with_other_calibration_nouns=sum(r["available_calibration_nouns"] > 0 for r in rows),
                markers_with_disagreeing_policy_predictions=sum(r["policies_disagree"] for r in rows),
                calibration_choice_counts=dict(sorted(Counter("+".join(r["chosen"]) for r in rows).items())),
                per_group=groups)


def draw_difference(group_rows, rng):
    n = len(group_rows)
    draw = [group_rows[rng.randrange(n)] for _ in range(n)]
    # One entry per comparator is the selector's paired advantage over it.
    return min(map(sum, zip(*draw))) / n


def quantile(sorted_values, probability):
    index = probability * (len(sorted_values)-1)
    lower = int(index)
    return sorted_values[lower] + (index-lower) * (sorted_values[min(lower+1, len(sorted_values)-1)]-sorted_values[lower])


def decision(panels):
    values = []
    covered = True
    for p in panels.values():
        covered &= p["groups"] >= 8 and p["directed_markers"] >= 100
        values.append([[r["rates"]["selector"] - r["rates"][m] for m in COMPARATORS]
                       for _, r in sorted(p["per_group"].items())])
    if not all(values):
        return dict(coverage_pass=False, keep=False, reason="A corpus has no labeled group")
    observed = mean(p["primary_difference"] for p in panels.values())
    rng = random.Random(20261128)
    sampled = sorted((draw_difference(values[0], rng) + draw_difference(values[1], rng)) / 2 for _ in range(5000))
    interval = [quantile(sampled, 0.025), quantile(sampled, 0.975)]
    nonnegative = all(p["primary_difference"] >= -1e-12 for p in panels.values())
    return dict(coverage_pass=covered, both_differences_nonnegative=nonnegative, equal_corpus_difference=observed,
                paired_group_bootstrap95=interval, exceeds_practical_threshold=observed >= 0.02,
                keep=bool(covered and nonnegative and observed >= 0.02 and interval[0] > 0))


def main(assets, out, detail):
    if out.exists() or detail.exists():
        raise FileExistsError("Use new result and per-marker paths")
    panels, all_rows = {}, []
    for corpus, loader in (("Assembly101", load_assembly), ("HoloAssist", load_holo)):
        rows, source = score_panel(loader, assets)
        panels[corpus] = summarize(rows, source)
        all_rows.extend(dict(corpus=corpus, **r) for r in rows)
    with detail.open("x") as f:
        for row in all_rows:
            f.write(json.dumps(row, separators=(",", ":"))+"\n")
    report = dict(protocol_sha256=file_hash(PROTOCOL), per_marker_file_sha256=file_hash(detail),
                  panels=panels, primary=decision(panels))
    with out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(report["primary"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("assets", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--detail", type=Path, required=True)
    args = cli.parse_args()
    main(args.assets, args.out, args.detail)
