"""Read the Rice human-demonstration release and score the archived estimates."""

import ast
import hashlib
import io
import itertools
import json
import pickle
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


SYMBOLS = ("r", "g", "b", "y", "o1", "o2")
MODES = ("base", "random", "informed")
NEVER = 10**9
PERMS = tuple(itertools.permutations(range(4)))
MANIFEST_SHA = "f21ba3194e5ed7676878bc2362827cf3b11ad9d50e463ec699a35aed0b18e53b"
DEFAULT_DATA = Path("../.research-assets/human_temporal_sobti")


class LiteralReader(pickle.Unpickler):
    def find_class(self, *args):
        raise ValueError("Executable pickle entries are unsupported")


@dataclass(frozen=True)
class Rule:
    forbidden: tuple
    required: tuple
    edges: tuple

    def accepts(self, first, strong=False, strict=False):
        if any(first[i] != NEVER for i in self.forbidden):
            return False
        if any(first[i] == NEVER for i in self.required):
            return False
        for pred, succ in self.edges:
            if first[pred] == NEVER and (strong or first[succ] != NEVER):
                return False
            if first[succ] != NEVER:
                if first[pred] > first[succ] or (strict and first[pred] == first[succ]):
                    return False
        return True


def parse_rule(raw):
    assert set(raw) == {"global", "eventual", "order"}
    forbidden = []
    for token in raw["global"]:
        assert token.startswith("NOT ")
        forbidden.append(SYMBOLS.index(token[4:]))
    required = tuple(sorted(SYMBOLS.index(s) for s in raw["eventual"]))
    edges = []
    for clause in raw["order"].split(" & "):
        if clause in SYMBOLS:
            continue
        match = re.fullmatch(r"NOT (\w+) UNTIL (\w+)", clause)
        if not match:
            raise ValueError(clause)
        succ, pred = match.groups()
        edges.append((SYMBOLS.index(pred), SYMBOLS.index(succ)))
    return Rule(tuple(sorted(forbidden)), required, tuple(sorted(edges)))


def first_visits(trace):
    first = [NEVER] * len(SYMBOLS)
    for t, frame in enumerate(trace):
        assert len(frame) == len(SYMBOLS)
        for i, (token, name) in enumerate(zip(frame, SYMBOLS)):
            if token == name:
                first[i] = min(first[i], t)
            elif token != f"NOT {name}":
                raise ValueError(frame)
    return tuple(first)


@lru_cache(None)
def observation(first):
    assert NEVER not in first[:4]
    linearizations = sum(1 << i for i, p in enumerate(PERMS)
                         if all(first[a] <= first[b] for a, b in zip(p, p[1:])))
    contact = int(first[4] != NEVER) + 2 * int(first[5] != NEVER)
    assert linearizations
    return linearizations, contact


def read_archive(root=DEFAULT_DATA):
    manifest_bytes = (root / "manifest.json").read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != MANIFEST_SHA:
        raise ValueError("Unrecognized source manifest")
    files = json.loads(manifest_bytes)["files"]

    def get(rel):
        data = (root / rel).read_bytes()
        if hashlib.sha256(data).hexdigest() != files[rel]:
            raise ValueError(rel)
        return data

    truth = {}
    trials = {}
    for group in range(1, 5):
        truth[group] = parse_rule(ast.literal_eval(get(f"constraint{group}/truth.txt").decode()))
        for person, mode in itertools.product(range(1, 6), MODES):
            path = f"constraint{group}/{person}{group}_{mode}"
            data = LiteralReader(io.BytesIO(get(path))).load()
            assert set(data) == {"demos", "formulae", "distances", "times"}
            assert all(len(x) == 10 for x in data.values())
            for t in range(10):
                trials[group, person, mode, t] = (
                    first_visits(data["demos"][t]), parse_rule(data["formulae"][t]),
                    data["distances"][t])
    table = dict(truth)
    table[4] = Rule((4, 5), truth[4].required, truth[4].edges)
    assert len(trials) == 600 and len(files) == 65
    return trials, {"file": truth, "table": table}


def native_analysis(trials, truth, native_distance):
    """Exact integer comparisons on fixed folds, all trials of the fitted person excluded."""
    keys = tuple(trials)
    people = [(g, p) for g in range(1, 5) for p in range(1, 6)]
    firsts = tuple(trials[k][0] for k in keys)

    @lru_cache(None)
    def accepts(rule, strong=False):
        return sum(1 << i for i, first in enumerate(firsts) if rule.accepts(first, strong))

    def tally(counter, label, delta):
        direction = "gain" if delta > 0 else "loss" if delta < 0 else "tie"
        counter[f"{label}_{direction}"] += 1

    rows = {}
    overlap = Counter()
    overlap_people = set()
    witness = None
    for group in range(1, 5):
        valid = accepts(truth[group])
        counts = Counter()
        for g, person in people:
            if g != group:
                continue
            held = sum(1 << i for i,k in enumerate(keys) if k[:2] != (group, person))
            own_group = sum(1 << i for i,k in enumerate(keys) if k[0] == group and k[1] != person)
            pos, neg = held & valid, held & ~valid
            assert pos and neg
            own_pos = own_group & valid
            n_pos, n_neg = pos.bit_count(), neg.bit_count()
            for mode in MODES:
                prefix = True
                for t in range(10):
                    key = (group, person, mode, t)
                    first, current, error = trials[key]
                    is_valid = truth[group].accepts(first)
                    counts["traces"] += 1
                    counts["valid_traces"] += is_valid
                    counts["valid_with_strict_ties"] += truth[group].accepts(first, strict=True)
                    prefix &= is_valid
                    if not t or not prefix:
                        continue
                    counts["valid_prefix_updates"] += 1
                    _, old, last_error = trials[group, person, mode, t-1]
                    if native_distance:
                        tally(counts, "archived_jaccard", last_error - error)
                    for strong in (False, True):
                        before, after = accepts(old, strong), accepts(current, strong)
                        plus, minus = after & ~before, before & ~after
                        d_tp = (plus & pos).bit_count() - (minus & pos).bit_count()
                        d_fp = (plus & neg).bit_count() - (minus & neg).bit_count()
                        prefix_name = "strong" if strong else "weak"
                        tally(counts, f"{prefix_name}_balanced", d_tp * n_neg - d_fp * n_pos)
                        tally(counts, f"{prefix_name}_own_positive",
                              (plus & own_pos).bit_count() - (minus & own_pos).bit_count())
                        counts[f"{prefix_name}_held_positive_newly_rejected"] += (minus & pos).bit_count()
                        counts[f"{prefix_name}_held_negative_newly_accepted"] += (plus & neg).bit_count()
                        counts[f"{prefix_name}_own_positive_newly_rejected"] += (minus & own_pos).bit_count()
                        if native_distance and not strong:
                            direction = "better" if error < last_error else "worse" if error > last_error else "equal"
                            lost = (minus & own_pos).bit_count()
                            gained = (plus & own_pos).bit_count()
                            overlap[f"{direction}_{'with_loss' if lost else 'without_loss'}"] += 1
                            if direction == "better" and lost:
                                overlap_people.add((group, person))
                                overlap["better_with_net_loss"] += gained < lost
                                if witness is None:
                                    witness = dict(instruction=group, mode=mode, demonstration_number=t+1,
                                        source_error_before=last_error, source_error_after=error,
                                        valid_held_human_traces=own_pos.bit_count(), newly_rejected=lost,
                                        newly_accepted=gained)
        rows[group] = dict(counts)
    result = {"counts_by_instruction": rows, "total": dict(sum((Counter(r) for r in rows.values()), Counter()))}
    if native_distance:
        result["posthoc_released_metric_and_individual_regressions"] = {
            "updates": dict(overlap), "distinct_demonstrators_with_better_metric_and_loss": len(overlap_people),
            "first_witness_in_source_traversal": witness}
    return result
