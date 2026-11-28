"""Predict target indices using only the two fine-action transcripts and source marks."""
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
from statistics import mean

from analyze_assembly101_part_context import cosine_squared, noun_vectors
from occurrence_reliability_inputs import key

POLICIES = ("edit_first", "parts_first", "rank_sum")
COMPARATORS = ("edit", "parts", *POLICIES, "landmark_order")


def positions(tokens):
    index = defaultdict(list)
    for i, token in enumerate(tokens):
        index[token].append(i)
    return index


def prefix_costs(xs, ys, coordinates):
    """Unit-cost edit prefix distances at the requested cells in linear row space."""
    wanted = defaultdict(list)
    for i, j in coordinates:
        wanted[i].append(j)
    if not wanted:
        return {}
    max_row = max(wanted)
    width = max(j for _, j in coordinates)
    before = list(range(width + 1))
    cells = {(0, j): j for j in wanted[0]}
    for i, x in enumerate(xs[:max_row], 1):
        row = [i]
        for j in range(1, width + 1):
            row.append(min(row[-1] + 1, before[j] + 1, before[j-1] + (x != ys[j-1])))
        for j in wanted.get(i, ()):
            cells[i, j] = row[j]
        before = row
    return cells


def anchor_costs(xs, ys, coordinates):
    """Force the two anchor indices to match; both prediction directions share costs."""
    forward = prefix_costs(xs, ys, coordinates)
    n, m = len(xs) - 1, len(ys) - 1
    backward = prefix_costs(xs[::-1], ys[::-1], {(n-i, m-j) for i, j in coordinates})
    return {(i, j): value + backward[n-i, m-j] for (i, j), value in forward.items()}


def doubled_midranks(scores):
    counts = Counter(scores)
    ranks, better = {}, 0
    for score in sorted(counts):
        ranks[score] = 2 * better + counts[score] - 1
        better += counts[score]
    return [ranks[s] for s in scores]


def landmark_weight(xindex, yindex):
    common = [tok for tok in xindex.keys() & yindex.keys() if len(xindex[tok]) == len(yindex[tok]) == 1]
    order = [yindex[tok][0] for tok in sorted(common, key=lambda tok: xindex[tok][0])]
    total = len(order) * (len(order)-1) // 2
    if not total:
        return Fraction(1, 2)
    reversed_pairs = sum(a>b for a, b in combinations(order, 2))
    return Fraction(max(0, total - 2*reversed_pairs), total)


def policies(source_i, candidates, edits, source_vec, target_vec, weight, reverse):
    es = doubled_midranks([edits[j, source_i] if reverse else edits[source_i, j] for j in candidates])
    ps = doubled_midranks([-cosine_squared(source_vec[source_i], target_vec[j]) for j in candidates])
    num, den = weight.numerator, weight.denominator
    scores = {
        "edit": es, "parts": ps, "edit_first": list(zip(es, ps)), "parts_first": list(zip(ps, es)),
        "rank_sum": [e+p for e, p in zip(es, ps)],
        "landmark_order": [num*e + (den-num)*p for e, p in zip(es, ps)]
    }
    winners = {}
    for name, costs in scores.items():
        best = min(costs)
        winners[name] = tuple(j for j, cost in zip(candidates, costs) if cost == best)
    return winners


def fractional_credit(winners, gold):
    return Fraction(int(gold in winners), len(winners))


def mask_actions(tokens, noun):
    return [(None, n) if n == noun else (v, n) for v, n in tokens]


def calibration(tokens, indexes, vectors):
    noun_positions = [positions([n for _, n in seq]) for seq in tokens]
    unique = defaultdict(list)
    for tok in sorted(indexes[0].keys() & indexes[1].keys()):
        noun = tok[1]
        if min(len(p[noun]) for p in noun_positions) < 2:
            continue
        if all(len(index[tok]) == 1 for index in indexes):
            unique[noun].append((indexes[0][tok][0], indexes[1][tok][0]))
    result = [{}, {}]
    for noun in sorted(unique, key=lambda n: key("reliability-noun-v1", n))[:8]:
        exercises = unique[noun]
        left, right = (p[noun] for p in noun_positions)
        cells = {(i, j) for i, _ in exercises for j in right}
        cells.update((i, j) for _, j in exercises for i in left)
        masked = [mask_actions(seq, noun) for seq in tokens]
        edits = anchor_costs(*masked, cells)
        for side in (0, 1):
            scores = {name: [] for name in POLICIES}
            for ij in exercises:
                i, gold = ij[side], ij[1-side]
                winners = policies(i, noun_positions[1-side][noun], edits, vectors[side], vectors[1-side],
                                   Fraction(1, 2), reverse=bool(side))
                for name in POLICIES:
                    scores[name].append(fractional_credit(winners[name], gold))
            result[side][noun] = {name: mean(credits) for name, credits in scores.items()}
    return result


def choose(calibrated, query_noun):
    other = [scores for noun, scores in calibrated.items() if noun != query_noun]
    if not other:
        return ("rank_sum",), 0
    sums = {method: sum(s[method] for s in other) for method in POLICIES}
    best = max(sums.values())
    return tuple(m for m in POLICIES if sums[m] == best), len(other)


def predict(tokens):
    """Tabulate answers for every repeat using just the two unsegmented transcripts."""
    indexes = [positions(seq) for seq in tokens]
    vectors = [noun_vectors(seq) for seq in tokens]
    weight = landmark_weight(*indexes)
    repeated = sorted(t for t in indexes[0].keys() & indexes[1].keys() if all(len(idx[t]) >= 2 for idx in indexes))
    cells = {(i, j) for t in repeated for i in indexes[0][t] for j in indexes[1][t]}
    edits = anchor_costs(*tokens, cells)
    calibrated = calibration(tokens, indexes, vectors)
    predictions = [{}, {}]
    for side in (0, 1):
        for i in (i for t in repeated for i in indexes[side][t]):
            action = tokens[side][i]
            candidates = indexes[1-side][action]
            winners = policies(i, candidates, edits, vectors[side], vectors[1-side], weight, reverse=bool(side))
            selected, other_nouns = choose(calibrated[side], action[1])
            predictions[side][i] = (winners, selected, other_nouns, len(candidates))
    return predictions
