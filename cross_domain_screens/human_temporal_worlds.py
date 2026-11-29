"""Exact finite-rule inference and physical grid routes for the human transfer experiment."""

import itertools
import math
import random
from collections import deque
from dataclasses import dataclass
from functools import lru_cache

from human_temporal_data import NEVER, PERMS


def make_orders():
    pairs = tuple(itertools.combinations(range(4), 2))
    orders = []
    for choices in itertools.product((-1, 0, 1), repeat=len(pairs)):
        edges = {(a, b) if c == 1 else (b, a) for (a, b), c in zip(pairs, choices) if c}
        if any((a, d) not in edges for a, b in edges for c, d in edges if b == c):
            continue
        mask = sum(1 << i for i, p in enumerate(PERMS) if all(p.index(a) < p.index(b) for a,b in edges))
        orders.append(mask)
    assert len(set(orders)) == len(orders) == 219
    return tuple(orders)


ORDERS = make_orders()
ALL_RULES = (1 << (4 * len(ORDERS))) - 1
NORMALIZER = math.lcm(*range(1, 25))
ACCEPTED = tuple(
    sum(1 << (4*i + forbidden) for i, order in enumerate(ORDERS) if order & (1 << perm)
        for forbidden in range(4) if not forbidden & contact)
    for perm, contact in itertools.product(range(24), range(4)))


def true_rule_bit(rule):
    perms = sum(1 << i for i,p in enumerate(PERMS) if all(p.index(a) < p.index(b) for a,b in rule.edges))
    forbid = sum(1 << (i - 4) for i in rule.forbidden)
    return 1 << (4 * ORDERS.index(perms) + forbid)


def outcome_truth(rule):
    """Evaluate the released rule directly, independent of version-space bitset indexing."""
    outcomes = []
    for p, contact in itertools.product(PERMS, range(4)):
        first = tuple(p.index(i)+2 for i in range(4)) + tuple(1 if contact & (1<<j) else NEVER for j in range(2))
        outcomes.append(rule.accepts(first))
    bit = true_rule_bit(rule)
    assert outcomes == [bool(bit & mask) for mask in ACCEPTED]
    return tuple(outcomes)


@dataclass(frozen=True)
class Belief:
    surviving: int
    tiers: tuple


@lru_cache(None)
def belief(obs, uniform=False):
    order_weights = []
    contact_weights = []
    for mask in ORDERS:
        n = mask.bit_count()
        weight = math.prod((mask & evidence).bit_count() * (NORMALIZER // n) for evidence, _ in obs)
        order_weights.append(int(weight != 0) if uniform else weight)
    for forbidden in range(4):
        possible = all(not forbidden & contact for _, contact in obs)
        weight = 2 ** (len(obs) * forbidden.bit_count()) if possible else 0
        contact_weights.append(int(weight != 0) if uniform else weight)
    survive = sum(1 << (4*i+f) for i,w in enumerate(order_weights) if w
                  for f,v in enumerate(contact_weights) if v)
    assert survive
    order_scores = [sum(w for mask, w in zip(ORDERS, order_weights) if mask & (1 << j)) for j in range(24)]
    contact_scores = [sum(w for f,w in enumerate(contact_weights) if not f & c) for c in range(4)]
    buckets = {}
    for j,(a,b) in enumerate(itertools.product(order_scores, contact_scores)):
        buckets[a*b] = buckets.get(a*b, 0) | (1 << j)
    return Belief(survive, tuple(buckets[k] for k in sorted(buckets, reverse=True)))


def neighbors(cell):
    r, c = divmod(cell, 5)
    return tuple(5*i+j for i,j in ((r-1,c),(r,c-1),(r,c+1),(r+1,c)) if 0 <= i < 5 and 0 <= j < 5)


NEIGHBORS = tuple(neighbors(i) for i in range(25))


@dataclass(frozen=True)
class Menu:
    feasible: int
    by_cost: tuple

    def choose(self, tiers):
        for tier in tiers:
            candidates = self.feasible & tier
            if candidates:
                for at_cost in self.by_cost:
                    overlap = at_cost & candidates
                    if overlap:
                        return (overlap & -overlap).bit_length() - 1
        raise ValueError("An exhaustive tier list must cover every route")


def grid_routes(seed):
    start, *tiles = random.Random(seed).sample(range(25), 7)
    colors, hazards = tiles[:4], tiles[4:]
    initial = (start, (), 0)
    parent = {initial: None}
    queue = deque([initial])
    shortest = {}
    while queue:
        state = queue.popleft()
        cell, order, contact = state
        for nxt in NEIGHBORS[cell]:
            new_order = order
            if nxt in colors:
                color = colors.index(nxt)
                if color not in order:
                    new_order = (*order, color)
            exposed = contact | (1 << hazards.index(nxt)) if nxt in hazards else contact
            if len(new_order) == 4:
                out = 4 * PERMS.index(new_order) + exposed
                if out in shortest:
                    continue
                route = [nxt]
                prev = state
                while prev is not None:
                    route.append(prev[0])
                    prev = parent[prev]
                route.reverse()
                assert route[0] == start and all(b in NEIGHBORS[a] for a,b in zip(route,route[1:]))
                visits = sorted((route.index(c), i) for i,c in enumerate(colors))
                actual_order = tuple(i for _,i in visits)
                assert visits[-1][0] == len(route)-1
                actual_contact = sum(1 << i for i,h in enumerate(hazards) if h in route)
                assert actual_order == new_order and actual_contact == exposed
                shortest[out] = len(route)-1
                continue
            dest = (nxt, new_order, exposed)
            if dest not in parent:
                parent[dest] = state
                queue.append(dest)
    grouped = {}
    for out, cost in shortest.items():
        grouped[cost] = grouped.get(cost, 0) | (1 << out)
    fastest = min(grouped)
    menus = []
    for delta in (2, float("inf"), 0):
        buckets = tuple(grouped[k] for k in sorted(grouped) if k <= fastest + delta)
        menus.append(Menu(sum(buckets), buckets))
    return tuple(menus), len(shortest), fastest


def safe_switch(old, new, surviving):
    return (ACCEPTED[old] & surviving & ~ACCEPTED[new]) == 0
