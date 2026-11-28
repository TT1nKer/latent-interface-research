"""IPC Blocks World execution, a constructive planner, and observation from RGB diagrams."""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
import re

from PIL import Image, ImageDraw

TABLE = -1
DOMAIN_HASH = "3ef85edaf88fac8dd668e6e0b49657551b94c37940d8c424eb9c27429f980d3d"
MANIFEST_HASH = "5bef4852d2d54c61d9441c8bd59eb5ea9f04000598c8c5dc7bcc552ad307bdfd"


def fingerprint(text):
    return sha256(text.encode()).digest()


def parse_pddl(raw):
    tokens = re.findall(r"\(|\)|[^\s()]+", re.sub(r";[^\n]*", "", raw.lower()))
    stack = [[]]
    for token in tokens:
        if token == "(":
            stack.append([])
        elif token == ")":
            node = stack.pop()
            stack[-1].append(node)
        else:
            stack[-1].append(token)
    if len(stack) != 1 or len(stack[0]) != 1:
        raise ValueError("Malformed PDDL")
    return stack[0][0]


def conjunction(expr):
    return expr[1:] if expr[0] == "and" else [expr]


class Domain:
    def __init__(self, raw):
        spec = parse_pddl(raw)
        self.schemas = {}
        for node in spec[1:]:
            if node[0] == ":action":
                data = dict(zip(node[2::2], node[3::2]))
                params = [x for x in data[":parameters"] if x.startswith("?")]
                effects = conjunction(data[":effect"])
                self.schemas[node[1]] = (
                    params, conjunction(data[":precondition"]),
                    [expr for expr in effects if expr[0] != "not"],
                    [expr[1] for expr in effects if expr[0] == "not"])
        if set(self.schemas) != {"pick-up", "put-down", "stack", "unstack"}:
            raise ValueError("Unexpected domain")

    @lru_cache(maxsize=14000)
    def grounded(self, command):
        params, pre, add, delete = self.schemas[command[0]]
        args = dict(zip(params, command[1:], strict=True))
        def bind(group):
            return frozenset((predicate, *(args[arg] for arg in variables)) for predicate, *variables in group)
        return bind(pre), bind(add), bind(delete)

    def apply(self, facts, command):
        pre, add, delete = self.grounded(command)
        if not pre <= facts:
            return False
        facts.difference_update(delete)
        facts.update(add)
        return True


def facts_of(state):
    facts = {("handempty",)}
    occupied = set(state)
    for x, y in enumerate(state):
        facts.add(("ontable", x) if y == TABLE else ("on", x, y))
        if x not in occupied:
            facts.add(("clear", x))
    return facts


def on_relations(state):
    return frozenset((x, y) for x, y in enumerate(state) if y != TABLE)


@dataclass(frozen=True)
class Problem:
    name: str
    start: tuple
    chain: tuple

    @property
    def goal(self):
        return dict(zip(self.chain, self.chain[1:]))


def load_environment(directory):
    manifest = directory/"manifest.json"
    if sha256(manifest.read_bytes()).hexdigest() != MANIFEST_HASH:
        raise ValueError("Source manifest checksum mismatch")
    expected = json.loads(manifest.read_text())["files"]
    for name, digest in expected.items():
        if sha256((directory/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed upstream file {name}")
    assert expected["domain.pddl"] == DOMAIN_HASH
    domain = Domain((directory/"domain.pddl").read_text())
    problems = []
    for path in sorted(directory.glob("instance-*.pddl")):
        if path.name not in expected:
            raise ValueError("Unpinned instance")
        sections = {node[0]: node[1:] for node in parse_pddl(path.read_text())[1:]}
        names = sections[":objects"]
        names = sorted(names[:names.index("-")], key=lambda x: fingerprint(f"repair-color|{path.name}|{x}"))
        ids = {name: i for i, name in enumerate(names)}
        state = [None]*len(ids)
        original_facts = set()
        for pred, *vs in sections[":init"]:
            fact = (pred, *(ids[x] for x in vs))
            original_facts.add(fact)
            if pred == "on":
                state[fact[1]] = fact[2]
            elif pred == "ontable":
                state[fact[1]] = TABLE
        assert None not in state and original_facts == facts_of(state)
        goal = {}
        for pred, x, y in conjunction(sections[":goal"][0]):
            assert pred == "on"
            goal[ids[x]] = ids[y]
        tops = set(goal)-set(goal.values())
        assert len(tops) == 1
        chain = [tops.pop()]
        while chain[-1] in goal:
            assert goal[chain[-1]] not in chain
            chain.append(goal[chain[-1]])
        assert len(chain) == len(names)
        problems.append(Problem(path.stem, tuple(state), tuple(chain)))
    if len(problems) != 102:
        raise ValueError("Incomplete official panel")
    return domain, problems


def transfer(x, old, new):
    first = ("pick-up", x) if old == TABLE else ("unstack", x, old)
    second = ("put-down", x) if new == TABLE else ("stack", x, new)
    return first, second


def set_support(state, block, dest):
    return (*state[:block], dest, *state[block+1:])


def plan(start, goal, priority=frozenset(), pending=frozenset()):
    """Settle reachable final links first; clear blockers to the table when needed."""
    state = start
    commands = []
    involved = set(goal) | (set(goal.values()) - {TABLE})
    while any(state[x] != y for x, y in goal.items()):
        clear = set(range(len(state))) - set(state)
        settled = set()
        for x in range(len(state)):
            chain = []
            y = x
            while y != TABLE and y not in settled and state[y] == goal.get(y, TABLE):
                chain.append(y)
                y = state[y]
            if y == TABLE or y in settled:
                settled.update(chain)
        ready = [x for x, y in goal.items() if x in clear and state[x] != y and
                 (y == TABLE or (y in clear and y in settled))]
        if ready:
            def rank(x):
                link = (x, goal[x])
                return (link not in priority, link not in pending, x)
            x = min(ready, key=rank)
            dest = goal[x]
        else:
            def blocks_needed_tower(x):
                while x != TABLE and x not in involved:
                    x = state[x]
                return x != TABLE
            x = min(x for x in clear - settled if state[x] != TABLE and blocks_needed_tower(x))
            dest = TABLE
        commands.extend(transfer(x, state[x], dest))
        state = set_support(state, x, dest)
        if len(commands) > 4*len(start):
            raise RuntimeError("Nonterminating constructive planner")
    return commands


def trajectory(domain, start, commands):
    """Generate legal demonstrations and interventions, cross-checked against PDDL."""
    facts = facts_of(start)
    states = [start]
    for a, b in zip(commands[::2], commands[1::2], strict=True):
        if a[1] != b[1] or not domain.apply(facts, a) or not domain.apply(facts, b):
            raise ValueError(f"Illegal demonstration or intervention transfer {a}, {b}")
        dest = TABLE if b[0] == "put-down" else b[2]
        state = set_support(states[-1], a[1], dest)
        if facts != facts_of(state):
            raise ValueError("Parsed PDDL and diagram states diverged")
        states.append(state)
    return states


def rollout(domain, physical, commands, true_goal, budgets):
    """Score only at policy stop or at each deadline. Never expose the goal to the policy."""
    facts = facts_of(physical)
    scored = {}
    wanted = {("on", x, y) for x, y in true_goal.items()}
    invalid = used = 0
    for budget in sorted(budgets):
        until = min(len(commands), 2*budget)
        for command in commands[used:until]:
            invalid += not domain.apply(facts, command)
        used = until
        scored[budget] = dict(success=wanted <= facts, primitives=used, illegal=invalid)
    return scored


def color(i):
    return ((73*i+51) % 251 + 1, (97*i+89) % 251 + 1, (113*i+127) % 251 + 1)


PALETTE = {color(i): i for i in range(64)}


def render(state, layout):
    above = {y: x for x, y in enumerate(state) if y != TABLE}
    roots = sorted((x for x, y in enumerate(state) if y == TABLE),
                   key=lambda x: fingerprint(f"repair-view|{layout}|{x}"))
    towers = []
    for root in roots:
        tower = [root]
        while tower[-1] in above:
            tower.append(above[tower[-1]])
        towers.append(tower)
    height = max(map(len, towers))
    img = Image.new("RGB", (3*len(towers), 3*height), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    for column, tower in enumerate(towers):
        for level, x in enumerate(tower):
            left, top = 3*column, 3*(height-1-level)
            draw.rectangle((left, top, left+1, top+1), fill=color(x))
    return img


def read_scene(img):
    pixels = img.load()
    support = {}
    for col in range(1, img.width, 3):
        below = TABLE
        for row in range(img.height-2, -1, -3):
            rgb = pixels[col, row]
            if rgb == (0, 0, 0):
                break
            x = PALETTE[rgb]
            if x in support:
                raise ValueError("Duplicate block color")
            support[x] = below
            below = x
    return tuple(support[i] for i in range(len(support)))


@lru_cache(maxsize=384)
def observe(state, layout):
    decoded = read_scene(render(state, layout))
    if decoded != state:
        raise ValueError("RGB decoder failed to recover the observed structure")
    return decoded
