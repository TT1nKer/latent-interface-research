"""Observable door layouts, teaching queries and checked physical execution in BabyAI."""
from collections import deque
from dataclasses import dataclass
from fractions import Fraction

import gymnasium as gym
import minigrid  # Registers the native environments.
from minigrid.core.actions import Actions
from minigrid.envs.babyai.core.verifier import ObjDesc, OpenInstr


ORIENTATIONS = {"original": (), "left": (Actions.left,), "right": (Actions.right,),
                "back": (Actions.right, Actions.right)}
OFFSETS = {"original": 0, "left": -1, "right": 1, "back": 2}
DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))
LOCATIONS = ("front", "behind", "left", "right")
ENVIRONMENT = "BabyAI-OpenDoorDebug-v0"
Position = tuple[int, int]


@dataclass
class DoorView:
    colors: dict[Position, str]
    routes: dict[Position, tuple]
    targets: dict[str, frozenset[Position]]

    def compatible(self, beliefs, door):
        return tuple(h for h in beliefs if door in self.targets[h])

    def expert_choice(self, meaning, style):
        sign = {"near": 1, "far": -1}[style]
        return min(self.targets[meaning], key=lambda pos: (sign * len(self.routes[pos]), pos))

    def decide(self, beliefs):
        if not beliefs:
            raise ValueError("An action needs at least one compatible meaning")
        return min(self.colors, key=lambda pos: (
            -len(self.compatible(beliefs, pos)), len(self.routes[pos]), pos,
        ))


def routes_to_doors(start, heading, floor, doors):
    origin = (*start, heading)
    queue = deque([(origin, ())])
    seen = {origin}
    routes = {}
    while queue and len(routes) < len(doors):
        (x, y, facing), route = queue.popleft()
        dx, dy = DIRECTIONS[facing]
        front = (x + dx, y + dy)
        if front in doors and front not in routes:
            routes[front] = (*route, Actions.toggle)
        moves = [(Actions.left, (x, y, (facing - 1) % 4)),
                 (Actions.right, (x, y, (facing + 1) % 4))]
        if front in floor:
            moves.insert(0, (Actions.forward, (*front, facing)))
        for action, state in moves:
            if state not in seen:
                queue.append((state, (*route, action)))
                seen.add(state)
    if set(routes) != set(doors):
        raise ValueError("At least one closed door is unreachable")
    return routes


@dataclass
class Room:
    start: Position
    heading: int
    floor: frozenset[Position]
    colors: dict[Position, str]

    def view(self, orientation):
        heading = (self.heading + OFFSETS[orientation]) % 4
        dx, dy = DIRECTIONS[heading]
        targets = {label: set() for label in (*self.colors.values(), *LOCATIONS)}
        for (x, y), color in self.colors.items():
            position = (x, y)
            targets[color].add(position)
            x_offset, y_offset = x - self.start[0], y - self.start[1]
            forward = x_offset * dx + y_offset * dy
            right = -x_offset * dy + y_offset * dx
            if forward:
                targets["front" if forward > 0 else "behind"].add(position)
            if right:
                targets["right" if right > 0 else "left"].add(position)
        if len(targets) != 8 or not all(targets.values()):
            raise ValueError("Expected four distinct colors and four satisfiable location goals")
        return DoorView(self.colors, routes_to_doors(self.start, heading, self.floor, self.colors),
                        {h: frozenset(items) for h, items in targets.items()})


def choose_query(views, beliefs, assume_nearest=False):
    """Minimize worst surviving meanings, then their expectation and physical setup cost."""
    def score(orientation):
        view = views[orientation]
        if assume_nearest:
            answers = [(view.expert_choice(h, "near"),) for h in beliefs]
        else:
            answers = [view.targets[h] for h in beliefs]
        remaining = {pos: sum(pos in options for options in answers) for pos in view.colors}
        expected_sum = sum(Fraction(sum(remaining[pos] for pos in options), len(options))
                           for options in answers)
        return max(remaining.values()), expected_sum, len(ORIENTATIONS[orientation])

    return min(ORIENTATIONS, key=score)


class NativeEvaluator:
    """Only this evaluator and the demonstrator receive the hidden goal."""
    def __init__(self):
        self.env = gym.make(ENVIRONMENT).unwrapped
        self.rooms = {}
        self.views = {}
        self.receipts = {}

    def view(self, seed, orientation="original"):
        if seed not in self.rooms:
            self.env.reset(seed=seed)
            grid = self.env.grid
            colors, floor = {}, set()
            for x in range(grid.width):
                for y in range(grid.height):
                    cell = grid.get(x, y)
                    if cell is None:
                        floor.add((x, y))
                    elif cell.type == "door":
                        if cell.is_open or cell.is_locked:
                            raise ValueError("The source room must have closed, unlocked doors")
                        colors[x, y] = cell.color
            self.rooms[seed] = Room(tuple(map(int, self.env.agent_pos)), int(self.env.agent_dir),
                                    frozenset(floor), colors)
        key = seed, orientation
        if key not in self.views:
            self.views[key] = self.rooms[seed].view(orientation)
        return self.views[key]

    def start_episode(self, seed, orientation, meaning):
        """Prepare the requested starting pose, then bind the native goal at that pose."""
        view = self.view(seed, orientation)
        env = self.env
        env.reset(seed=seed)
        for turn in ORIENTATIONS[orientation]:
            _, _, terminated, truncated, _ = env.step(turn)
            if terminated or truncated:
                raise ValueError("The teaching setup ended the episode")

        desc = ObjDesc("door", loc=meaning) if meaning in LOCATIONS else ObjDesc("door", color=meaning)
        env.instrs = OpenInstr(desc, strict=True)
        env.instrs.reset_verifier(env)
        env.mission = env.instrs.surface(env)
        if frozenset(map(tuple, desc.obj_poss)) != view.targets[meaning]:
            raise ValueError("Independent compatibility calculation disagrees with the native verifier")
        return view

    def run(self, seed, orientation, meaning, target):
        """Replay a unique plan once. Check the native terminal reward and the door actually opened."""
        key = seed, orientation, meaning, target
        if key in self.receipts:
            return self.receipts[key]
        view = self.start_episode(seed, orientation, meaning)
        env = self.env
        route = view.routes[target]
        for step, action in enumerate(route, start=1):
            _, reward, terminated, truncated, _ = env.step(action)
            if truncated or terminated != (step == len(route)):
                raise ValueError("A strict door attempt must terminate on its first toggle")
        actual = tuple(map(int, env.front_pos))
        success = bool(reward > 0)
        if actual != target or not env.grid.get(*actual).is_open:
            raise ValueError("Native execution opened a different door")
        if success != (target in view.targets[meaning]):
            raise ValueError("Native terminal reward disagrees with the chosen goal and door")
        self.receipts[key] = success
        return success
