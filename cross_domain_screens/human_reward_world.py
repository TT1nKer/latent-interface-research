"""Reconstruct the published Ho et al. board and scores from inert data records."""

import hashlib
import heapq
import io
import itertools
import pickle
from collections import Counter
from functools import lru_cache
from pathlib import Path


DEFAULT_HO = Path("../.research-assets/temporal_sources_1129")
HASHES = {"comdem-e1-trajs.pkl":"08d9a439f17fb1c53548d878b67cc84576171b90a301aaa1052260e6f823a53b",
          "comdem-trials.pkl":"26100604d93537229d39a9fd188bef75f46caa44187e1f3f022ef0673b76f50e"}
BOARD = (".oooo.",".oppp.",".opccy",".oppc.",".cccc.")
HOME, GOAL = (0,2),(5,2)
DELTAS = {"<":(-1,0),">":(1,0),"^":(0,1),"v":(0,-1)}
REWARDS = tuple(itertools.product((0,1),repeat=3))
STARTS = tuple((x,y) for x in range(6) for y in range(5) if (x,y) not in (HOME,GOAL))


class Inert:
    def __new__(cls,*args):
        record=object.__new__(cls)
        record.args=args
        return record

    def __setstate__(self,state):
        self.state=state


class InertReader(pickle.Unpickler):
    """Replace every external pickle class/function with a passive state container."""
    def find_class(self,module,name):
        return Inert


def text_columns(root,name):
    data=(root/name).read_bytes()
    assert hashlib.sha256(data).hexdigest()==HASHES[name]
    blocks=InertReader(io.BytesIO(data)).load().state["_data"].state
    cols={}
    for labels,values in zip(blocks[2],blocks[1]):
        names=labels.args[1]["data"].state[-1]
        rows=values.state[1][1]
        array=values.state[-1]
        if isinstance(array,list):
            for j,label in enumerate(names):
                cols[label]=array[j*rows:(j+1)*rows]
    return cols


def tile(cell):
    x,y=cell
    return BOARD[4-y][x]


def next_cell(cell,action):
    x,y=cell
    dx,dy=DELTAS[action]
    return min(5,max(0,x+dx)),min(4,max(0,y+dy))


def counts(path):
    visits=Counter(tile(cell) for cell in path[1:])
    return tuple(visits[c] for c in "opc")


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


@lru_cache(None)
def best_route(start,weights):
    queue=[(0,0,(start,))]
    seen=set()
    while queue:
        cost,steps,path=heapq.heappop(queue)
        cell=path[-1]
        if cell in seen:
            continue
        seen.add(cell)
        if cell==GOAL:
            assert cost==dot(counts(path),weights)
            return path,cost
        for act in DELTAS:
            nxt=next_cell(cell,act)
            if nxt in seen:
                continue
            color=tile(nxt)
            fee=weights["opc".index(color)] if color in "opc" else 0
            heapq.heappush(queue,(cost+fee,steps+1,(*path,nxt)))
    raise ValueError(start)


def read_ho(root):
    records=text_columns(root,"comdem-e1-trajs.pkl")
    steps=text_columns(root,"comdem-trials.pkl")
    observed=set()
    for phase,(s,_),c in zip(steps["phase"],steps["stateaction"],steps["tile_color"]):
        if phase=="demonstration":
            assert c==tile(s)
            observed.add(s)
    assert observed==set(STARTS)|{HOME}
    rows={}
    optimum=tuple(best_route(HOME,h)[1] for h in REWARDS)
    for path,code,person,cond in zip(*(records[k] for k in ("traj","rf","participant","cond"))):
        actual=[HOME]
        for state,action in path:
            assert actual[-1]==state and state!=GOAL
            actual.append(next_cell(state,action))
        assert actual[-1]==GOAL
        exp=counts(actual)
        compat=sum(1<<i for i,(h,m) in enumerate(zip(REWARDS,optimum)) if dot(h,exp)==m)
        h=REWARDS.index(tuple(int(c=="x") for c in code))
        key=(h,cond,person)
        assert key not in rows and compat>0
        rows[key]=compat
    assert len(rows)==464 and len({k[2] for k in rows})==58
    return rows


def reward_menu(start):
    """Every simultaneous optimum is represented by a minimizer of a sum of its costs."""
    optimum=tuple(best_route(start,h)[1] for h in REWARDS)
    paths=set()
    for mask in range(1,256):
        weights=tuple(sum(h[k] for i,h in enumerate(REWARDS) if mask & (1<<i)) for k in range(3))
        paths.add(best_route(start,weights)[0])
    ordered=sorted(paths,key=lambda p:(len(p),p))
    return tuple((sum(1<<i for i,(h,m) in enumerate(zip(REWARDS,optimum)) if dot(counts(path),h)==m),path)
                 for path in ordered)
