"""Check current and remembered component success on the released Minari Kitchen data."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import accumulate
import json
import math
from operator import or_
from pathlib import Path
import re
import subprocess

TASKS = ("microwave", "kettle", "light switch", "slide cabinet")
FULL = (1 << len(TASKS)) - 1
DATA_SHA256 = "5a4e44b8df1e3fcb7ccda28ed8fa7303cd2bd1cc636d7471e90ec6ea818446be"
METADATA_SHA256 = "63713c60753cdc366a74724d8e85b1512d0c6d2e8dbb19bdf91fadb8a2ba223c"


def fields(path, episode):
    paths = [f"/episode_{episode}/observations/{field}/{task}"
             for field in ("achieved_goal","desired_goal") for task in TASKS]
    paths.append(f"/episode_{episode}/rewards")
    flags = [arg for name in paths for arg in ("-d",name)]
    result = subprocess.run(["h5dump","-m","%.17g","-y","-w","0",*flags,str(path)],
                            check=True,capture_output=True,text=True)
    output = {}
    for name, buf in re.findall(r'DATASET "([^"]+)" \{(.*?)\n\}',result.stdout,re.S):
        size = re.search(r"DATASPACE\s+SIMPLE\s+\{\s*\(\s*([^)]*)\)",buf)
        shape = [int(x) for x in size[1].split(",")]
        block = re.search(r"\bDATA\s*\{(.*?)\}",buf,re.S)[1].strip()
        values = [float(v) for v in block.split(",")]
        if len(values)!=math.prod(shape) or not all(map(math.isfinite,values)):
            raise ValueError("Unexpected HDF5 numeric payload")
        width = math.prod(shape[1:])
        output[name.split("/",2)[2]] = [values[i:i+width] for i in range(0,len(values),width)]
    if len(output)!=len(paths):
        raise ValueError("Missing HDF5 fields")
    return output


def classify(masks, rewards):
    if len(masks)!=len(rewards)+1:
        raise ValueError("Expected one more observation than actions")
    history = list(accumulate(masks,or_))
    mismatch = sum(m.bit_count()!=reward for m,reward in zip(masks[1:],rewards,strict=True))
    mismatches = [old==FULL and current!=FULL for old,current in zip(history,masks)]
    first_ever = next((i for i,v in enumerate(history) if v==FULL),None)
    first_joint = next((i for i,v in enumerate(masks) if v==FULL),None)
    sustained_whole, sustained_part = set(), set()
    for p in range(len(TASKS)):
        bit = 1 << p
        inside = outside_after_full = outside = 0
        previously_stable = False
        for current,old in zip(masks,history):
            inside = inside+1 if current & bit else 0
            previously_stable |= inside>=5
            outside = outside+1 if not current & bit else 0
            outside_after_full = outside_after_full+1 if old==FULL and not current & bit else 0
            if previously_stable and outside>=5:
                sustained_part.add(TASKS[p])
            if outside_after_full>=5:
                sustained_whole.add(TASKS[p])
    return dict(actions=len(rewards), reward_mismatches=mismatch, observations=len(masks),
                ever_historical=first_ever is not None, ever_joint=first_joint is not None,
                first_historical_early=first_ever is not None and first_ever!=first_joint,
                final_historical=history[-1]==FULL, final_joint=masks[-1]==FULL,
                any_false_whole=any(mismatches), false_whole_observations=sum(mismatches),
                sustained_false_whole=bool(sustained_whole), sustained_false_components=sorted(sustained_whole),
                previously_correct_part_missing=any(old!=current for old,current in zip(history,masks)),
                sustained_previously_correct_part_missing=bool(sustained_part))


def analyze(directory):
    path = directory/"main_data.hdf5"
    metadata = directory/"metadata.json"
    if sha256(path.read_bytes()).hexdigest()!=DATA_SHA256 or sha256(metadata.read_bytes()).hexdigest()!=METADATA_SHA256:
        raise ValueError("Pinned public data did not match")
    meta = json.loads(metadata.read_text())
    config = json.loads(meta["env_spec"])["kwargs"]
    assert meta["total_episodes"]==19 and config["remove_task_when_completed"] is False
    assert set(config["tasks_to_complete"])==set(TASKS)
    rows=[]
    for episode in range(meta["total_episodes"]):
        tables=fields(path,episode)
        rewards=[r[0] for r in tables["rewards"]]
        masks=[0]*(len(rewards)+1)
        for p,t in enumerate(TASKS):
            actual=tables["observations/achieved_goal/"+t]
            target=tables["observations/desired_goal/"+t]
            if not len(target)==len(actual)==len(masks):
                raise ValueError("Incomplete component series")
            for i,(a,g) in enumerate(zip(actual,target)):
                if math.dist(a,g)<0.3:
                    masks[i] |= 1 << p
        rows.append(classify(masks,rewards))
    sums={k:sum(int(r[k]) for r in rows) for k in rows[0] if k!="sustained_false_components"}
    assert sums["actions"]==meta["total_steps"]
    components=Counter(t for row in rows for t in row["sustained_false_components"])
    return dict(source_sha256=DATA_SHA256, metadata_sha256=METADATA_SHA256,
                protocol_sha256=sha256(Path(__file__).with_name("kitchen_completion_check_20261128.json").read_bytes()).hexdigest(),
                episodes=len(rows), totals=sums, sustained_false_components=dict(components),
                native_step_rewards_verified=sums["reward_mismatches"]==0,
                meets_external_screen=sums["sustained_false_whole"]>=5,
                scope="Observed goal-coordinate thresholds in the complete-v2 release. No counterfactual robot actions were run.")


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    report=analyze(args.directory)
    with args.out.open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
    print(json.dumps(report["totals"]))
