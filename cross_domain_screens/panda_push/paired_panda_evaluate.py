"""Run every actor fork from the matched PandaPush start and retain the actual histories."""
import argparse
import json
import os
import platform
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from paired_panda_assets import digest
from paired_panda_fit import actor_digest, write_json
from paired_panda_rollout import World, episode, original_policy, policy_action, setup_cpu


ARMS=("published","warm","replay","direct_0","added_0","direct_1","added_1",
      "direct_2","added_2","direct_3","added_3","warm_repeat","published_repeat")


def paired(seed,policy,forks,mode):
    rows,arrays={},{}
    with (World(seed) if mode=="shared_snapshot" else nullcontext(None)) as shared:
        for arm in ARMS:
            name=arm.removesuffix("_repeat")
            if name not in forks:
                raise KeyError(name)
            policy.actor.load_state_dict(forks[name],strict=True)
            with (nullcontext(shared) if shared is not None else World(seed)) as world:
                rows[arm],arrays[arm]=episode(world,policy_action(policy))
    consistent = (len({r["initial_sha256"] for r in rows.values()})==1
                  and rows["warm"]==rows["warm_repeat"]
                  and rows["published"]==rows["published_repeat"])
    return consistent, rows, arrays


def run(fit_dir,out,shard):
    setup_cpu()
    start=time.monotonic()
    receipt=json.loads((fit_dir/"fit.json").read_text())
    checkpoint=Path("assets/tqc-PandaPush-v1.zip")
    assert receipt["completed"] and digest(fit_dir/"actors.pt")==receipt["trained_sha256"]
    assert digest(checkpoint)==receipt["checkpoint_sha256"]
    for file,sha in receipt["sources_sha256"].items():
        assert digest(Path(file))==sha
    protocol_sha=digest(Path("paired_panda_protocol_20261129.json"))
    assert receipt["protocol_sha256"]==protocol_sha
    forks=torch.load(fit_dir/"actors.pt",map_location="cpu",weights_only=True)
    with World(754000) as w:
        policy=original_policy(w,checkpoint)
    assert actor_digest(policy.actor)==receipt["actor_sha256"]["published"]
    for name,weights in forks.items():
        policy.actor.load_state_dict(weights,strict=True)
        assert actor_digest(policy.actor)==receipt["actor_sha256"][name]
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    recorded={key:[] for key in ("initial","obs","action","reward","success")}
    for seed in range(753000+32*shard,753032+32*shard):
        mode=receipt["mode"]
        ok,scores,traces=paired(seed,policy,forks,mode)
        fallback=False
        if not ok and mode=="shared_snapshot":
            fallback=True
            mode="fresh_world"
            ok,scores,traces=paired(seed,policy,forks,mode)
        if not ok:
            write_json(out/f"invalid_{seed}.json",{"seed":seed,"mode":mode,"arms":scores})
            raise RuntimeError(f"Physical or trajectory pairing failed at {seed}")
        rows.append({"seed":seed,"mode":mode,"shared_pairing_fallback":fallback,
                     "initial_sha256":scores["published"]["initial_sha256"],"arms":scores})
        recorded["initial"].append(traces["published"]["initial"])
        for key in ("obs","action","reward","success"):
            recorded[key].append(np.stack([traces[arm][key] for arm in ARMS]))
        if len(rows)%8==0:
            print(f"Verified {len(rows)}/32 full matched initial states",flush=True)
    with (out/"per_seed.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row,allow_nan=False)+"\n")
    np.savez_compressed(out/"trajectories.npz", seed=np.array([r["seed"] for r in rows]),
                        arms=np.array(ARMS), **{k:np.stack(v) for k,v in recorded.items()})
    report={"completed":True,"shard":shard,"job":os.environ.get("SLURM_JOB_ID"),
            "array":os.environ.get("SLURM_ARRAY_JOB_ID"),"seconds":time.monotonic()-start,
            "n":len(rows),"arms":ARMS,"first_seed":rows[0]["seed"],"last_seed":rows[-1]["seed"],
            "protocol_sha256":protocol_sha,"fit_sha256":digest(fit_dir/"fit.json"),
            "eval_code_sha256":digest(Path(__file__)), "per_seed_sha256":digest(out/"per_seed.jsonl"),
            "trajectories_sha256":digest(out/"trajectories.npz"),
            "same_snapshot_fallbacks":sum(r["shared_pairing_fallback"] for r in rows),
            "runtime":{"python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__}}
    write_json(out/"report.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit",type=Path,required=True)
    p.add_argument("--shard",type=int,choices=range(4),required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    run(args.fit,args.out,args.shard)
