"""Collect verified simulated demonstrations and fit the preregistered one-demo forks."""
import argparse
import copy
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from paired_panda_assets import digest
from paired_panda_rollout import (PushTeacher, World, episode, original_policy, policy_action,
                                  replay, setup_cpu, torch_obs)


def write_json(path, data):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def collect(start, out):
    accepted, attempts = [], []
    for seed in range(start,start+200):
        with World(seed) as w:
            row, data = episode(w, PushTeacher())
        rec = {"seed":seed, "initial_distance":row["initial_distance"],"success":row["success"],"accepted":False}
        attempts.append(rec)
        if row["initial_distance"]<0.09 or not row["success"]:
            continue
        with World(seed) as w:
            repeated, _ = episode(w, replay(data["action"]))
        if (row["trajectory_sha256"],row["initial_sha256"]) != (repeated["trajectory_sha256"],repeated["initial_sha256"]):
            raise RuntimeError(f"Scripted action replay differs at seed {seed}")
        rec.update(accepted=True, trajectory_sha256=row["trajectory_sha256"], initial_sha256=row["initial_sha256"])
        np.savez_compressed(out/f"demo_{seed}.npz",**data)
        accepted.append((seed,data))
        if len(accepted)==4:
            break
    return accepted, attempts


def actor_digest(actor):
    hasher = hashlib.sha256()
    for k,v in actor.state_dict().items():
        hasher.update(k.encode())
        hasher.update(v.detach().contiguous().cpu().numpy().tobytes())
    return hasher.hexdigest()


def select_batch(demos, draws):
    obs, act = [], []
    assert len(demos)==len(draws)
    for demo, fractions in zip(demos,draws):
        idx = (fractions*len(demo["action"])).astype(int)
        obs.append(demo["obs"][idx])
        act.append(demo["action"][idx])
    return torch_obs(np.concatenate(obs)),torch.as_tensor(np.concatenate(act),dtype=torch.float32)


def fit(make_actor, source_actor, optimizer_state, plan, width, seed):
    actor = make_actor()
    actor.load_state_dict(source_actor.state_dict(),strict=True)
    assert actor_digest(actor)==actor_digest(source_actor)
    actor.train()
    optimizer = torch.optim.Adam(actor.parameters(),lr=0.0001)
    if optimizer_state is not None:
        optimizer.load_state_dict(copy.deepcopy(optimizer_state))
    rng = np.random.RandomState(seed)
    losses=[]
    for step in range(24):
        demos = plan(step)
        x, y = select_batch(demos, rng.uniform(size=(len(demos),width)))
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(actor(x,deterministic=True), y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    actor.eval()
    return actor,optimizer.state_dict(),losses


def mse(actor,demo):
    with torch.inference_mode():
        x=torch_obs(demo["obs"][:-1])
        return float(torch.nn.functional.mse_loss(actor(x,deterministic=True),torch.as_tensor(demo["action"])))


def reuse_collection(source,out):
    log=json.loads((source/"collection.json").read_text())
    result=[]
    for key in ("previous","new"):
        group=[]
        for entry in log[key]:
            if not entry["accepted"]:
                continue
            seed=entry["seed"]
            path=source/f"demo_{seed}.npz"
            with np.load(path,allow_pickle=False) as record:
                data={k:record[k] for k in record.files}
            with World(seed) as w:
                check,rep=episode(w,replay(data["action"]))
            assert check["success"] and check["initial_distance"]>=0.09
            assert check["trajectory_sha256"]==entry["trajectory_sha256"] and check["initial_sha256"]==entry["initial_sha256"]
            assert all(data[k].tobytes()==rep[k].tobytes() for k in data)
            shutil.copyfile(path,out/path.name)
            group.append((seed,data))
        result.append(group)
    return result[0],result[1],log


def run(checkpoint, out, collection=None):
    setup_cpu()
    start=time.monotonic()
    out.mkdir(parents=True,exist_ok=True)
    if collection is None:
        attempts={}
        old,attempts["previous"]=collect(751000,out)
        new,attempts["new"]=collect(752000,out)
    else:
        old,new,attempts=reuse_collection(collection,out)
    write_json(out/"collection.json",attempts)
    if min(len(old),len(new))!=4:
        raise RuntimeError(f"Accepted {len(old)} previous and {len(new)} new demonstrations")
    with World(754000) as world:
        policy = original_policy(world, checkpoint)
    previous=[d for _,d in old]
    b0=policy.actor
    warm, opt, warm_loss=fit(policy.make_actor,b0,None,lambda step:previous,8,201)
    controls,_,replay_loss=fit(policy.make_actor,warm,opt,lambda step:[*previous,previous[step%4]],8,202)
    actors={"published":b0,"warm":warm,"replay":controls}
    loss_traces={"warm":warm_loss,"replay":replay_loss}
    fit_errors={}
    for i,(seed,demo) in enumerate(new):
        direct,_,loss_traces[f"direct_{i}"]=fit(policy.make_actor,b0,None,lambda step:[demo],40,202)
        added,_,loss_traces[f"added_{i}"]=fit(policy.make_actor,warm,opt,lambda step:[*previous,demo],8,202)
        actors[f"direct_{i}"]=direct
        actors[f"added_{i}"]=added
        fit_errors[str(seed)]={k:mse(a,demo) for k,a in
                                  (("published",b0),("direct",direct),("warm",warm),("added",added),("replay",controls))}
    state={k:copy.deepcopy(a.state_dict()) for k,a in actors.items()}
    torch.save(state,out/"actors.pt")
    hashes={k:actor_digest(a) for k,a in actors.items()}
    assert len(set(hashes.values()))==len(actors)
    validation=[]
    for seed in range(754000,754008):
        with World(seed) as world:
            policy.actor.load_state_dict(state["published"])
            first,_=episode(world,policy_action(policy))
            policy.actor.load_state_dict(state["added_0"])
            episode(world,policy_action(policy))
            policy.actor.load_state_dict(state["published"])
            last,_=episode(world,policy_action(policy))
        with World(seed) as world:
            fresh,_=episode(world,policy_action(policy))
        assert first["initial_sha256"]==fresh["initial_sha256"]
        validation.append({"seed":seed,"same_snapshot":first==last,"fresh_world":first==fresh})
    if not all(row["fresh_world"] for row in validation):
        raise RuntimeError("Deterministic actor was not reproducible in independently reconstructed worlds")
    mode="shared_snapshot" if all(r["same_snapshot"] for r in validation) else "fresh_world"
    report={"completed":True,"job":os.environ.get("SLURM_JOB_ID"),"seconds":time.monotonic()-start,
            "checkpoint_sha256":digest(checkpoint),"trained_sha256":digest(out/"actors.pt"),"actor_sha256":hashes,
            "previous_seeds":[s for s,_ in old],"new_seeds":[s for s,_ in new],
            "loss_curves":loss_traces,"new_demo_mse":fit_errors,"pair_validation":validation,"mode":mode,
            "protocol_sha256":digest(Path("paired_panda_protocol_20261129.json")),
            "sources_sha256":{f:digest(Path(f)) for f in ("paired_panda_fit.py","paired_panda_rollout.py",
                             "paired_panda_assets_20261129.json")}}
    write_json(out/"fit.json",report)
    print(json.dumps({k:report[k] for k in ("completed","seconds","previous_seeds","new_seeds","mode")}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,default=Path("assets/tqc-PandaPush-v1.zip"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--collection",type=Path)
    args=p.parse_args()
    run(args.checkpoint,args.out,args.collection)
