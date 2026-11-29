"""Verify the archived transitions and count paired robot-policy successes and regressions."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def file_sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()


def trace_sha(*arrays):
    h=hashlib.sha256()
    for a in arrays:
        h.update(str((a.dtype.str,a.shape)).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def verify(directory,receipt_sha):
    all_rows=[]
    reports=[]
    for shard in range(4):
        part=directory/f"shard_{shard}"
        report=json.loads((part/"report.json").read_text())
        assert report["completed"] and report["shard"]==shard and report["fit_sha256"]==receipt_sha
        assert file_sha(part/"per_seed.jsonl")==report["per_seed_sha256"]
        assert file_sha(part/"trajectories.npz")==report["trajectories_sha256"]
        rows=[json.loads(s) for s in (part/"per_seed.jsonl").read_text().splitlines()]
        with np.load(part/"trajectories.npz",allow_pickle=False) as data:
            names=data["arms"].tolist()
            assert names==report["arms"] and len(set(names))==13
            starts=data["initial"]
            obs,actions,rewards,success=(data[k] for k in ("obs","action","reward","success"))
            assert obs.shape==(32,13,51,25) and actions.shape==(32,13,50,3)
            assert rewards.shape==success.shape==(32,13,50)
            distances=np.linalg.norm(obs[:,:,:,0:3]-obs[:,:,:,3:6],axis=-1)
            assert np.isfinite(obs).all() and np.isfinite(actions).all() and np.abs(actions).max()<=1
            assert np.array_equal(success,distances[:,:,1:]<.05)
            assert np.array_equal(rewards,-(distances[:,:,1:]>.05).astype(float))
            assert np.array_equal(obs[:,:,0,:],np.broadcast_to(obs[:,0:1,0,:],obs[:,:,0,:].shape))
            assert np.array_equal(obs[:,:,:,3:6],np.broadcast_to(obs[:,:,0:1,3:6],obs[:,:,:,3:6].shape))
            clock=(1.-np.arange(51)/50.).astype(np.float32)
            assert np.array_equal(obs[:,:,:,-1],np.broadcast_to(clock,(32,13,51)))
            for base in ("published","warm"):
                a,b=names.index(base),names.index(base+"_repeat")
                for v in (obs,actions,rewards,success):
                    assert v[:,a].tobytes()==v[:,b].tobytes()
            expected=list(range(753000+32*shard,753032+32*shard))
            assert [r["seed"] for r in rows]==data["seed"].tolist()==expected
            for j,row in enumerate(rows):
                assert trace_sha(starts[j])==row["initial_sha256"]
                for k,n in enumerate(names):
                    rec=row["arms"][n]
                    assert rec["initial_sha256"]==row["initial_sha256"]
                    assert rec["trajectory_sha256"]==trace_sha(obs[j,k],actions[j,k],rewards[j,k],success[j,k])
                    assert rec["success"]==bool(success[j,k,-1]) and rec["ever"]==bool(success[j,k].any())
                    assert abs(rec["final_distance"]-distances[j,k,-1])<1e-12
        all_rows.extend(rows)
        reports.append(report)
    for f in ("protocol_sha256","eval_code_sha256","fit_sha256"):
        assert len({v[f] for v in reports})==1
    assert len({r["initial_sha256"] for r in all_rows})==128
    return all_rows,reports


def wilson(x,n):
    if not n:
        return None
    z=1.959963984540054
    p=x/n
    mid=(p+z*z/(2*n))/(1+z*z/n)
    radius=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/(1+z*z/n)
    return [max(0.,mid-radius),min(1.,mid+radius)]


def comparison(rows,base,update,mode):
    pairs=[(r["arms"][base][mode],r["arms"][update][mode]) for r in rows]
    n=len(pairs)
    old=sum(a for a,b in pairs)
    new=sum(b for a,b in pairs)
    lost=sum(a and not b for a,b in pairs)
    gained=sum(b and not a for a,b in pairs)
    return {"starts":n,"old_success":old,"new_success":new,"retained":old-lost,
            "failed_both":n-old-gained,"lost":lost,"gained":gained,
            "conditional_loss":lost/old if old else None,"conditional_loss_wilson95":wilson(lost,old),
            "net_points":100*(new-old)/n,"adequate_opportunity":old>=32,
            "lost_seeds":[r["seed"] for r in rows if r["arms"][base][mode] and not r["arms"][update][mode]],
            "gained_seeds":[r["seed"] for r in rows if not r["arms"][base][mode] and r["arms"][update][mode]]}


def replay_contrast(rows,added,mode):
    base=[r for r in rows if r["arms"]["warm"][mode]]
    votes=[(not r["arms"][added][mode],not r["arms"]["replay"][mode]) for r in base]
    only_new=sum(n and not c for n,c in votes)
    only_old=sum(c and not n for n,c in votes)
    d=only_new+only_old
    p=min(1.,2*sum(math.comb(d,i) for i in range(min(only_new,only_old)+1))/2**d) if d else 1.
    return {"warm_success":len(base),"only_new_failed":only_new,"only_replay_failed":only_old,
            "both_failed":sum(n and c for n,c in votes),"neither_failed":sum(not n and not c for n,c in votes),
            "mcnemar_exact_two_sided_descriptive":p}


def analyze(rows,fit):
    result={}
    for outcome in ("success","ever"):
        forks=[]
        for i,seed in enumerate(fit["new_seeds"]):
            forks.append({"demo_seed":seed,"direct":comparison(rows,"published",f"direct_{i}",outcome),
                          "with_replay":comparison(rows,"warm",f"added_{i}",outcome),
                          "matched_control":replay_contrast(rows,f"added_{i}",outcome)})
        result[outcome]={"warm_vs_published":comparison(rows,"published","warm",outcome),
                         "replay_vs_warm":comparison(rows,"warm","replay",outcome),"forks":forks}
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("eval",type=Path)
    p.add_argument("fit",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    fit=json.loads(args.fit.read_text())
    rows,reports=verify(args.eval,file_sha(args.fit))
    result={"verified_starts":len(rows),"native_episodes":sum(len(r["arms"]) for r in rows),
            "independent_demonstrations":fit["new_seeds"],"same_state_pairing_modes":{m:sum(r["mode"]==m for r in rows) for m in sorted({r["mode"] for r in rows})},
            "fit_sha256":file_sha(args.fit),"slurm_shards":[r["job"] for r in reports],**analyze(rows,fit)}
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
