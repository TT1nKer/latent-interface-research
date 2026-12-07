"""Unregistered diagnostics on seeds 770000-770127: where does the published actor fail and the teacher succeed?"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import pick_place_rollout as rollout
from paired_panda_fit import write_json
from paired_panda_rollout import policy_action, setup_cpu
from pick_place_teacher import PickPlaceTeacher
from shifted_world import SHIFTS, shifted

SEEDS = range(770000, 770128)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-fit", type=Path, required=True, help="directory with the matched-noise actors")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    setup_cpu()
    args.out.mkdir(parents=True, exist_ok=True)
    with rollout.World(762000) as world:
        policy = rollout.original_policy(world, "assets/tqc-PandaPickAndPlace-v1.zip")
    weights = torch.load(args.control_fit / "actors.pt", map_location="cpu", weights_only=True)
    actors = {"published": weights["published"], "noise_fn_1": weights["noise_fn_1"], "noise_fn_2": weights["noise_fn_2"]}
    result = {}
    for name, shift in SHIFTS.items():
        rows = []
        for seed in SEEDS:
            row = {"seed": seed}
            for arm, state in actors.items():
                policy.actor.load_state_dict(state, strict=True)
                with shifted(seed, **shift) as world:
                    summary = rollout.episode(world, policy_action(policy))[0]
                row[arm] = summary["success"]
                if arm == "published":
                    row.update(final_distance=summary["final_distance"], goal_height=summary["goal_height"],
                               maximum_cube_height=summary["maximum_cube_height"])
            teacher = PickPlaceTeacher()
            with shifted(seed, **shift) as world:
                summary = rollout.episode(world, teacher)[0]
            row.update(teacher=summary["success"], teacher_held=summary["held"], teacher_final=summary["final_distance"])
            rows.append(row)
        ok = np.array([r["published"] for r in rows])
        result[name] = {
            "shift": shift, "published": int(ok.sum()), "teacher": int(sum(r["teacher"] for r in rows)),
            "teacher_held": int(sum(r["teacher_held"] for r in rows)),
            "noise_fn_1": int(sum(r["noise_fn_1"] for r in rows)), "noise_fn_2": int(sum(r["noise_fn_2"] for r in rows)),
            "published_failures_also_failed_by_both_noise": int(sum(not r["published"] and not r["noise_fn_1"]
                                                                    and not r["noise_fn_2"] for r in rows)),
            "published_failures_teacher_solves": int(sum(not r["published"] and r["teacher_held"] for r in rows)),
            "rows": rows,
        }
        print(name, {k: v for k, v in result[name].items() if k not in ("rows", "shift")}, flush=True)
    write_json(args.out / "diagnose_shift.json", {"completed": True, "n": len(SEEDS), "shifts": result})


if __name__ == "__main__":
    main()
