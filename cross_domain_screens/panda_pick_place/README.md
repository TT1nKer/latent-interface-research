# Second skill: does the pilot-update screen survive on pick-and-place? (registered, not run)

**Status, 2026-12-06: nothing here has been simulated.** This directory holds a registered design, a scripted teacher, rollout and analysis code, and simulator-free unit tests. No PandaPickAndPlace episode, teacher rollout or actor update has been executed. There are no results. [Registered design](../pick_place_susceptibility_20261206.json) · [Pinned assets](../pick_place_assets_20261206.json)

The PandaPush study found that starts which failed under two pilot one-demonstration updates were enriched for starts that later failed under four other updates. Its margin over the cheapest strong alternative, the starts that settled into the goal latest under the unchanged policy, was four starts and was computed after the fact. The pilot screen also costs two extra simulations per start. This follow-up asks the same question on a different skill, with the settling-time ranking registered as the main comparator and the extra simulations charged. [PandaPush results](../panda_push/README.md)

## Why pick-and-place and not slide

Both tasks have a public TQC checkpoint in the same SB3 Zoo release and run on the packages already pinned for PandaPush. Pick-and-place adds grasping, a gripper action and goals above the table. In Panda-Gym 1.1.1 the slide goal lies 0.25–0.55 m ahead of the table origin with the robot base 0.6 m behind it, so a slide teacher has to strike the puck with a tuned impulse. A pick-and-place teacher can be closed-loop at every phase. The public metadata of the two checkpoints records 98 of the last 100 training episodes succeeding for pick-and-place and 79 of 100 for slide. Those are exploratory training episodes read from the checkpoint's text metadata, not an evaluation we ran. [Pick-and-place checkpoint](https://huggingface.co/sb3/tqc-PandaPickAndPlace-v1/tree/b1c430a05d0e9c229028f0bcd2f7a8abd0986315) · [Slide checkpoint](https://huggingface.co/sb3/tqc-PandaSlide-v1/tree/f3e022f2adf33d2371446c142aceb3a251e36b9e) · [Task source](https://github.com/qgallouedec/panda-gym/blob/v1.1.1/panda_gym/envs/tasks/pick_and_place.py)

## How a demonstration is accepted

The teacher opens above the cube, descends, closes, lifts clear, carries, then servos the cube to the goal while squeezing. It was written from the environment source and has never met the physics. A demonstration counts only if all of these hold, and every attempted seed is logged either way. [Teacher](pick_place_teacher.py) · [Collection stage](pick_place_susceptibility.py)

1. The cube starts at least 9 cm from the goal.
2. The environment's own success flag is true at step 50.
3. The flag is true on each of steps 46–50, so a cube passing through the goal does not qualify.
4. Distance recomputed from the stored cube and goal coordinates agrees with the native flag at every step.
5. Replaying the recorded actions in a separately rebuilt world reproduces the initial physical state and the whole trajectory byte for byte.
6. The demonstration file's SHA-256 is carried into the fit receipt and rechecked by the analysis.

The teacher may be revised only from its behaviour on 200 diagnostic seeds that are never demonstrations or test starts. The unit test of its phase logic uses a contact-free stand-in and is not evidence that it grasps anything.

## What is compared and how cost is counted

One simulated 50-step episode is the unit of cost. Knowing whether the unchanged policy solves a start takes one episode and yields its settling time and final distance for free. The pilot screen takes two more. The sealed panel has 3,072 starts in three turns of 1,024. In each turn the pilot screen covers that turn's 1,024 starts for 3,072 episodes and flags K of them. With the same 3,072 episodes the settling ranking covers the whole panel and keeps its top K. The primary quantity is how many more later regressions sit on the pilot list than on the equally long settling list, summed over the three turns, per 1,000 previously solved starts. A second, cost-blind comparison ranks both methods over the same pool, as in PandaPush.

The result will carry exactly one of five labels fixed in advance: insufficient events, update too destructive, pays for itself, informative but not cost-effective, or no advantage over settling. The thresholds and their order are in the registered design. On PandaPush the same-pool margin over settling would not have met them.

## Order of execution

Run from a flat directory containing these files, the PandaPush Python files and the two JSON records, with the pinned CPython 3.10 environment.

```sh
python pick_place_susceptibility.py diagnose --out teacher_diagnostic   # teacher only, diagnostic seeds
python pick_place_susceptibility.py collect --out demos                 # first six eligible demonstrations
python pick_place_susceptibility.py calibrate --out gate                # unchanged actor, 256 starts, needs >= 70%
python pick_place_susceptibility.py fit --collection demos --gate gate/gate.json --out fit
for s in $(seq 0 23); do python pick_place_susceptibility.py evaluate --fit fit --shard "$s" --out "eval/shard_$s"; done
python analyze_pick_place_susceptibility.py eval fit/fit.json --out analysis_3072.json
```

About 25,600 episodes in total, CPU only. The PandaPush archive recorded 1,664 episodes in roughly 280 core-seconds, which would put this near 70 core-minutes if pick-and-place steps cost the same. That speed is an extrapolation from the other task.

The tests below need only NumPy and can be run now.

```sh
python -m unittest -q test_pick_place_teacher test_pick_place_analysis
```
