# Does the pilot-update screen survive on pick-and-place? It does not beat a free signal.

We repeated the PandaPush start-selection test on a second skill, PandaPickAndPlace-v1, with the comparator, the cost accounting and the decision labels fixed before any simulation. The registered label is **no advantage over settling**. At equal simulation cost the free ranking found more later regressions than the pilot updates did. [Registered design](../pick_place_susceptibility_20261206.json) · [Platform note](../pick_place_platform_note_20261206.json) · [Analysis](analysis_3072.json) · [One row per start](data/outcomes_3072.csv)

The PandaPush study found that starts which failed under two pilot one-demonstration updates were enriched for starts that later failed under four other updates. Its margin over the cheapest strong alternative, the starts that settled into the goal latest under the unchanged policy, was four starts and was computed after the fact. The pilot screen also costs two extra simulations per start. [PandaPush results](../panda_push/README.md)

## Registered result on 3,072 sealed starts

The published TQC actor solved **2,994 of 3,072** starts. Each of the six one-demonstration updates lost 55–72 of those and rescued 54–68 of the 78 original failures, so overall success stayed between 2,976 and 2,996. A total of **207 previously solved starts** failed under at least one of the four target updates. The two pilot updates flagged 110 starts.

| Way of choosing 110 previously solved starts from the whole panel | Later regressions among 110 | Share of 207 found |
| --- | ---: | ---: |
| Fails under either of two pilot updates | 53 (48.2%) | 25.6% |
| Latest to settle under the original actor, registered main comparator | 58 (52.7%) | 28.0% |
| Farthest from goal at step 50 under the original actor | 20 (18.2%) | 9.7% |
| Random selection, expected | 7.6 (6.9%) | 3.7% |

The pilot screen minus the settling ranking is −1.67 regressions per 1,000 previously solved starts, with a start-level 95% bootstrap interval of −6.02 to +2.33. The two lists share 23 of their hits. Reordering starts tied at the settling cutoff (step 12) moves the settling count between 54 and 66. Against final distance the pilot screen keeps the PandaPush advantage, +11.02 per 1,000 (6.35 to 15.33).

The registered primary comparison charges the pilot screen its two extra episodes per start. Each third of the panel takes a turn being screened by pilots for 3,072 episodes, while the settling ranking spends the same 3,072 episodes on one unchanged rollout of every start and keeps an equally long list.

| Turn | Watch-list size | Regressions on the pilot list | Regressions on the settling list |
| --- | ---: | ---: | ---: |
| 0 | 39 | 17 | 27 |
| 1 | 43 | 24 | 29 |
| 2 | 28 | 12 | 19 |
| Sum | 110 | 53 | 75 |

That is −7.35 per 1,000 previously solved starts (−13.02 to −1.00). The interval excludes zero in the comparator's favour, which the design records as `cheap_comparator_better`. The pilot screen did not pay for its simulations on this task.

| Target update | Solved starts lost | Found by pilot list | Found by settling list |
| --- | ---: | ---: | ---: |
| 761002 | 70 | 17 | 25 |
| 761003 | 65 | 23 | 20 |
| 761004 | 62 | 13 | 19 |
| 761005 | 72 | 25 | 24 |

Goals on the table were more exposed: 133 of 995 previously solved starts regressed there (13.4%) against 74 of 1,999 with raised goals (3.7%).

## What ran

The teacher succeeded on 200 of 200 diagnostic seeds on its first contact with the physics and was not revised. Of those, 177 met every eligibility condition and 23 began closer than 9 cm. The first six demonstration seeds, 761000–761005, were all eligible. The unchanged actor solved 249 of 256 calibration starts (97.3%) with bitwise identical repeats, which opened the sealed panel. All 24 shards completed, 24,576 episodes, and every start's two unchanged runs matched byte for byte. Nothing was rerun and no threshold, comparator or update setting was changed after registration. The registration and platform note were committed locally before the first simulated step and had not been pushed, so their public timestamp postdates the job records.

## Seen afterwards, not registered

Regressions concentrate on particular starts. Under independence about 20 starts would fail under two or more of the six updates. The panel has 83. The mean pairwise Jaccard overlap between two updates' loss sets is 0.10, about ten times chance. Among starts that took 15 or more steps to settle, 62% regressed under some target update, against 5% of those settling before step 12.

The rescues look the same from the other side. Of the 78 starts the original actor failed, 34 were solved by all six updates and 63 by at least four. Losses and rescues nearly cancel for every update. This is what one would see if a small set of starts sits near a success boundary and almost any change to the actor flips some of them, with the demonstration's content playing little part. These runs cannot tell that apart from a demonstration-specific effect, because every perturbation tested here was a demonstration update. That control has since been run. Matched noise without any demonstration, and a one-micrometre move of the cube with the actor untouched, break and fix largely the same starts. [Control result](../churn_control/README.md) · [Per-start outcomes](data/outcomes_3072.csv)

## Why pick-and-place and not slide

Both tasks have a public TQC checkpoint in the same SB3 Zoo release and run on the packages already pinned for PandaPush. Pick-and-place adds grasping, a gripper action and goals above the table. In Panda-Gym 1.1.1 the slide goal lies 0.25–0.55 m ahead of the table origin with the robot base 0.6 m behind it, so a slide teacher has to strike the puck with a tuned impulse. A pick-and-place teacher can be closed-loop at every phase. The public metadata of the two checkpoints records 98 of the last 100 training episodes succeeding for pick-and-place and 79 of 100 for slide. Those are exploratory training episodes read from the checkpoint's text metadata, not an evaluation we ran. [Pick-and-place checkpoint](https://huggingface.co/sb3/tqc-PandaPickAndPlace-v1/tree/b1c430a05d0e9c229028f0bcd2f7a8abd0986315) · [Slide checkpoint](https://huggingface.co/sb3/tqc-PandaSlide-v1/tree/f3e022f2adf33d2371446c142aceb3a251e36b9e) · [Task source](https://github.com/qgallouedec/panda-gym/blob/v1.1.1/panda_gym/envs/tasks/pick_and_place.py)

## How a demonstration is accepted

The teacher opens above the cube, descends, closes, lifts clear, carries, then servos the cube to the goal while squeezing. It was written from the environment source before any simulation. A demonstration counts only if all of these hold, and every attempted seed is logged either way. [Teacher](pick_place_teacher.py) · [Collection stage](pick_place_susceptibility.py)

1. The cube starts at least 9 cm from the goal.
2. The environment's own success flag is true at step 50.
3. The flag is true on each of steps 46–50, so a cube passing through the goal does not qualify.
4. Distance recomputed from the stored cube and goal coordinates agrees with the native flag at every step.
5. Replaying the recorded actions in a separately rebuilt world reproduces the initial physical state and the whole trajectory byte for byte.
6. The demonstration file's SHA-256 is carried into the fit receipt and rechecked by the analysis.

The teacher may be revised only from its behaviour on 200 diagnostic seeds that are never demonstrations or test starts. The unit test of its phase logic uses a contact-free stand-in. Evidence that it grasps comes from the collection records in the first archive.

## What is compared and how cost is counted

One simulated 50-step episode is the unit of cost. Knowing whether the unchanged policy solves a start takes one episode and yields its settling time and final distance for free. The pilot screen takes two more. The sealed panel has 3,072 starts in three turns of 1,024. In each turn the pilot screen covers that turn's 1,024 starts for 3,072 episodes and flags K of them. With the same 3,072 episodes the settling ranking covers the whole panel and keeps its top K. The primary quantity is how many more later regressions sit on the pilot list than on the equally long settling list, summed over the three turns, per 1,000 previously solved starts. A second, cost-blind comparison ranks both methods over the same pool, as in PandaPush.

The result carries exactly one of five labels fixed in advance: insufficient events, update too destructive, pays for itself, informative but not cost-effective, or no advantage over settling. The thresholds and their order are in the registered design. On PandaPush the same-pool margin over settling would not have met them.

## Data and reproduction

Six archives hold the six demonstrations, the teacher diagnostics, the calibration gate, the fit receipt and all 24,576 sealed episodes with complete trajectories. Arrays use axes `(start, arm, step, feature)`. Observation columns are cube position (0–2), goal (3–5), hand position and velocity (6–11), finger width (12), cube position, rotation, linear and angular velocity (13–24), then time remaining (25). Actions are hand displacement (0–2) and finger command (3). The execution receipts keyed one source file by its absolute cluster path, so the public receipts keep file names only and retain the hashes of the originals. [Sizes and SHA-256 hashes](data/manifest.json) · [Packaging](export_pick_place_data.py)

```sh
mkdir -p measurements
for part in data/*.zip; do python -m zipfile -e "$part" measurements; done
python analyze_pick_place_susceptibility.py measurements/pick_place/eval measurements/pick_place/fit/fit.json --out measurements/analysis_3072.json
cmp analysis_3072.json measurements/analysis_3072.json
```

To regenerate the rollouts, run from a flat directory containing these files, the PandaPush Python files and the two JSON records, with the pinned CPython 3.10 environment.

```sh
python pick_place_susceptibility.py diagnose --out teacher_diagnostic   # teacher only, diagnostic seeds
python pick_place_susceptibility.py collect --out demos                 # first six eligible demonstrations
python pick_place_susceptibility.py calibrate --out gate                # unchanged actor, 256 starts, needs >= 70%
python pick_place_susceptibility.py fit --collection demos --gate gate/gate.json --out fit
for s in $(seq 0 23); do python pick_place_susceptibility.py evaluate --fit fit --shard "$s" --out "eval/shard_$s"; done
python analyze_pick_place_susceptibility.py eval fit/fit.json --out analysis_3072.json
```

About 25,600 episodes in total, CPU only. On the cluster a 128-start shard of 1,024 episodes took about four and a half minutes on one core. The rollout, teacher and stage scripts keep their pre-run status lines because their hashes are recorded in the receipts.

The tests below need only NumPy.

```sh
python -m unittest -q test_pick_place_teacher test_pick_place_analysis
```
