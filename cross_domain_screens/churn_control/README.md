# Is a regression after one new demonstration caused by the demonstration?

On pick-and-place, no. Gaussian noise added to the actor's weights, sized to change its actions as much as a one-demonstration update does, made previously solved starts fail as often as the demonstrations did and on largely the same starts. It also "rescued" the same original failures. The registered label for PandaPickAndPlace is **generic fragility**. On PandaPush the estimates point the same way, but one demonstration update had eight losses, below the registered minimum of ten, so its label is **insufficient events**. [Registered design](../churn_control_20261206.json) · [Pick-and-place analysis](analysis_pick_place.json) · [Push analysis](analysis_push.json)

The earlier studies taught a published policy with one correct demonstration and counted starts that flipped from success to failure. Every perturbation in those studies was a demonstration update, so they could not say whether the demonstration mattered. Here each sealed start was rerun under ten actors that contain no correct demonstration. The unchanged actor's trajectory had to match the earlier panel hash for hash on every start, which ties the new arms to the old ones. [Pick-and-place panel](../panda_pick_place/README.md) · [PandaPush panel](../panda_push/README.md)

## Control arms

Function size is the root mean square change in the deterministic action over 13,056 states the unchanged actor visits on 256 reference starts outside the panels. The six demonstration updates average 0.081 on pick-and-place and 0.051 on push, in units where each action coordinate spans −1 to 1.

| Arm | What it is | Function size, pick-and-place / push | Weight change relative to the actor's norm |
| --- | --- | ---: | ---: |
| Demonstration updates, 6 | 24 Adam steps on one verified demonstration | 0.058–0.098 / 0.039–0.060 | 0.05–0.07% |
| `noise_fn`, 4 | Gaussian direction with each layer's share of the change matched to the updates, scaled to the mean function size | 0.081 / 0.051 | 0.51–0.63% / 0.31–0.39% |
| `noise_small`, 2 | Same directions at a quarter of the function size | 0.020 / 0.013 | 0.14% / 0.08–0.09% |
| `noise_w`, 2 | Same directions at the updates' own weight norm | 0.008 / 0.009–0.011 | 0.06–0.07% |
| `shuffle`, 2 | The same update on a demonstration whose actions are permuted in time | 0.038, 0.066 / 0.050, 0.051 | 0.06–0.07% |

A random direction needs five to eleven times the weight change of a gradient step to move the actions equally far.

## Pick-and-place, 3,072 starts

The unchanged actor solves 2,994 starts and fails 78.

| Arm | Solved starts lost | Original failures now solved, of 78 |
| --- | ---: | ---: |
| Six demonstration updates | 55, 68, 70, 65, 62, 72 | 55, 68, 61, 62, 64, 54 |
| `noise_fn` 1–4 | 83, 78, 100, 77 | 61, 65, 58, 60 |
| `noise_small` 1–2 | 61, 49 | 61, 56 |
| `noise_w` 1–2 | 50, 44 | 57, 53 |
| `shuffle` 1–2 | 62, 75 | 63, 59 |

Matched noise loses 1.29 times as many starts as a demonstration update (95% bootstrap interval 1.14–1.48) and solves the same share of original failures (ratio 1.00, 0.94–1.08). A demonstration with its actions shuffled does what a correct one does. Noise ten times smaller in function size still loses 44–50 starts.

Losses under two different demonstration updates coincide 8.5 times more often than unrelated sets would. Losses under matched noise and a demonstration update coincide 7.3 times more often. The registered ratio is **R = 0.85** (0.73–0.98), above the registered bar of 0.5 for the lower end. Of the 37 starts lost under three or more demonstration updates, 32 are also lost under at least one of the four matched-noise arms. Of the 2,730 lost under none, 6.3% are.

As a screen, the two matched-noise arms need no demonstration and cost what the pilots cost. They flag 153 starts, 60 of which regress under a target demonstration update. The latest-settling ranking finds 69 at the same list length. The difference is −3.0 per 1,000 solved starts (−7.7 to +1.7).

## PandaPush, 1,024 starts

The unchanged actor solves 1,014 and fails 10. Demonstration updates lose 15, 11, 8, 11, 17, 11 and matched noise loses 17, 17, 16, 15. The loss ratio is 1.34 (1.00–1.77). The coincidence ratio is R = 1.21 (0.88–1.66), with lifts of 13.4 between demonstrations and 16.2 between noise and demonstrations. Because one demonstration update has eight losses the registered rule returns `insufficient_events`, and these figures are descriptive. The noise screen flags 32 starts and finds 12 of the 39 later regressions, against 7 for settling at that length (+4.9 per 1,000, −2.0 to +10.9) and 11 of 23 for the pilot screen.

## How small can the change be?

A second registered run shrank the noise and then left the actor alone and moved the cube instead. The readings were fixed in advance: a family *reproduces* the demonstration updates' losses if it loses at least half as many starts and its coincidence ratio R has a lower bound of at least 0.5. [Registered design](../sensitivity_floor_20261207.json) · [Pick-and-place analysis](floor_pick_place.json) · [Push analysis](floor_push.json)

| Pick-and-place arm | Action change (RMS) | Solved starts lost | Original failures solved, of 78 | R against demonstration updates | Reading |
| --- | ---: | ---: | ---: | ---: | --- |
| Six demonstration updates | 0.058–0.098 | 55–72 | 54–68 | 1 by definition | |
| Matched noise | 0.081 | 77–100 | 58–65 | 0.85 (0.73–0.98) | reproduces |
| Noise ÷ 16 | 0.005 | 54, 47 | 55, 55 | 1.00 (0.77–1.26) | reproduces |
| Noise ÷ 256 | 0.0003 | 39, 37 | 47, 46 | 1.06 (0.79–1.35) | reproduces |
| Noise ÷ 4096 | 0.00002 | 43, 40 | 40, 48 | 0.92 (0.68–1.19) | reproduces |
| Cube moved 1 µm, actor unchanged | 0 | 38 | 40 | 0.90 (0.58–1.27) | reproduces |
| Cube moved 10 µm | 0 | 41 | 47 | 1.09 (0.79–1.43) | reproduces |
| Cube moved 0.1 mm | 0 | 32 | 50 | 1.18 (0.81–1.58) | weaker, loss ratio 0.49 |
| Cube moved 1 mm | 0 | 53 | 61 | 0.81 (0.55–1.10) | reproduces |

Shrinking the perturbation four-thousand-fold removes about half of the losses and none of their selectivity. Moving the cube by one micrometre, with the published actor untouched, makes 38 previously solved starts fail and 40 previously failed starts succeed. Between 65% and 78% of each demonstration update's losses fall on starts that at least one of the 18 arms without any demonstration also breaks. Of the 78 starts the published actor fails, 77 are solved by at least one of those arms.

On PandaPush the counts are too small for most readings. Noise ÷ 16 loses 9 and 16 starts and reads as reproducing. Noise ÷ 256 and ÷ 4096 lose 6–8, and nudges of 1 µm to 0.1 mm lose 4–9, all under the registered minimum of ten and therefore read as *inert*, although their losses coincide with the demonstration updates' at lifts of 13–28. A 1 mm nudge loses 19, more than any demonstration update.

Success at step 50 is therefore not a stable property of a start and a policy for a few percent of starts in these benchmarks. On pick-and-place 464 of the 2,994 solved starts fail under at least one of the 18 arms that contain no demonstration.

## Does the demonstration show at larger updates?

A third registered run made the update 4 and 16 times longer, 96 and 384 Adam steps, and planted an effect to look for: the same update on a demonstration whose actions are shuffled in time. Each size has two correct updates, two shuffled ones and four noise arms matched in function size to the correct updates of that size. The fitting loop had to reproduce the stored 24-step weights bit for bit before it was used at other sizes. The registration stated in advance that a larger loss count alone cannot separate wrong content from larger size, and that only losses on different starts can. [Registered design](../update_size_20261207.json) · [Pick-and-place analysis](size_pick_place.json) · [Push analysis](size_push.json)

| Pick-and-place, of 2,994 solved | Action change of the correct updates | Correct demonstration loses | Shuffled demonstration loses | Matched noise loses | Original failures solved, of 78: correct / shuffled / noise |
| --- | ---: | ---: | ---: | ---: | ---: |
| 24 steps | 0.058, 0.075 | 70, 65 | 62, 75 | 83, 78, 100, 77 | 61, 62 / 63, 59 / 58–65 |
| 96 steps | 0.197, 0.248 | 523, 93 | 141, 133 | 221, 231, 430, 170 | 64, 66 / 61, 62 / 59–65 |
| 384 steps | 0.286, 0.322 | 1,912, 262 | 2,000, 610 | 609, 512, 1,159, 378 | 49, 72 / 46, 60 / 53–55 |

| PandaPush, of 1,014 solved | Action change of the correct updates | Correct demonstration loses | Shuffled demonstration loses | Matched noise loses | Original failures solved, of 10: correct / shuffled / noise |
| --- | ---: | ---: | ---: | ---: | ---: |
| 24 steps | 0.060, 0.057 | 8, 11 | 15, 14 | 17, 17, 16, 15 | 7, 8 / 8, 6 / 6–9 |
| 96 steps | 0.156, 0.184 | 32, 44 | 56, 22 | 229, 85, 74, 90 | 9, 8 / 6, 9 / 5–9 |
| 384 steps | 0.331, 0.320 | 402, 349 | 213, 239 | 712, 877, 313, 325 | 7, 5 / 5, 6 / 0–7 |

The registered readings, with start-level bootstrap intervals:

| Task and size | Planted effect detected | Shuffled minus correct, mean losses | Correct exceeds the floor |
| --- | --- | ---: | --- |
| Pick-and-place, 96 | no. Shuffled updates lose 126 fewer than the noise (−147.5 to −105.0), lift ratio 1.08 (0.91–1.28) | −171.0 (−198.5 to −144.0) | yes, +45.0 (18.8 to 71.5) |
| Pick-and-place, 384 | yes, by count only: +640.5 (603.0 to 677.2), lift ratio 1.01 (0.97–1.07) | +218.0 (187.0 to 249.0) | yes, +422.5 (387.0 to 458.2) |
| PandaPush, 96 | no. −80.5 (−92.5 to −68.8), lift ratio 1.89 (1.54–2.32) | +1.0 (−10.5 to 12.5) | no |
| PandaPush, 384 | no. −330.8 (−352.8 to −309.0), lift ratio 1.06 (1.03–1.10) | −149.5 (−178.5 to −120.5) | no |

The planted effect was found in one of four comparisons, and there only through the count, which the registration said does not separate content from size. One of the two shuffled updates in that comparison is also larger in function size than either correct one (0.417 against 0.286 and 0.322). The location criterion never fired: at every size the shuffled updates, the correct updates and the noise lose the same starts more often than chance, never different ones. The sign of shuffled minus correct is negative on pick-and-place at 96 steps, positive at 384, and negative on PandaPush at 384. The registered `content_matters` reading is true once, and the registered `no_power_shown` reading, defined on pick-and-place, is not triggered because of that one detection. Read together, this run does not show that the comparison can tell a correct demonstration from a shuffled one by which starts fail or how many.

What it shows instead was not among the registered readings and is descriptive.

**A longer update on one correct demonstration breaks the policy.** At 384 steps the two correct pick-and-place updates solve 1,131 and 2,804 of 3,072 starts where the published actor solves 2,994. On PandaPush they solve 619 and 670 of 1,024 against 1,014. Over the same range the update does learn the demonstration: the mean squared error between the actor and the teacher on the demonstrated trajectory falls from 0.46 and 0.25 to 0.019 and 0.067 on pick-and-place and from 0.32 and 0.39 to 0.018 and 0.014 on push, while the shuffled updates stay at 0.19–0.41 and 0.11–0.14. The demonstration's content is visible in the fit and absent from the pattern of failures.

**Original failures are solved no more often.** Between 46 and 72 of the 78 pick-and-place failures are solved under every arm at both larger sizes. At 24 steps the demonstration updates solved 54–68, and a one-micrometre nudge with the actor untouched solved 40.

**Arms of one kind differ by multiples.** Two correct demonstrations at 96 steps lose 523 and 93 starts. Four noise directions of identical function size lose 170 to 430. The intervals above resample starts and treat the arms as fixed, so they describe these two demonstrations, these two permutations and these four directions. They say little about another demonstration. The action change on reference states, which was used to match sizes, does not predict the damage.

**Losses are not arranged around the demonstrated start.** An exploratory check written after these results ranked the solved starts by how far their cube and goal lie from the demonstration's. The chance that a lost start lies farther away than a kept one is 0.43–0.64 for an update's own demonstration across both tasks and all three sizes. It is 0.51–0.72 for the other demonstration's update and 0.36–0.71 for noise, neither of which can know where that demonstration was. [Check](explore_locality.py) · [Pick-and-place](locality_pick_place.json) · [Push](locality_push.json)

A plausible reason for the damage, not tested here, is that the scripted teacher and the published actor solve the task with different motions. Their actions already differ by 0.25–0.46 in mean squared error on the teacher's own trajectory, so cloning one trajectory more closely moves the actor toward a different controller on 50 states and leaves it unconstrained elsewhere.

## What this changes

A count of starts that a one-demonstration update breaks or fixes is, on these two tasks, mostly a count of starts that sit close to the success boundary. A few percent of starts flip under almost any small change to the actor, in both directions, and net success barely moves. Attributing a paired flip to the content of an update needs a matched perturbation that lacks that content. Predicting which starts will regress is then the problem of finding fragile starts, which is why a free signal from the unchanged rollout did as well as trial updates.

At no size tested did the starts that fail after a one-demonstration update depend on what the demonstration contained. Small updates flip the fragile few percent, as any small change does. Larger ones break the policy, as noise of that size does. An update method that keeps the old behaviour on other states, for example by distilling the old actor while cloning the new demonstration, was not tested. Whatever it does, a few percent of starts flip under a one-micrometre change of the scene, so paired flips of that order are not evidence about the method.

This covers one pretrained actor per task, one scripted teacher family, plain behaviour cloning at three update sizes with two demonstrations each beyond the first size, Gaussian noise with layer norms matched to the updates and a nudge of one body along one axis, all in one PyBullet build. It says nothing yet about human demonstrations, other update rules or hardware, where noise is never zero. [A reusable version of this comparison](../../flipfloor/README.md)

## Data and reproduction

The archives hold the fit receipts, shard reports and one record per start and arm with success, distances and trajectory hashes, for the control, the shrinking-noise and nudge run, and the update-size run. `arms_pick_place.csv` and `arms_push.csv` give the 0/1 success of all 43 arms per start. Complete trajectories of the new arms are kept on the cluster and are not in the repository. The earlier panels' archives supply the demonstration arms and the unchanged trajectories used for settling time. [Sizes and SHA-256 hashes](data/manifest.json) · [Arm construction and rollout](churn_control.py) · [Scoring](analyze_churn_control.py) · [Larger updates](update_size.py) · [Their scoring](analyze_update_size.py)

```sh
mkdir -p panels control
for z in ../panda_pick_place/data/*.zip ../panda_push/data/paired_1024_*.zip; do python -m zipfile -e "$z" panels; done
for z in data/control_*.zip; do python -m zipfile -e "$z" control; done
python analyze_churn_control.py pick_place panels/pick_place/eval control/pick_place/eval control/pick_place/fit/fit.json --out control/pick_place.json
python analyze_churn_control.py push panels/fragility/eval control/push/eval control/push/fit/fit.json --out control/push.json
cmp analysis_pick_place.json control/pick_place.json
cmp analysis_push.json control/push.json
mkdir -p floor
for z in data/floor_*.zip; do python -m zipfile -e "$z" floor; done
python analyze_sensitivity_floor.py pick_place panels/pick_place/eval control/pick_place/eval floor/pick_place/eval floor/pick_place/fit/fit.json --out floor/pick_place.json
python analyze_sensitivity_floor.py push panels/fragility/eval control/push/eval floor/push/eval floor/push/fit/fit.json --out floor/push.json
cmp floor_pick_place.json floor/pick_place.json
cmp floor_push.json floor/push.jsonmkdir -p size
for z in data/size_*.zip; do python -m zipfile -e "$z" size; done
python analyze_update_size.py data/arms_pick_place.csv --fit control/pick_place/fit/fit.json size/pick_place/fit/fit.json --out size/pick_place.json
python analyze_update_size.py data/arms_push.csv --fit control/push/fit/fit.json size/push/fit/fit.json --out size/push.json
cmp size_pick_place.json size/pick_place.json
cmp size_push.json size/push.json
```

```sh
python -m unittest -q test_churn_control
python -m pytest -q test_update_size.py
```
