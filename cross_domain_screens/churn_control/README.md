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

## What this changes

A count of starts that a one-demonstration update breaks or fixes is, on these two tasks, mostly a count of starts that sit close to the success boundary. A few percent of starts flip under almost any small change to the actor, in both directions, and net success barely moves. Attributing a paired flip to the content of an update needs a matched perturbation that lacks that content. Predicting which starts will regress is then the problem of finding fragile starts, which is why a free signal from the unchanged rollout did as well as trial updates.

This covers one pretrained actor per task, one scripted teacher family, one update size and Gaussian noise with layer norms matched to the updates. It says nothing yet about human demonstrations, larger updates or hardware.

## Data and reproduction

The archives hold the fit receipts, shard reports and one record per start and arm with success, distances and trajectory hashes. Complete control trajectories are kept on the cluster and are not in the repository. The earlier panels' archives supply the demonstration arms and the unchanged trajectories used for settling time. [Sizes and SHA-256 hashes](data/manifest.json) · [Arm construction and rollout](churn_control.py) · [Scoring](analyze_churn_control.py)

```sh
mkdir -p panels control
for z in ../panda_pick_place/data/*.zip ../panda_push/data/paired_1024_*.zip; do python -m zipfile -e "$z" panels; done
for z in data/control_*.zip; do python -m zipfile -e "$z" control; done
python analyze_churn_control.py pick_place panels/pick_place/eval control/pick_place/eval control/pick_place/fit/fit.json --out control/pick_place.json
python analyze_churn_control.py push panels/fragility/eval control/push/eval control/push/fit/fit.json --out control/push.json
cmp analysis_pick_place.json control/pick_place.json
cmp analysis_push.json control/push.json
```

```sh
python -m unittest -q test_churn_control
```
