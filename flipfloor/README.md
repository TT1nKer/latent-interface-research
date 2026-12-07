# flipfloor

Before saying a policy update broke some starts or fixed others, measure how many starts flip under changes of the same size that carry none of the update's content. `flipfloor` builds those changes for a PyTorch policy and scores the comparison on paired starts.

It exists because of a result in this repository. On two simulated manipulation tasks, a one-demonstration update to a published policy lost 55–72 previously solved pick-and-place starts and solved 54–68 of the 78 it used to fail. Gaussian weight noise sized to move the actions equally far lost 77–100 and solved 58–65, on largely the same starts. A demonstration with its actions shuffled in time did the same. Counted naively, each of those would read as an update with regressions and fixes. [Control experiment](../cross_domain_screens/churn_control/README.md)

## Score a table of outcomes

One row per start, one 0/1 success column per arm. The baseline is the unchanged policy, the update is what you want to judge, and the floor is two or more perturbed copies of the baseline. NumPy is the only dependency for this step.

```sh
python -m flipfloor cross_domain_screens/churn_control/data/arms_pick_place.csv --baseline published --update target_1 --floor noise_fn_1 noise_fn_2 noise_fn_3 noise_fn_4
```

```text
3072 paired starts: baseline solves 2994, fails 78
  update arm(s) : lose 70 solved starts, fix 61 failed starts (net -9)
  floor arm(s)  : lose 77 to 100 solved starts, fix 58 to 65 failed starts (net -42 to -13)
  losses, update / floor : 0.83  (95% 0.64 to 1.03)
  fixes,  update / floor : 1.00  (95% 0.89 to 1.11)
  losses beyond the floor: -14.5 per update arm  (95% -31.25 to 2.50)
  same starts? lift update-floor 7.1, floor-floor 5.2, ratio 1.36 (95% 1.00 to 1.82)
  update losses on starts no floor arm breaks: 35  (fragile starts: 277)
  agreement with the baseline beyond chance: update 0.18, floor 0.13 to 0.19
  verdict: indistinguishable from the floor: these flips do not need the update's content to explain them
```

From Python, `flip_report(baseline, update, floor)` takes boolean arrays and returns the same numbers as a dataclass. `--json` prints them all.

## Build the floor for your own policy

`matched_noise` needs the module, a function that evaluates it on fixed reference inputs, and the updated weights to imitate. It draws a Gaussian direction, gives each tensor the share of the change that the update gave it, and scales the whole direction until the outputs move as far as the update moved them. This step needs PyTorch.

```python
import torch
from flipfloor import matched_noise

states = torch.as_tensor(reference_states)            # states the unchanged policy visits, not test starts
forward = lambda actor: actor(states)                 # deterministic actions
floor_weights = [matched_noise(actor, forward, like=updated_state_dict, seed=s)[0] for s in range(4)]
```

Roll out the baseline, the update and each floor copy from identical starts, record success per start, and pass the table to the scorer. The simulator must repeat exactly for an unchanged policy, otherwise run-to-run noise is part of every arm and has to be measured first.

## Reading the report

| Line | Meaning |
| --- | --- |
| lose / fix | Starts that go from solved to failed, and from failed to solved, relative to the baseline |
| losses, update / floor | Mean losses per update arm over mean losses per floor arm, with a start-level bootstrap interval |
| losses beyond the floor | The same comparison as a difference in starts |
| lift | How much more often two arms lose the same start than unrelated sets of those sizes would. The ratio compares update-with-floor against floor-with-floor |
| update losses on starts no floor arm breaks | Losses that the floor arms you ran do not account for. With few floor arms this overstates the update's share |
| agreement with the baseline beyond chance | Cohen's kappa between an arm's outcomes and the baseline's on identical starts. 1 means the start decides the outcome. Near 0 means running the same starts tells you little more than running fresh ones, so pairing buys little |
| caution | Printed when floor arms differ from each other by more than a factor of two in losses, or when update arms sit on different sides of the floor's range. The intervals resample starts and hold the arms fixed |

The verdict attributes flips to the update only when it loses more starts than the floor, or loses them in different places (upper end of the lift ratio below 0.5). A larger count on the same fragile starts is reported separately, because a bigger perturbation of any kind produces it.

## What larger updates showed

The same comparison was run with updates 4 and 16 times longer and with a shuffled demonstration planted as an effect to find. It found the planted effect in one of four comparisons and only by count. Noise directions of identical function size lost between 170 and 430 pick-and-place starts, and two correct demonstrations lost 93 and 523, so a difference between an update and the mean of a few floor arms can be smaller than the spread among the floor arms themselves. The report now prints each update arm's place against the floor's range and a caution when that spread is large. On that data agreement with the baseline beyond chance is 0.00–0.11 for every arm. [Results](../cross_domain_screens/churn_control/README.md#does-the-demonstration-show-at-larger-updates)

## When the update does carry content

Anchored behaviour cloning on 16 and 64 demonstrations outside the actor's training range is the one update family in this repository that taught something. Against four matched-noise arms it read as *below the floor*: fewer losses (excess −75.0 to −39.2 at 64 demonstrations) and more fixes (ratio 1.32, 1.18 to 1.47), on the same fragile starts (location ratio 1.09). The content showed in how many starts flipped, not in which. [Results](../cross_domain_screens/shifted_teaching/README.md#many-demonstrations)

## Limits

The floor depends on how it is built. Gaussian noise matched in function size is one choice and others, such as an update on mismatched labels or a small change to the scene, can be passed as floor arms in the same way. The comparison is about per-start flips. It does not replace a test of the net success rate, and it has only been exercised here on deterministic simulation with small behaviour-cloning updates.

```sh
python -m unittest -q flipfloor.tests.test_report flipfloor.tests.test_noise
```
