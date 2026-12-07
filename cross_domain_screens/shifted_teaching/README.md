# Can demonstrations teach the published actor where it fails?

Barely, and not usefully. The run was registered to check that the one-demonstration update used in the earlier studies can teach anything at all. Starts were moved sideways outside the range the published pick-and-place actor was trained on, where it fails a quarter of them and a scripted teacher succeeds. The registered label is **positive_control_established**, from 384-step updates only. Those updates solved on average 10.25 more of the actor's failures than matched noise (95% interval 0.25 to 20.75) and 18.75 more than shuffled demonstrations (9.0 to 28.75). They also made previously solved starts fail. Net, they lost 122 shifted starts (−147.75 to −95.75) and 158.5 of the starts inside the training range (−173.75 to −143.5), out of 1,024 each. No size gave a net gain on the shifted starts. [Registered design](../shifted_teaching_20261207.json) · [Analysis](analysis.json)

A second registered run held the actor to its own actions on other states while cloning. That stopped the damage and the teaching with it. The label is **no_teaching_found**. [Anchored update](#an-update-that-keeps-the-rest-of-the-actor)

A third run cloned 16 and 64 demonstrations with the anchor. Those updates solved 17 and 28.75 more failures than matched noise and broke fewer successes, but did not beat the unchanged actor, and their flips fell on the same starts as the noise's. The label is **teaches_with_cost**. [Many demonstrations](#many-demonstrations)

## Setup

Each start is sampled by PandaPickAndPlace-v1 and the lateral offsets of the cube and the goal from the table centre are then multiplied by 1.5, which takes both up to 0.225 m from the centre where the actor was trained on at most 0.15 m. An unregistered diagnostic on 128 other seeds chose this shift. Raising the goal to 0.20–0.40 m above the table did not hurt the actor (125 of 128 at each of three height bands), while the lateral shift brought it from 124 to 99 of 128. [Shift](shifted_world.py) · [Diagnostic](diagnose_shift.py)

Four demonstrations were taken from the first seeds from 771000 on which the teacher held the goal and the published actor failed. That was 4 of the first 16 seeds. Every arm is the registered update from the earlier studies at 24, 96 or 384 Adam steps, on one correct demonstration, the same demonstration with its actions shuffled in time, or Gaussian weight noise matched to the mean function size of the four correct updates on states the actor visits on shifted starts. Each of 1,024 test starts, seeds 773000–774023, was run shifted and unshifted under all 36 arms and the published actor twice. Every arm restored the same physical state and the two published runs matched. [Arms and rollout](shifted_teaching.py) · [Scoring](analyze_shifted_teaching.py)

## Shifted starts

The published actor fails 245 of 1,024.

| Steps | Failures solved, of 245: correct / shuffled / noise | Previously solved starts lost: correct / shuffled / noise | Correct minus noise, solved | Correct minus shuffled, solved | Net change, correct |
| ---: | --- | --- | ---: | ---: | ---: |
| 24 | 111, 86, 95, 101 / 99, 92, 92, 103 / 100, 109, 102, 101 | 82, 94, 90, 99 / 94, 99, 90, 86 / 91, 102, 97, 86 | −4.75 (−13.75 to 4.25) | 1.75 (−6.5 to 9.75) | 7.0 (−13.75 to 28.25) |
| 96 | 108, 109, 105, 108 / 121, 105, 114, 112 / 107, 105, 100, 101 | 115, 107, 95, 107 / 159, 113, 101, 96 / 119, 123, 136, 99 | 4.25 (−5.0 to 13.5) | −5.5 (−14.75 to 3.75) | 1.5 (−20.5 to 24.5) |
| 384 | 103, 100, 118, 110 / 94, 65, 90, 107 / 91, 91, 109, 99 | 251, 312, 251, 105 / 295, 507, 441, 220 / 173, 166, 199, 135 | 10.25 (0.25 to 20.75) | 18.75 (9.0 to 28.75) | −122.0 (−147.75 to −95.75) |

## Starts inside the training range

The published actor fails 26 of the same 1,024 seeds unshifted.

| Steps | Failures solved, of 26: correct / shuffled / noise | Previously solved starts lost: correct / shuffled / noise | Net change, correct |
| ---: | --- | --- | ---: |
| 24 | 19, 13, 15, 17 / 20, 18, 19, 15 / 23, 17, 18, 14 | 25, 21, 23, 28 / 26, 19, 16, 24 / 15, 17, 23, 22 | −8.25 (−17.25 to 1.0) |
| 96 | 18, 19, 20, 18 / 22, 15, 19, 17 / 22, 17, 23, 20 | 39, 38, 15, 25 / 83, 29, 29, 25 / 40, 34, 42, 24 | −10.5 (−20.25 to −0.75) |
| 384 | 17, 16, 16, 21 / 13, 11, 16, 21 / 23, 22, 17, 21 | 168, 297, 205, 34 / 216, 544, 498, 171 / 63, 63, 123, 40 | −158.5 (−173.75 to −143.5) |

## Reading

**Most failures outside the range are also boundary failures.** Noise of the 24-step size, which carries no demonstration, solves 100 to 109 of the 245 shifted failures and breaks 86 to 102 shifted successes. Moving the starts outside the training range lowered the success rate without making most failures systematic. Of the 245, 39 also fail under all eight 24- and 96-step noise arms. Each correct update solves 1 to 7 of those 39, and each shuffled update solves 1 to 7 as well. This count was made after the results were seen.

**The registered positive reading is weak.** At 384 steps the lower end of the correct-minus-noise interval is 0.25 of a start. Shuffled 384-step updates are also the most destructive arms, losing up to 507 shifted starts, and an actor that breaks more starts is unlikely to solve as many failures, so part of the 18.75 against shuffled updates may come from that damage rather than from what the correct demonstrations contain. The intervals resample starts with these four demonstrations, permutations and directions held fixed.

**The update that teaches is the update that breaks.** The only size with a detectable gain in solved failures costs 122 net successes on the shifted starts and 158.5 inside the training range, of 1,024 each. One 384-step update stands apart: the fourth demonstration, whose 384-step update has the smallest function size of the four (0.15 against 0.26–0.31), solved 110 failures and lost 105 shifted starts and 34 inside the range.

## An update that keeps the rest of the actor

A second registered run kept the same four demonstrations, shift and test seeds, and changed the update. Each Adam step now combines 40 demonstrated transitions with 40 of 13,056 states the published actor visits on other seeds, where the target is the published actor's own action. The run also added one pooled update on all four demonstrations and its shuffled counterpart, and longer updates of 384 and 1,536 steps. Every published trajectory matched the earlier run's. The registered label is **no_teaching_found**. [Registered design](../anchored_teaching_20261208.json) · [Analysis](anchored_analysis.json) · [Update](anchored_teaching.py)

The first build stopped with an indexing error before any rollout. The fix changed one line of batching and the job chain was resubmitted (commit b767e61).

| Steps | Shifted failures solved, of 245: correct / shuffled / noise | Shifted successes lost: correct / shuffled / noise | Correct minus noise, solved | Correct minus shuffled, solved | Net, shifted | Net, training range |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 384 | 117, 93, 103, 105 / 102, 113, 118, 110 / 103, 90, 100, 100 | 101, 99, 79, 104 / 138, 115, 107, 134 / 122, 105, 114, 104 | 6.25 (−2.75 to 15.5) | −6.25 (−16.0 to 3.5) | 8.75 (−13.0 to 30.5) | −9.75 (−20.0 to 0.75) |
| 1,536 | 116, 112, 109, 101 / 105, 117, 102, 112 / 97, 100, 105, 99 | 93, 107, 103, 91 / 143, 129, 113, 135 / 108, 109, 133, 108 | 9.25 (0.0 to 18.75) | 0.5 (−9.0 to 10.0) | 11.0 (−11.5 to 33.75) | −7.75 (−17.0 to 1.75) |

The pooled update solved 103 and 116 shifted failures and lost 115 and 106 shifted successes at 384 and 1,536 steps, net −12 (−41 to 17) and +10 (−19 to 39).

**The anchor stops the damage.** At 1,536 steps the correct updates reproduce their demonstrations to a mean squared error of 0.005 to 0.07, about as closely as the plain 384-step updates did (0.02 to 0.08), and lose 91 to 107 shifted successes where the plain 384-step updates lost 105 to 312. Inside the training range they lose 22 to 29 starts, against 168 to 297 for the plain updates. flipfloor places the correct anchored updates below the matched-noise floor in shifted losses (−16.0, interval −27.8 to −4.2, at 1,536 steps).

**It does not teach.** Fitting one demonstration almost exactly did not make the actor solve other shifted starts more often than noise of the same size, and not more often than a shuffled demonstration under the same anchor. Of the 39 failures that resisted every 24- and 96-step noise arm in the earlier run, correct anchored updates solve 0 to 6 each, shuffled ones 0 to 6, noise 0 to 3, and the pooled updates 4 and 3. This count was made after the results were seen.

**The demonstration's content shows in what breaks.** Shuffled anchored updates lose more shifted and in-range starts than correct ones at both sizes, and the pooled shuffled update loses net 37 and 49 shifted starts against −12 and +10 for the pooled correct one. The shuffled updates are also larger in function size (0.12 to 0.17 on shifted states, against 0.07 to 0.10 for correct ones), so this is wrong content plus a larger change, not wrong content alone. These comparisons are descriptive.

## Many demonstrations

A third registered run collected 128 shifted demonstrations, from 691 seeds, on which the teacher held the goal and the published actor failed. They were split into two disjoint sets of 64, A and B, and the first 16 of each formed the smaller sets. Each set was cloned with the anchor for 3,072 steps, with all its demonstrations in one transition table. Each set size had two correct updates, two shuffled ones and four matched-noise arms. The registered label is **teaches_with_cost**. [Registered design](../many_demonstrations_20261208.json) · [Analysis](many_analysis.json) · [Update](many_demonstrations.py)

| Demonstrations | Shifted failures solved, of 245: correct / shuffled / noise | Shifted successes lost: correct / shuffled / noise | Correct minus noise, solved | Correct minus shuffled, solved | Net, shifted | Net, training range |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 16 | 113, 117 / 80, 73 / 84, 107, 99, 102 | 127, 128 / 247, 296 / 153, 147, 201, 139 | 17.0 (5.5 to 28.5) | 38.5 (24.5 to 52.5) | −12.5 (−38.5 to 15.0) | −11.0 (−23.5 to 1.5) |
| 64 | 125, 111 / 50, 32 / 69, 101, 98, 89 | 127, 146 / 414, 512 / 197, 162, 247, 169 | 28.75 (16.5 to 41.0) | 77.0 (62.0 to 92.0) | −18.5 (−46.5 to 9.5) | −20.0 (−34.0 to −6.0) |

**With 16 or more demonstrations the update carries content that the comparison sees.** The correct updates solve more shifted failures than noise of their size and than shuffled sets, and lose fewer successes than noise: flipfloor's excess-loss interval is −48.5 to −16.8 at 16 demonstrations and −75.0 to −39.2 at 64. Net of noise of the same size they are ahead by 49.5 (30.25 to 69.0) and 86.0 (64.75 to 107.5) shifted starts. This is the positive control the earlier runs lacked. The shuffled updates are larger in function size (0.26 to 0.33 against 0.20 to 0.24), so the comparison with them mixes content and size.

**It does not beat leaving the actor alone.** Against the published actor the correct updates are net −12.5 and −18.5 on shifted starts, both intervals containing zero, and −11.0 and −20.0 inside the training range, the second interval below zero. Each correct update solves 111 to 125 shifted failures and breaks 127 to 146 shifted successes.

**Content changes how many starts flip, not which ones.** The correct updates' losses fall on the starts noise breaks: flipfloor's location ratio is 1.16 (1.06 to 1.26) and 1.09 (1.00 to 1.18), never near the registered 0.5. In a count made after the results were seen, their fixes coincide with each other as often as with the noise arms' fixes (lifts 1.30 and 1.31 at 16 demonstrations, 1.52 and 1.39 at 64, noise with noise 1.30 and 1.43). Of the 39 failures that resisted every small noise arm earlier, correct updates solve 1 to 5, shuffled ones 0 to 2 and noise 0 to 4.

## What this changes

The earlier studies found that the starts a one-demonstration update breaks or fixes do not depend on the demonstration. These three runs asked whether the comparison can see content when an update has some. With one to four demonstrations it could not, because there was little content to see: plain cloning taught only while destroying more than it added, and anchored cloning taught nothing beyond noise. With 16 and 64 demonstrations under the anchor, the updates solved more of the actor's failures and broke fewer of its successes than noise of the same size. Measured against a content-free floor the content is clear. Measured against the unchanged actor it is not, because each update still breaks about as many starts as it fixes.

Where the flips land did not change. Even updates that carry content break and fix the starts that random changes break and fix. On this evidence, an update's content moves the balance between losses and fixes on a population of fragile starts, and a per-start list of regressions mostly names that population.

The scope is one pretrained actor, one scripted teacher, one lateral shift, two update rules, up to 64 demonstrations and one PyBullet build.

## Data and reproduction

`data/shifted_teaching.zip`, `data/anchored_teaching.zip` and `data/many_demonstrations.zip` hold the demonstration collection, the fit receipts and every per-start record, with success, final distance and trajectory hashes for both panels and all arms. `data/arms.csv`, `data/anchored_arms.csv` and `data/many_arms.csv` give 0/1 success per start for every arm on both panels. The actors and full trajectories stay on the cluster. [Sizes and SHA-256 hashes](data/manifest.json)

```sh
mkdir -p run && python -m zipfile -e data/shifted_teaching.zip run
python analyze_shifted_teaching.py run/shifted_teaching/eval --out run/analysis.json --arms-csv run/arms.csv
cmp analysis.json run/analysis.json
cmp data/arms.csv run/arms.csv
python -m zipfile -e data/anchored_teaching.zip run
python analyze_anchored_teaching.py run/anchored_teaching/eval --out run/anchored.json --arms-csv run/anchored_arms.csv
cmp anchored_analysis.json run/anchored.json
cmp data/anchored_arms.csv run/anchored_arms.csv
python -m zipfile -e data/many_demonstrations.zip run
python analyze_many_demonstrations.py run/many_demonstrations/eval --out run/many.json --arms-csv run/many_arms.csv
cmp many_analysis.json run/many.json
cmp data/many_arms.csv run/many_arms.csv
python -m pytest -q test_analyze_shifted_teaching.py
```

All three scorings draw 10,000 bootstrap samples per interval and were run, and reproduced from these archives, on the cluster.
