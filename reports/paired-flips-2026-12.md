# Per-start flips after small robot policy updates mostly measure the success boundary

Technical report, December 2026. TT1nKer, with Claude Code. Every experiment below was registered in this repository before it was run, and every number comes from a file linked here.

## Summary

When a published manipulation policy is taught one new demonstration, some starts it used to solve now fail and some it used to fail now succeed. In two Panda-Gym tasks these per-start flips did not depend on the demonstration. Gaussian weight noise sized to change the actions equally far produced as many flips, on largely the same starts. So did a demonstration with its actions shuffled in time, a weight change 4,096 times smaller, and moving the cube one micrometre with the policy untouched. On pick-and-place, 464 of 2,994 solved starts failed under at least one of 18 perturbations that carry no demonstration.

Three further runs looked for updates that do teach the policy something, to check that the comparison can see content when content is there. Outside the policy's training range, plain behaviour cloning on one demonstration taught a little only at 16 times the registered update length, while destroying more than it taught. Anchoring the update to the policy's own actions on other states stopped the damage and, with up to four demonstrations, the teaching too. With 16 and 64 demonstrations the anchored updates solved more failures and broke fewer successes than noise of their size, so the comparison does detect content. They still did not beat the unchanged policy, and they broke and fixed the same starts that noise breaks and fixes.

Two practical conclusions follow. Before reading an update's per-start regressions as its effect, compare them with content-free perturbations of the same size. Separately, ranking starts by how late the unchanged policy settles finds regressions about as well as trial updates do, at a third of the simulation cost. The comparison is packaged as the `flipfloor` library.

## Setting

- Panda-Gym 1.1.1 on PyBullet 3.2.6, the PandaPush-v1 and PandaPickAndPlace-v1 tasks, 50-step episodes, success when the cube is within 5 cm of the goal at the last step.
- Published SB3 Zoo TQC+HER actors for each task, pinned by revision and SHA-256.
- Scripted teachers, verified on held-out seeds before use. The pick-and-place teacher succeeded on 200 of 200 diagnostic seeds.
- The update: behaviour cloning of the deterministic actor on one demonstration, fresh Adam, learning rate 10⁻⁴, 24 steps of 40 transitions.
- Paired evaluation. Every arm restores the same saved physical state. Rollouts of an unchanged actor reproduce bit for bit across cluster nodes, and new arms are tied to earlier panels by trajectory hash.
- Function size of a change: root mean square change of deterministic actions over states the unchanged actor visits on reference seeds outside every test panel.
- Intervals resample starts, 10,000 draws, percentile 95%. Arms are held fixed, so intervals describe the particular demonstrations, permutations and noise directions drawn.

## Registered runs

| Run | Registration | Starts × arms | Registered label |
| --- | --- | --- | --- |
| Trial updates as a regression screen, pick-and-place | [pick_place_susceptibility_20261206](../cross_domain_screens/pick_place_susceptibility_20261206.json) | 3,072 × 8 | no advantage over settling time |
| No-demonstration control | [churn_control_20261206](../cross_domain_screens/churn_control_20261206.json) | 3,072 + 1,024 × 10 new | pick-and-place: generic fragility. Push: insufficient events |
| Sensitivity floor | [sensitivity_floor_20261207](../cross_domain_screens/sensitivity_floor_20261207.json) | 3,072 + 1,024 × 10 new | per family; noise ÷4,096 and a 1 µm nudge reproduce the demonstration updates' losses |
| Larger updates with a planted wrong demonstration | [update_size_20261207](../cross_domain_screens/update_size_20261207.json) | 3,072 + 1,024 × 16 new | planted effect detected in 1 of 4 comparisons, by count only |
| Teaching outside the training range | [shifted_teaching_20261207](../cross_domain_screens/shifted_teaching_20261207.json) | 1,024 × 2 panels × 36 | positive control established, at 384 steps only |
| Anchored update outside the range | [anchored_teaching_20261208](../cross_domain_screens/anchored_teaching_20261208.json) | 1,024 × 2 panels × 28 | no teaching found |
| Anchored update on 16 and 64 demonstrations | [many_demonstrations_20261208](../cross_domain_screens/many_demonstrations_20261208.json) | 1,024 × 2 panels × 16 | teaches with cost |

An earlier PandaPush panel of 1,024 starts, registered in November, supplied the first push results. All seven runs above completed without reruns except one: the anchored build stopped on an indexing error before any rollout and was resubmitted after a one-line fix.

## Findings

### 1. Flips after a small update are boundary flips

On 3,072 pick-and-place starts the published actor solves 2,994. Six one-demonstration updates lost 55 to 72 of those and solved 54 to 68 of the 78 failures. Four matched-noise arms lost 77 to 100 and solved 58 to 65. Losses under two different demonstration updates coincided 8.5 times more often than unrelated sets would, and losses under noise and a demonstration update 7.3 times more often. The registered ratio of the two was 0.85 (0.73 to 0.98) against a registered bar of 0.5. Shuffled demonstrations lost 62 and 75. [Control](../cross_domain_screens/churn_control/README.md)

| Pick-and-place arm | Action change (RMS) | Solved starts lost | Failures solved, of 78 |
| --- | ---: | ---: | ---: |
| Demonstration updates | 0.058 to 0.098 | 55 to 72 | 54 to 68 |
| Matched noise | 0.081 | 77 to 100 | 58 to 65 |
| Noise ÷ 4,096 | 0.00002 | 40, 43 | 40, 48 |
| Cube moved 1 µm, actor unchanged | 0 | 38 | 40 |

On PandaPush the estimates point the same way, but one demonstration update lost only 8 starts, below the registered minimum of 10, so the label is insufficient events.

### 2. A free signal predicts regressions as well as trial updates

Two trial updates per start flagged 110 starts and caught 53 of the 207 that regressed under later target updates. Ranking starts by how late the unchanged rollout settled inside the goal caught 58 at the same list length and needed one episode per start instead of three. At equal simulation cost the difference was −7.35 per 1,000 solved starts (−13.02 to −1.00), favouring settling time. [Panel](../cross_domain_screens/panda_pick_place/README.md)

### 3. Larger updates break the policy whatever they contain

Cloning one correct demonstration for 384 steps cut pick-and-place success from 2,994 to 1,131 and 2,804 for the two demonstrations tried, and PandaPush from 1,014 to 619 and 670. Shuffled demonstrations and matched noise did damage of the same order. The fit to the demonstration itself improved steadily, so the content was learned and still did not decide which starts failed. The planted wrong demonstration was detected in one of four registered comparisons, through a larger loss count that the registration had stated could not separate content from size. [Larger updates](../cross_domain_screens/churn_control/README.md#does-the-demonstration-show-at-larger-updates)

### 4. Outside the training range, a few demonstrations do not teach this actor

With the cube and goal moved sideways 1.5 times further from the table centre, the actor fails 245 of 1,024 starts and the teacher solves 123 of 128 diagnostic starts. Noise of the 24-step size solved 100 to 109 of the 245 failures, so most failures there also sit on the boundary. Plain cloning solved more failures than noise only at 384 steps, by 10.25 (0.25 to 20.75), and those updates lost 122 net successes on shifted starts and 158.5 inside the range. With the anchor, losses fell below the noise floor, and failures solved exceeded noise by 6.25 (−2.75 to 15.5) and 9.25 (0.0 to 18.75) at 384 and 1,536 steps. Neither interval clears zero, which is the registered bar. [Teaching outside the range](../cross_domain_screens/shifted_teaching/README.md)

### 5. Many demonstrations carry content the floor reveals, and it moves counts, not locations

With 16 and 64 shifted demonstrations under the anchor, the correct updates solved 17.0 (5.5 to 28.5) and 28.75 (16.5 to 41.0) more shifted failures than matched noise, lost fewer successes (excess losses −48.5 to −16.8 and −75.0 to −39.2), and were ahead of noise by 49.5 and 86.0 net starts. Against the unchanged actor they were net −12.5 and −18.5 on shifted starts, intervals containing zero, and −11.0 and −20.0 inside the range, the latter interval below zero. Their losses fell on the starts noise breaks (location ratio 1.16 and 1.09, registered bar 0.5), and in a count made after the run their fixes overlapped noise fixes as much as each other's. [Many demonstrations](../cross_domain_screens/shifted_teaching/README.md#many-demonstrations)

## What this means for evaluating policy updates

A paired regression count is only interpretable against a floor. The floor also works in the other direction: the one update family here that carried content stood out from it, by breaking fewer starts and fixing more than content-free changes of the same size. In these simulations a few percent of starts flip under any change, including changes far below anything a learning update would make. A count of starts broken or fixed by an update, compared with the unchanged policy on identical starts, therefore mixes the update's effect with the sensitivity of the start. Matched noise and small scene perturbations measure that sensitivity directly and cost one rollout per start each.

Pairing itself also buys less than expected. In a check made after the runs, agreement between the published actor and a perturbed copy on identical pick-and-place starts, beyond what two independent sets of starts would give, was 0.1 to 0.3 (Cohen's kappa) for the update and noise arms and about 0.5 for a 1 µm nudge. For a success metric at the last step of a contact-rich episode, a start is not a fixed property that can be reused across arms as much as a paired design assumes.

## The library

`flipfloor` takes a table of 0/1 outcomes per start for a baseline, one or more updates and two or more floor arms. It reports loss and fix ratios against the floor, how much more often the update's losses coincide with the floor's than unrelated sets would, a conservative verdict, agreement with the baseline, and cautions when floor arms disagree with each other. It also builds matched-noise floors for any PyTorch module. NumPy is the only dependency for scoring. [Library](../flipfloor/README.md)

## Related work

- Prediction churn between successive models was defined and reduced by Cormier, Milani Fard, Canini and Gupta (NeurIPS 2016). [Launch and Iterate](https://papers.nips.cc/paper_files/paper/2016/file/5d616dd38211ebb5d6ec52986674b6e4-Paper.pdf)
- Yan et al. named samples that a new classifier gets wrong after the old one got them right negative flips and trained to reduce them (CVPR 2021). [Positive-Congruent Training](https://openaccess.thecvf.com/content/CVPR2021/html/Yan_Positive-Congruent_Training_Towards_Regression-Free_Model_Updates_CVPR_2021_paper.html)
- FlipGuard applied the negative-flip idea to preference alignment of language-model policies (EMNLP 2024). [Paper](https://aclanthology.org/2024.emnlp-main.960.pdf)
- Uesato et al. used outcomes of related policies to find failure-prone initial conditions (ICLR 2019). [Rigorous Agent Evaluation](https://arxiv.org/abs/1812.01647)
- Henderson et al. showed that random seeds alone can produce misleading differences between deep RL results (AAAI 2018), and Nagarajan, Warnell and Stone measured the variance contributed by individual sources of nondeterminism (2018). [Deep RL that Matters](https://arxiv.org/abs/1709.06560) · [Deterministic Implementations](https://arxiv.org/abs/1809.05676)
- Kress-Gazit et al. called for controlled initial conditions, statistical analysis and reporting of conditions in robot policy evaluation (2024). [Robot Learning as an Empirical Science](https://arxiv.org/abs/2409.09491)

These sources were found by web search in December 2026. The search was not systematic, and none of them was found to compare per-start flips of a policy update with content-free perturbations of matched size. That does not establish that no such comparison exists.

## Limits

One pretrained actor per task, one family of scripted teachers, plain and anchored behaviour cloning of the actor only, two to six demonstrations per condition, Gaussian weight noise and nudges of one body along one axis, all in one PyBullet build. Simulation is deterministic here; on hardware run-to-run noise adds to every arm and would have to be measured as its own floor. Human demonstrations and other learning rules, including ones that adapt the critic, were not tested. Content was detected only in counts, with 16 or more demonstrations. No update tested changed which starts flip, so whether the location statistic can detect content that does change locations has not been shown.

## Reproducing

Each result folder holds the per-start records and an archive from which its analysis reproduces byte for byte, with commands in its README. Rollouts need the pinned containerised environment described in [the pick-and-place README](../cross_domain_screens/panda_pick_place/README.md) and were run on a Slurm cluster, about 383,000 episodes in total across the runs above.
