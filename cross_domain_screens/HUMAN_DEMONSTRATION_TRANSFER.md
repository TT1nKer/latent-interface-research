# When a successful demonstration costs an earlier success

We compared what happens to individual solutions when a learner receives another person's demonstration. A released inference system sometimes moved closer to its assigned task description while rejecting previously accepted, valid human behavior. A rule that protects earlier solutions helped on a controlled transfer task. Its three-person extension fell short of the prespecified improvement on an independent human dataset.

## A regression visible in actual human behavior

Sobti, Shome and Kavraki assigned each of four instructions to five people. They released 600 demonstrations and the sequence of task rules their system inferred after each one. We evaluated consecutive updates only while every demonstration in the prefix satisfied the assigned rule. A participant's own traces were excluded from that participant's evaluation. Each other participant's behavior was scored under the instruction being evaluated. [Original experiment](https://kavrakilab.org/publications/sobti2023-temporal-task.html) · [Source records](https://github.com/KavrakiLab/sobti2023-icra-data)

Of the 600 demonstrations, 550 satisfied their released task rules. Among 369 eligible updates, the authors' stored rule error improved 56 times, worsened 19 times and stayed equal 294 times. Balanced accuracy for recognizing valid behavior from other people improved 61 times and worsened 38 times. In the subset of people given the **same** instruction, the acceptance rate for their genuinely valid behavior fell on 33 updates.

An exploratory cross-tabulation found that **21 of the 56 improvements in the authors' metric newly rejected at least one valid trace** from a different person assigned the same task. These 21 updates involved 11 of the 20 demonstrators. On four of them, newly rejected traces outnumbered newly accepted traces. In the first example in source traversal order, the third demonstration reduced the rule error from 0.333 to 0.250. Among 113 valid traces from the other four people, the updated rule newly accepted 17 and newly rejected 10.

The fourth released truth file forbids one maroon area, whereas the instructions in Table I forbid both. Under the printed version, 545 demonstrations and 355 sequential updates qualified. Held-out balanced accuracy fell on 35 updates. Tightening simultaneous-event ordering did not change source validity counts. The stored rule-error comparison uses the released file convention.

## Choosing what to keep after a second demonstration

We gave an executor the common background that all four colors must be visited. Its 876 possible goals vary the order of those visits and the areas that must be avoided. After a new demonstration it normally chooses a route with the highest posterior probability of fulfilling the goal. The guarded version adopts the proposal only if it preserves every still-plausible task that the previous route would have completed. All policies choose executable routes using the same map and deadline. Humans supplied the evidence. The 128 new maps and their route choices were computed for this study.

On 1,673 eligible cross-person pairs and a deadline two moves above the shortest route, unconditional updating gained 8,237 successes and lost 2,989 previous successes. Guarded updating gained 5,058 and lost zero, retaining **61.4%** of the gross gains. Mean complete-task success, weighted equally across the four instructions, went from 60.75% when frozen to 63.25% with unconditional updating and 63.17% with the guard. Randomly adopting the same number of changed plans yielded 62.88% in expectation. Requiring success on groups of four maps gave 27.77%, 31.30% and 31.00% for freeze, unconditional and guarded updates. Cross-person loss exceeded matched same-person loss in three instructions, by 0.54–0.76 percentage points of initially solved cases. Demonstration environments differed between people, so the identity of the contributor cannot be isolated as the causal factor.

The result depended on the execution budget. With unlimited time, freezing already reached 98.90% and guarding added 0.22 points. On 256 fresh maps with the original deadline, searching all protective alternative routes added **0.022 points** over checking just the proposed route. Even choosing the truly best admissible route could add only 0.066 points over that two-plan check. When we admitted complete demonstrations without verifying that they were correct, the same all-route guard newly lost 3,762 successes across 2,100 pairs. These are repeated pair-by-map decisions.

## A third contributor and an independent reward task

If either of two demonstrations may be wrong, protection can stall. Let the first plan maximize expected binary success on the current map, with positive mass on every goal compatible with the first example. Any alternative preserving its success for every such goal has identical success on all of them. A strict improvement on even one would raise expected success, contradicting the original maximization. A rule protecting the union of both demonstrations' compatible goals must protect that first set. In both datasets, this rule had zero gross gains and zero losses.

With three distinct contributors, the protected set can instead contain goals consistent with at least two demonstrations. We tested whether this produces a worthwhile gain without inspecting task labels during planning. The new rule guarantees preservation when at least two demonstrations satisfy the true task. How often the condition holds and how much can be gained are empirical questions.

For the external test, we replayed all 464 trajectories from 58 people in Ho and colleagues' release. Each teacher faced eight reward assignments on the same board. For each human trajectory, we checked which assignments gave it the best attainable original point score. Of the 464 trajectories, 431 earned maximum points for the assigned task. We planned on the original board from its 28 nonterminal cells other than the demonstration start. Success required both reaching the goal and earning the maximum attainable undiscounted points for that start. We verified optimal returns for all 224 start–reward combinations. The alternative starts are computational interventions. [Published study](https://doi.org/10.1037/xge0001035) · [Original scoring instructions](https://proceedings.neurips.cc/paper/2016/hash/b5488aeff42889188d03c9895255cecc-Abstract.html) · [Source records](https://github.com/markkho/comdem-data-code)

| Complete-task success | Freeze first plan | Always update | Protect goals supported by two of three | Vote among three first-only plans |
| --- | ---: | ---: | ---: | ---: |
| Rice, released task rules | 61.43% | 64.29% | 62.59% | 62.90% |
| Rice, printed task rules | 61.14% | 63.96% | 62.31% | 62.65% |
| Ho, original board and rewards | 95.19% | 90.33% | 95.83% | 97.87% |

![Gross gains, gross losses, and the net change in successes per hundred decisions across both human cohorts](human_temporal_regressions.svg)

The three-person comparison uses all eligible complete examples, including human mistakes. Rice has 5,520 eligible ordered triples. Ho has 350,784 ordered triples reusing the same 58 teachers. Table entries give equal weight to each task and, in Ho, each Do/Show group. A simple vote chooses the most frequent individual plan at that start and retains the first plan when all differ.

In Rice, the protected update newly lost 78 of 869,538 previously solved decisions, compared with 13,424 losses for the vote. In Ho it lost 22,650 of 9,349,452, compared with 34,524 for the vote. All protected losses occurred when fewer than two demonstrations satisfied the true task. The protected update's external gain over freezing was **0.64 percentage points**, below the declared one-point threshold. In a post-hoc sensitivity analysis, removing each of the 58 teachers in turn yielded gains of 0.56–0.69 points. Voting scored higher in every omission. These are sensitivity ranges on a fixed group, with no claim to population confidence intervals.

## Research decision

We closed this update rule as a general algorithmic lead. Better coverage and preservation of previously solved cases are empirically different objectives. The rule achieved a useful trade-off in a known finite vocabulary, and simple voting won on external average success. All observations come from two human cohorts, four temporal instructions and one authored reward board. An independent learned execution policy evaluated before and after an update from matched initial states would supply the missing evidence about actual control failures.

We checked the real food-plating project's linked repository, its robot instructions and its GitHub releases. The paper reports aggregate success rates and the repository contains robot collection, training and evaluation utilities. We found no table of paired physical outcomes there. The available material therefore does not identify which particular real executions changed from success to failure. [Author project](https://sites.google.com/view/eliciting-demos-corl22/home) · [Author repository](https://github.com/kanishkg/elicit)

Prior work already measures negative flips in classifiers, shows regressions across demonstrators in physical robot learning, and shows that a Bayesian temporal learner can infer an incidental ordering from 71 human table-setting demonstrations. The contribution of these experiments is the source-level connection between inference updates and lost valid human behaviors, along with the measured conditions under which a protective update helps or stalls. [Yan et al.](https://openaccess.thecvf.com/content/CVPR2021/html/Yan_Positive-Congruent_Training_Towards_Regression-Free_Model_Updates_CVPR_2021_paper.html) · [Gandhi et al.](https://proceedings.mlr.press/v205/gandhi23a.html) · [Shah et al.](https://proceedings.neurips.cc/paper_files/paper/2018/hash/13168e6a2e6c84b4b7de9390c0ef5ec5-Abstract.html)

## Reproduction

Use Python 3.11 or later from the directory containing the scripts. The fetcher retrieves the fixed public releases from their authors and verifies their contents. The cohort data and individual human trajectories stay on the machine that runs the analysis.

```sh
python fetch_human_temporal_inputs.py inputs
python analyze_human_temporal_transfer.py --data inputs/rice --out transfer.json
python analyze_human_temporal_replan.py --data inputs/rice --out replan.json
python analyze_human_temporal_redundancy.py --rice-data inputs/rice --ho-data inputs/ho --out redundancy.json
python -m unittest -q test_human_temporal_transfer
```

The three prospective protocols have public commits `404ae87`, `51d67f9` and `c764224`. The released-metric cross-tabulation and the teacher-omission analysis were added after the corresponding main results.

The public aggregates retain task and teacher-condition breakdowns. [Paired updates](https://github.com/TT1nKer/latent-interface-research/blob/main/cross_domain_screens/human_temporal_transfer_results.json) · [Alternative routes](https://github.com/TT1nKer/latent-interface-research/blob/main/cross_domain_screens/human_temporal_replan_results.json) · [Independent reward test](https://github.com/TT1nKer/latent-interface-research/blob/main/cross_domain_screens/human_temporal_redundancy_results.json)
