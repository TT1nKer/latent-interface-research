# Transfer and expert selection across three domains

## Which robot starts regress after adding one correct demonstration?

A published PandaPush policy lost 8 of 1,014 previously solved starts and rescued 7 of 10 failures in one held-out update. Across four fresh updates, 39 distinct starts regressed. Testing two earlier updates identified 11 of those 39 in 23 selected starts. The same number of starts ranked by the original policy's final distance found two. A post-hoc settling-time ranking found seven. [Paired trajectories, controls and reproduction](panda_push/README.md)

## What does a demonstration update make the learner forget?

A released temporal learner improved its rule-error score while newly rejecting valid behavior from another person on 21 of 56 improvements. A protective update gained 1.17 points in the Rice environment and 0.64 on a second cohort with native navigation rewards. Voting achieved higher external success. [Experiments, source data and reproduction](HUMAN_DEMONSTRATION_TRANSFER.md)

## Can the learner choose a better second demonstration?

We tested the cost of choosing what to change in a teaching scene and the effect on complete tasks in other scenes. Previous work already selects teaching environments to discriminate reward functions, queries candidate spatial arrangements, and uses human feedback to distinguish manipulation reference frames. Our experiments compare adaptive choices with simple fixed changes, charge the movements involved, and vary which valid answer the demonstrator gives. [Environment design for IRL](https://arxiv.org/abs/2210.14972v3) · [Active transferable reward inference](https://arxiv.org/abs/2611.03296v1) · [GEM](https://proceedings.mlr.press/v162/netanyahu22a.html) · [LIRA](https://proceedings.mlr.press/v155/franzese21a.html)

**Blocks World.** Using only three unmarked pairs of initial and final pictures and the fourth starting scene, the selector dismantles connections that were already present in every demonstration and thus might be incidental. The table counts complete hidden goals solved in all four physical branches of the previous development panel. Total teaching cost includes the first three demonstrations, physical preparation and the fourth expert path. The blind control receives the same number of actual edits as the selector and chooses the blocks by a fixed hash. [Registered design](active_demo_edits_20261128.json) · [Results](active_block_edits_results.json) · [Implementation](analyze_active_block_edits.py)

| Fourth demonstration | Goals solved / 180 | Mean preparation transfers | Mean total transfers |
| --- | ---: | ---: | ---: |
| Skip | 164 | 0 | 98.86 |
| Ordinary start | 172 | 0 | 131.53 |
| Clear the table of stacks | 180 | 12.84 | 135.83 |
| Remove the top of every stack | 180 | 7.37 | 134.68 |
| Blind edits with matched count | 179 | 3.41 | 132.64 |
| Remove unresolved connections | 180 | 3.41 | 132.95 |

The selector cut preparation by 73% relative to unstacking everything. The teacher then had more to do during the demonstration. Total savings were 2.12%, below the registered 5% threshold. A simpler fixed rule also completed all 180.

**BabyAI transfer.** We hid an instruction to open a door of a given color or in a given direction relative to the initial heading. The learner knew the full scene layout and these eight possible meanings. Each of 96 source rooms supplied four color and four location goals. For each goal the first demonstration opened the nearest acceptable door. After the learner chose a new teaching orientation, a second expert opened either the nearest or farthest acceptable door, taking a shortest route to that door. A task counted only if the learner opened a correct door on its first try in all four new test rooms. These are balanced custom transfer tasks using Farama's native room generator, actions and strict terminal verifier. The held-out rooms had no role in choosing the teaching orientation. [Farama environment](https://minigrid.farama.org/environments/babyai/OpenDoor/) · [Native executor and query rules](native_door_queries.py) · [Scores and uncertainty](active_door_edits_results.json)

| Teaching setup | Nearest expert / 768 | Farthest expert / 768 |
| --- | ---: | ---: |
| No second demonstration | 176 | 176 |
| Same starting pose | 176 | 269 |
| Fixed left quarter-turn | 431 | 412 |
| Fixed right quarter-turn | 425 | 411 |
| Fixed half-turn | **670** | **693** |
| Choose using an assumed nearest expert | 502 | 452 |
| Choose using all valid expert responses | 626 | 642 |

Against the best fixed setup, the selector using all valid responses lost 5.73 percentage points with the nearest expert (paired room-bootstrap 95% interval −7.81 to −4.04) and 6.64 points with the farthest expert (−9.11 to −4.56). It saved 0.29 and 0.33 primitive actions per query respectively. Both methods used the same goal decoder. The registered decision closes this adaptive teaching selector in this setting. [Analysis](analyze_active_door_edits.py)

**Why a half-turn works.** Each room has four uniquely colored doors. Reversing the initial heading preserves every color and exchanges each egocentric half-plane with its disjoint opposite. A color instruction therefore requires opening the same physical door twice. A location instruction requires opening different doors. This determines the goal family for any successful demonstrator. Two specific directions, such as front and left, can still fit the same pair of demonstrations.

**Independent demonstrator.** We repeated the fixed half-turn with Farama's unmodified BabyAIBot on 96 fresh source rooms, eight goals per room and a separate pool of test rooms. It successfully gave both demonstrations for all 768 goals. The family rule held in 768/768 observed pairs and across all 1,512 permissible goal-and-answer pairs in these rooms. In 120/768 tasks the bot selected a valid door farther away than another valid choice in at least one demonstration. A decoder assuming a globally nearest target consequently ruled out the true instruction in 15.63% of tasks, even when it allowed all shortest ties. [Follow-up registration](independent_door_teacher_20261128.json) · [Independent-teacher results](independent_door_teacher_results.json) · [Evaluation](analyze_independent_door_teacher.py)

| How the learner interprets the bot's choice | One demo, all four / 768 | Two demos, all four / 768 |
| --- | ---: | ---: |
| Keep all compatible meanings equally weighted | 172 | 668 |
| All valid doors equally likely for each meaning | 329 | 696 |
| Halve target-choice weight per extra action | 324 | 698 |
| Enforce nearest valid target, including ties | 284 | 595 |
| Enforce nearest, fall back to compatibility on empty evidence | 284 | 686 |

The fixed soft rule gained 1.56 points over the nearest rule with fallback (paired room-bootstrap 95% interval +0.52 to +2.60). This missed the registered five-point threshold for expanding the experiment. Equal likelihood over the valid doors came within two complete successes of the soft rule. These experiments used symbolic observations, exact action dynamics and simulated experts.

An exploratory inspection isolated a less visible error. Of the 120 tasks where the hard nearest rule discarded the truth, 108 produced an empty set of explanations. In the other 12 a wrong explanation still fit. In six of those 12 the first demonstration had left the correct goal possible and the second successful demonstration removed it. On two of these six tasks the learner went from opening the correct door in all four held-out rooms to opening it in two of the same four. Hard inference completed none of the 12 on all four test rooms. Equal likelihood over valid doors completed seven, and the soft distance rule completed two. This subgroup was identified after scoring and measures a failure mode in this simulator. [Diagnostic counts](independent_door_teacher_results.json)

To reproduce the Blocks result, use the IPC inputs and Pillow as in the next section. Run the two door studies with Python 3.11, `minigrid==3.0.0`, `gymnasium==1.1.1`, `numpy==2.2.6` and `pygame==2.6.1`. Give each run fresh output paths.

```sh
python analyze_active_block_edits.py /tmp/blocks-repair --detail /tmp/block-edits.jsonl --out /tmp/block-edits.json
python -m unittest test_active_door_teaching
python analyze_active_door_edits.py --detail /tmp/door-edits.jsonl --out /tmp/door-edits.json
python analyze_independent_door_teacher.py --detail /tmp/door-bot.jsonl --out /tmp/door-bot.json
```

## Which disturbed block needs to go back?

We executed four-operator Blocks World plans and checked the complete goal at the end of each rollout. The controller saw unmarked demonstrations and the current scene as clean RGB diagrams. A fixed color-and-geometry decoder interpreted the images. The controller knew the action rules. The evaluator kept the goal and disturbance labels private. The study used deterministic symbolic control and did not train a vision policy. Both one-shot execution from demonstrations and recovery from tower perturbations have published precedents. [Registered design](blocks_repair_execution_20261128.json) · [IPC domain](https://github.com/potassco/pddl-instances/tree/cf19edf7c53d1540ddbb396c642595e0926ee552/ipc-2000/domains/blocks-strips-typed) · [One-Shot Imitation Learning](https://arxiv.org/abs/1703.07326) · [Neural Task Programming](https://arxiv.org/abs/1710.01813)

**All 102 original competition tasks have a single target tower.** We branched a legal execution just after an installed connection was available to undo. With the generous deadline, continuing the old plan solved 102/102 unchanged branches and 0/102 damaged branches. Restoring the checkpoint before continuing solved 102/102 in both branches. Replanning toward the final demonstration picture achieved the same score. The disturbance cost one additional block transfer on average with either successful method. [Native and paired results](blocks_repair_execution_results.json)

We then constructed 180 partial goals from 90 source templates. Two connections had been installed at a shared checkpoint. Only one had to be restored for a given hidden goal. A third, pending connection was always required. We counted a goal as solved only if the policy succeeded when nothing moved, when either installed connection was undone alone, and when both were undone. The table gives counts out of 180 for two common deadlines. Each transfer is a pickup and placement, executed as two primitive PDDL commands.

| Demonstration and repair rule | Two transfers | Four transfers |
| --- | ---: | ---: |
| Restore the checkpoint and resume | 0 | 180 |
| Plan to one demonstration endpoint | 112 | 180 |
| Plan to relations common to four endpoints | 149 | 180 |
| Prioritize common relations using the first and last frames | **172** | 180 |
| Prioritize using all demonstration frames | **172** | 180 |
| Replace the fourth demonstration with one starting from loose blocks, then use the endpoints | **180** | 180 |
| Use those reset demonstrations from the opposite hidden goal | 0 | 0 |

**The eight missed goals are accounted for exactly.** In 82 templates the first/last-frame rule solved both goals. In the other eight templates both hidden goals produced the same four passive demonstrations, down to every observed scene. Their test histories and post-disturbance scenes were also identical. After both connections are undone, satisfying the union of the two goals requires making three distinct connections. Two transfers can make at most two. Any policy with those inputs and no goal-specific feedback can solve at most one of the two goals per ambiguous template, in expectation for a randomized policy. This gives an upper bound of 172/180, attained by the simple rule. The registered gain from intermediate demonstration frames was zero, including in every template bootstrap resample. This closes the trajectory-priority rule on the prescribed task family. [Collision and preparation-cost checks](blocks_repair_evidence_results.json)

The reset demonstration makes the expert's choice of connection visible. Counting the legal transfers required to clear its initial scene, the four-demonstration set cost 135.83 transfers on average, compared with 131.53 for the four ordinary demonstrations. In an exploratory cost check the first/last-frame rule solved 173/180 using as many whole passive demonstrations as fitted that setup-inclusive budget. Giving it one additional passive demonstration brought it to 175/180 and an average cost of 165.09 transfers. The result concerns a deliberately ambiguous generator and a tight execution budget. At the four-transfer deadline an ordinary endpoint rule already solved all 180. [Implementation](analyze_blocks_repair_execution.py) · [Cost calculation](analyze_blocks_repair_evidence.py)

**External coverage.** We also checked all 19 continuous-control demonstrations in Farama's Franka Kitchen complete-v2 release. Every one reached the four goals simultaneously. Across 4,228 stored observations, a component never left its goal tolerance after reaching it. All 4,209 recorded step rewards agreed with the count of currently achieved goals at the next observation. This completion-selected collection provides no naturally occurring repair cases under the specified criterion. We did not execute alternative policies on these recordings. [Design](kitchen_completion_check_20261128.json) · [Counts](kitchen_completion_check_results.json) · [Farama release](https://huggingface.co/datasets/farama-minari/D4RL/tree/a0fd465d1d9d253b075d532b270e03d8fb4f46e6/kitchen/complete-v2/data)

To reproduce the execution study use Python 3.11 or later and Pillow. The fetcher verifies the upstream Git blobs and the runner checks the pinned SHA-256 manifest. The cost check takes the per-rollout file written by the runner. For the external check, download the release's metadata and HDF5 file into the same directory and install the HDF5 command-line utility `h5dump`.

```sh
python fetch_blocks_repair_inputs.py /tmp/blocks-repair
python analyze_blocks_repair_execution.py /tmp/blocks-repair --out /tmp/blocks-results.json --detail /tmp/blocks-rollouts.jsonl
python analyze_blocks_repair_evidence.py /tmp/blocks-repair /tmp/blocks-rollouts.jsonl --out /tmp/blocks-evidence.json
BLOCKS_REPAIR_INPUT=/tmp/blocks-repair python -m unittest test_blocks_repair_execution
python analyze_kitchen_completion_check.py /path/to/kitchen-data --out /tmp/kitchen-results.json
```

## Can a pair of demonstrations tell us which alignment method to trust?

We hid the verbs attached to one object at a time. A verb–object pair originally unique in both demonstrations gives an exercise with a known answer. The exercise asks which occurrence to select after every verb for that object has been hidden. For the real repeated action, only exercises on other objects vote on the matching policy. The predictor receives the two full human transcripts and scores every repeated action before the evaluator looks up the marked occurrence. [Registered design](occurrence_reliability_20261128.json) · [Predictor](occurrence_reliability_matchers.py)

| Fresh physical recordings with eligible marks | Directed queries | Groups | Self-test selector | Parts first, order breaks ties | Order first, parts break ties |
| --- | ---: | ---: | ---: | ---: | ---: |
| Assembly101, 47 recording pairs | 434 | 38 toys | 38.88% | 54.26% | 34.91% |
| HoloAssist, 245 recording pairs | 1,058 | 15 activities | 73.58% | 62.98% | 80.28% |

Each toy or activity receives equal weight. The original ranking reversal recurred on unseen recordings. Against the best of six comparators chosen separately in each corpus, the registered selector lost **11.04 percentage points** averaged across corpora. The paired group bootstrap interval was **−15.89 to −6.64** points. On Assembly101 every query had at least one other object for the exercise, yet 356 of 434 queries selected the order-first policy alone. We closed this selector. A recording could share its toy, task type or performer with prior work. Both transcripts include future events. [Aggregate results and group scores](occurrence_reliability_results.json) · [Scoring code](analyze_occurrence_reliability.py)

## Does a checklist remember which parts need repair?

The MECCANO state release provides 17 component labels. We compared the set of components ever correctly installed with the set currently correctly installed. At 326 annotated time points across all 20 recordings, the checklist issued **zero false declarations of whole-motorcycle completion**. Eighteen recordings reached full completion. Nine recordings contained a once-correct component that was later absent or incorrectly installed. The registered threshold for using these videos to study false whole-completion declarations was five recordings. [Registered test](meccano_completion_history_20261128.json) · [Split counts](meccano_completion_history_results.json) · [Authors’ state definitions and task](https://arxiv.org/abs/2510.12385v1)

A subsequent exploratory check followed each trajectory up to its first annotated full completion. In **five of the 18 completed recordings**, nine component–history combinations had two moments with the same ordered history of first installations. At one moment the queried part needed a new correct installation. At the other it was already correct and stayed correct through completion. In the first qualifying test recording, the right tail wing was missing at frame 9,679, reinstalled at 10,963, and remained correct through frame 16,902. These examples establish a distinction in remaining repair work. Measuring how a system perceives it and whether acting on it improves success requires independent observations and execution outcomes. [Explorer and definition](analyze_meccano_repair_witness.py) · [Witness counts](meccano_repair_witness_results.json) · [Authors’ annotations](https://github.com/TimSchoonbeek/PSR-annotations/tree/b75a230f61f7cd2575fcf6f171bbb320b73c41be)

## Which use of the same action corresponds across people?

Two people assembled the same toy. Both picked up a screw several times. The screw pickup during the annotated step “attach body” was the **seventh of eight** pickups for one person and the **fifth of eleven** for the other. This is the first eligible pair and role in the sorted analysis, selected independently of each method's result. The fine action name alone does not distinguish these occurrences. [Source dataset](https://openaccess.thecvf.com/content/CVPR2022/html/Sener_Assembly101_A_Large-Scale_Multi-View_Video_Dataset_for_Understanding_Procedural_Activities_CVPR_2022_paper.html)

We grouped camera copies into physical demonstrations and matched the public fine and coarse Assembly101 annotations for 60 assembly recordings. Among 1,521 within-recording fine-action types that repeated inside coarse operations, 691 occurred under multiple coarse operation names. We then required a same-toy pair with different participants, two distinct roles for the fine action in each recording, and a specific role appearing precisely once for that action in both recordings. This yielded 212 directional tests across 34 pairs and 12 toys. These tests reuse recordings and are clustered by toy. [Source coverage](assembly101_coverage.json) · [Eligibility rules](assembly101_occurrence_screen_20261120.json)

For each test, a method receives the source marked occurrence and the two complete fine-action streams. Every target occurrence of the matching fine action can be selected, including events outside coarse action boundaries. The role labels are reserved for constructing and scoring cases. Uniform selection scored 13.32%, relative occurrence order 15.80%, and an edit-distance baseline matching the full sequences through each candidate 33.22%. Shared best scores receive fractional credit. Giving the 34 recording pairs equal weight yielded 12.75%, 14.17% and 33.04%. The comparison uses annotated action names, full future context and no pixels. It establishes a measurable task and a strong baseline. A claim about visual recognition or generalization to new toys requires a separate test. [Fixed comparator](assembly101_forced_alignment_protocol_20261120.json) · [Results](assembly101_alignment_results.json) · [Official annotations](https://github.com/assembly-101/assembly101-annotations)

A stricter post-hoc test holds both recordings and the fine action fixed, then swaps which of two source occurrences is marked. Both source marks must have distinct, uniquely corresponding target events. **30 unordered mark swaps from 16 recording pairs and eight toys** qualify. In 13 of the 30, the two required events occurred in opposite order for the two people. In every reversal the intervals were disjoint in both recordings, with at least 260 annotation frames between events. One person picked up a screw for the roller arm and later for the body; the other did those jobs in reverse. The 13 reversals span seven recording pairs and four toys. A single order-preserving map per recording pair can achieve both required matches on **at most 17/30** of these swaps. This bound does not apply to a matcher allowed to change its alignment with each cue, including independent forced-anchor alignments. The sample was selected for distinct observable roles and gives no prevalence estimate for arbitrary assemblies. [Paired swaps and example](assembly101_mark_swaps.json) · [Counting code](analyze_assembly101_mark_swaps.py)

On the stricter paired task, the previously fixed full-context edit matcher recovered both marks on 12.50% of the 60 directed swaps, including 22.06% of the 34 order-preserving cases and 0 of the 26 reversed ones. Fractions integrate over independent tie-breaking for the two cues. The uniform matcher averaged 2.75% overall. These are descriptive measurements on the same selected recordings. [Paired scores](assembly101_paired_scores.json)

We then specified one simple explanation for the failure on reordered events. At each occurrence, count the other nouns in the eight preceding and eight following fine actions. Compare these count vectors by cosine similarity, with no fit. This rule identified 58.73% of the 212 single marks, compared with 33.22% for anchored full-sequence edit distance. It solved both cues on 24/60 directed swaps, including 11/26 reversals from three toy designs. All 24 paired successes had unique top choices. This is an exploratory test on the panel whose baseline errors motivated the rule. Partial-label inputs and future context make it an annotation-level task. [Fixed rule](assembly101_part_context_20261120.json) · [Scores](assembly101_part_context_results.json) · [Independent confirmation design](assembly101_confirmation_20261120.json)

We froze the rules and tested all eligible records from another official split, excluding every discovery toy and participant ID before examining scores. This left 44 recordings, 24 toys and 11 participants. On 146 single-cue queries, other-part context scored **65.07%** and forced edit **38.01%**, a difference of 27.05 percentage points. In a descriptive breakdown, the part rule outscored edit alignment on eight of the nine eligible toy designs. [Toy-level counts](assembly101_confirmation_single_by_toy.json) Among the six directed, non-overlapping order reversals, the methods solved both marks in **5/6 and 0/6**. Those six directions came from just three physical recording pairs and two toys. The planned confirmation required eight toys and twenty recording pairs with reversals. It therefore remains inconclusive on the reversal primary, despite the positive estimates. A post-hoc time-direction check kept the source fixed and used only earlier target fine actions at each candidate. The single-cue score was 63.70% and dual marks were recovered on four of six reversal directions. All of these scores rank candidates offline from annotated streams. [Locked independent results](assembly101_confirmation_results.json) · [Cohort](assembly101_confirmation_source.json) · [Time-direction check](assembly101_time_context.json)

Temporal annotation transfer already appears in music synchronisation and in learned video alignment. Liu et al. explicitly address repeated, reordered actions. The open empirical question is whether a cue and evidence about the parts being assembled can recover **both** role-specific events when order reverses, and still locate ordinary events. The measured panel provides a feasibility check. Independent recordings and comparison with a nonmonotone method are needed before claiming a new result. [Liu et al., CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Liu_Learning_To_Align_Sequential_Actions_in_the_Wild_CVPR_2022_paper.pdf) · [Zalkow et al., AES 2017](https://www.audiolabs-erlangen.de/content/05_fau/assistant/zalkow/01_publications/ZalkowWPAM17_MeasureTransfer_AES.pdf)

## A second dataset changes which matcher wins

We carried the two fixed rules to HoloAssist, an independently collected dataset of egocentric physical procedures. We specified source selection, role labels and scoring before measuring coverage. Among 1,758 labeled recordings, 730 were selected in 365 non-reused recording pairs spanning 20 task types. We compared the two complete fine-action transcripts from recordings with the same task type. Reference roles were identified using structured coarse verb and noun labels. Individual performer identities could recur and are unavailable for the same disjointness check used on Assembly101. [Original dataset and paper](https://openaccess.thecvf.com/content/ICCV2023/html/Wang_HoloAssist_an_Egocentric_Human_Interaction_Dataset_for_Interactive_AI_Assistants_ICCV_2023_paper.html) · [Frozen design](holoassist_occurrence_transfer_20261120.json)

| Single marked occurrence | Eligible queries | Nearby parts | Full-sequence edit |
|---|---:|---:|---:|
| Assembly101 discovery | 212 | 58.73% | 33.22% |
| Assembly101 new toys and people | 146 | 65.07% | 38.01% |
| HoloAssist external | 710 | 67.68% | **80.85%** |

On HoloAssist, the edit matcher also solved both marks more frequently when their order was preserved (81.63% versus 55.28%, 142 directions). Only four physical recording pairs from four activities showed a qualifying strict reversal. The part rule solved two of eight directions; the edit rule solved zero. This misses the independently specified coverage floor. The rankings in the table concern offline localization from gold fine-action transcripts. [Measurements](holoassist_results.json) · [Evaluation code](analyze_holoassist_occurrence_transfer.py)

Candidate counts differ across datasets. Matching the exact distribution of candidate counts in a descriptive overlap analysis left an other-parts advantage of 26.58 percentage points on the Assembly101 held-out panel and an edit advantage of 2.77 points on HoloAssist. We used each common count's smaller frequency as its weight. This still leaves differences in annotation taxonomy, tasks, action order and participants. Benchmark identity or observed error patterns cannot be used as an advance estimate of the better matcher on a new task. [Count-stratified results and weights](candidate_count_results.json)

## Bidirectional image and text retrieval

A specialist can rank texts for an image and another can rank images for a text. We tested whether mixing them corrects complete groups of four decisions on BiVLC. We grouped 2,933 items by their 1,161 source photographs and held photographs intact across five folds. Each training fold selected the same TROHN-Img checkpoint in both directions. The held-out rule and this single model solved exactly the same 2,031 groups (69.25%). Across the 12 ordered pairs of distinct checkpoints we found 60 incompatible directional decision patterns among 35,196 item-pair combinations. For any fixed pair, even a perfect fallback restricted to these patterns could rescue at most 10 of 2,933 items.

With access to the answers, choosing a whole model per item would solve 2,303 groups. Allowing the two directions to choose different models would add 46 further groups (1.57 percentage points). These counts separate the opportunity for choosing an expert from the additional opportunity for combining their directions. They measure four related CLIP checkpoints. The published tables contain correctness bits rather than score margins, and an unsuccessful strict comparison can include a tie. We closed the cycle-triggered mixing rule on this panel. [Design](bivlc_cycle_protocol_20261120.json) · [Results](bivlc_results.json) · [Author predictions](https://github.com/IMirandaM/BiVLC/tree/84f0d1751e7212d97cdeaeb01353862c09908bcb/results)

## Solving equivalent linear programs

We analyzed 840 released solver trials for 30 linear programs, each written in four equivalent permutations and run with seven solver configurations. For each problem we compared two retrospective choices: its best single configuration across all four presentations and the best configuration separately for each presentation. Both choices achieved 100% verified solves. Mean charged CPU time fell from 0.180599 to 0.180339 seconds. For 29 of the 30 problems, at least one fastest configuration was shared across all four presentations. These are averages over a quick, single-machine panel with about 15.6 ms timing granularity in individual observations. On this evidence we closed the quick-panel selector. Hard mixed-integer or SAT instances could behave differently. [Counts and estimands](lp_results.json) · [Reanalysis](analyze_lp_permutations.py) · [Source measurements](https://github.com/h-a-forster/lpbench/blob/cbd8a53ec250602eff4b53f4e583a4ad24856252/docs/results/quick/units.csv)

## Recompute from author data

For the masked-action test, put the previous Assembly101 discovery and confirmation download directories under one input directory as `assembly101_ambiguity` and `assembly101_train_confirm`. They provide the old exclusion lists, the official coarse train split, and the full official fine train CSV. Put the [HoloAssist event release](https://hl2data.z5.web.core.windows.net/holoassist-data-release/data-annotation-trainval-v1_1.json) at `holoassist_events/trainval.json` there. The first command below fetches just the new coarse text annotations. For the checklist test, use `MECCANO_PSR_Annotations.zip` from the authors' pinned release linked above.

```sh
python occurrence_reliability_inputs.py /path/to/inputs
python analyze_occurrence_reliability.py /path/to/inputs --out /tmp/reliability.json --detail /tmp/reliability-markers.jsonl
python analyze_meccano_completion_history.py /path/to/MECCANO_PSR_Annotations.zip --out /tmp/completion.json
python analyze_meccano_repair_witness.py /path/to/MECCANO_PSR_Annotations.zip --out /tmp/repairs.json
```

The BiVLC fetcher needs Python with requests and PyArrow. Analysis also uses NumPy. The fetcher reads only the metadata portions of the two image-data shards and the authors' four prediction tables. The LP check uses the Python standard library and verifies the pinned table's SHA-256 before scoring.

```sh
python fetch_bivlc_direction_inputs.py /tmp/bivlc-scores
python analyze_bivlc_direction_cycles.py /tmp/bivlc-scores --out /tmp/bivlc-result.json
curl -fL https://raw.githubusercontent.com/h-a-forster/lpbench/cbd8a53ec250602eff4b53f4e583a4ad24856252/docs/results/quick/units.csv -o /tmp/lpbench-units.csv
python analyze_lp_permutations.py /tmp/lpbench-units.csv
```
