# What does one successful robot demonstration do to previously solved starts?

**Later control, 2026-12-07.** Weight noise that contains no demonstration loses 15–17 solved starts on this panel, against 8–17 for the demonstration updates below, and overlaps them as much as they overlap each other. This panel has too few events for the registered label and the larger pick-and-place panel is the decisive one. The counts below are correct as measured, but they should not be read as effects of the demonstrations. [Control result](../churn_control/README.md)

We ran the published TQC policy for PandaPush-v1, taught independent copies with one successful demonstration each, and replayed each copy in closed loop from identical robot, cube and goal states. Success means the cube is within 5 cm of its target at step 50. The geometric demonstrator ran in the same simulator and every accepted demonstration independently replayed exactly. The teacher and the pretrained actor are different controllers. [Released checkpoint](https://huggingface.co/sb3/tqc-PandaPush-v1/tree/f8752b455835270765c0f7b7d8a9d07d854b416e) · [Panda-Gym source](https://github.com/qgallouedec/panda-gym/tree/v1.1.1) · [Environment paper](https://arxiv.org/abs/2106.13687v2)

## Before and after on 128 held-out starts

The original actor succeeded on 128/128. Each direct branch received one different demonstration and 24 Adam steps of supervised action imitation. The first accepted demonstration was the registered primary. Across all four branches the **seven losses occurred on three unique starts**. The same 128 starts appear in every row. The original actor left no opportunity for a failure to turn into a success here. [Registered protocol](../paired_panda_protocol_20261129.json) · [Analysis](analysis_128.json) · [One row per start](data/outcomes_128.csv)

| Added demo | Direct successes / 128 | Prior successes lost, direct | Prior successes lost, with replay / 127 | Failed only with new demo / only with old replay |
| --- | ---: | ---: | ---: | ---: |
| 752001, primary | 127 | 1 | 0 | 0 / 1 |
| 752009 | 125 | 3 | 1 | 1 / 1 |
| 752015 | 127 | 1 | 1 | 1 / 1 |
| 752023 | 126 | 2 | 0 | 0 / 1 |

For the primary direct update, 1/128 previously solved starts failed (0.78%, descriptive 95% Wilson interval 0.14–4.29%). Action mean squared error on the teaching trajectory improved from 0.244 to 0.202. All four updates reduced error on their own demonstrations. At start 753057 the original and updated actors both reached the goal on step 5. At step 50 the original was 1.9 cm away and the updated actor was 86.4 cm away. The native episode continues after the first arrival. [Full time series](data/paired_128.zip)

![Cube-to-goal distance over 50 simulator steps, with a close-up showing joint first arrival on step five and subsequent divergence.](paired_trajectory.png)

For the controlled comparison, both arms started with exactly the same actor and Adam state after training on four earlier demonstrations. Both then took 24 updates, retaining the same 32 draws from previous demonstrations in each batch of 40. Eight draws came from a new demonstration or, in the control, an old one. The shared starting actor solved 127/128. Replay alone lost one of those 127. None of the four new-demo updates had more gross losses than that control. For the middle two demonstrations each arm nevertheless lost a different start. None rescued the warm actor's single failure. [Fit record and trajectories](data/paired_128.zip)

## Can two earlier updates identify where a different update will fail?

We fixed this comparison after seeing concentration on the first 128 starts and before measuring any of the new starts or demonstrations. Six new demonstration trajectories were collected from the same geometric teacher. Each independently updated a copy of the released actor. The first two copies flagged a start if the original solved it and either copy failed. The target was a loss under any of the remaining four copies. The comparison selects the same number of original successes, ranked by the original actor's final distance from the goal. Each pilot flag requires two additional rollouts per start. [Registered design](../paired_panda_susceptibility_20261129.json) · [Analysis](analysis_1024.json) · [One row per start](data/outcomes_1024.csv)

The original actor solved **1,014 of 1,024** fresh starts. The four subsequent updates each lost 8–17 of those successes and rescued 7–9 of the ten original failures. The first target update illustrates why overall success can hide turnover. It went from 1,014 successes to 1,013, with **eight losses and seven gains**. A total of **39 distinct previously solved starts** failed under at least one of the four target updates.

| Way of choosing 23 previously solved starts | Later regressions among 23 | Share of 39 regressions found |
| --- | ---: | ---: |
| Fails under either of two pilot updates, registered | 11 (47.8%) | 28.2% |
| Farthest from goal at step 50 under the original actor, registered | 2 (8.7%) | 5.1% |
| Latest to settle inside the goal under the original actor, exploratory | 7 (30.4%) | 17.9% |

The registered rule found nine more affected starts than the final-distance ranking. That is 8.88 more per 1,000 original successes, with a start-level 95% bootstrap interval of 1.97–15.78 after reranking the comparator in every draw. The result passed the registered decision rule. The pilot screen missed 28 of the 39 starts and flagged 12 starts that remained successful under all four target updates. Among the other 991 original successes, 28 regressed (2.83%). These rates condition on these six demonstrations. [Registered analysis](analysis_1024.json)

After seeing the registered result, we checked a stronger comparison available from the original trajectory alone. We ranked by the first step after which the cube remained in the goal through step 50, latest first, breaking ties by increasing seed. It found seven of the 39, five shared with the pilot screen. Different orderings of the boundary ties would capture five to seven. The four-start advantage over this cheaper method is exploratory. It remains open whether two extra simulations per start pay for themselves on other skills or teacher families. [Settling-time results](settling.json) · [Calculation](analyze_panda_settling.py)

| One new demonstration | Original successes lost / 1,014 | Original failures rescued / 10 | Final successes / 1,024 |
| --- | ---: | ---: | ---: |
| Pilot 756001 | 15 | 9 | 1,008 |
| Pilot 756004 | 11 | 9 | 1,012 |
| Target 756008 | 8 | 7 | 1,013 |
| Target 756011 | 11 | 8 | 1,011 |
| Target 756017 | 17 | 9 | 1,006 |
| Target 756019 | 11 | 7 | 1,010 |

## Data and reproduction

The first archive contains the eight demonstrations, their collection record, the 11 actor digests and all 1,664 test episodes. The next two archives contain six fresh demonstrations and all 8,192 episodes of the independent panel. The flat CSVs have one row per physical start with final success and distance in metres for every unique policy. In the second CSV an empty regression label marks a start that the original policy already failed. Each ZIP can be inspected independently. [128 starts](data/paired_128.zip) · [1,024 starts, first half](data/paired_1024_a.zip) · [1,024 starts, second half](data/paired_1024_b.zip) · [Sizes and SHA-256 hashes](data/manifest.json)

Each evaluation shard contains a summary, a per-start JSONL file and a NumPy archive. The arrays use axes `(start, arm, step, feature)` for observations and actions. There are 51 observations, including the reset, and 50 actions, rewards and native success indicators. Observation coordinates are cube position (0–2), goal position (3–5), hand position and velocity (6–11), cube position, rotation and linear and angular velocities (12–23), then time remaining (24). The `initial` vector contains the physical body poses and velocities, robot joint positions and velocities, initial observation and wrapper clocks. The `arms` array supplies the exact order. The first study repeats the original and warm actors. The second repeats the original actor. Each repeated trajectory matches its partner byte for byte. [Simulation and rollout code](paired_panda_rollout.py)

The independent panel's public fit receipt records source filenames and checksums. Its original cluster receipt included an absolute home directory. The public shard records link to the portable fit receipt and retain the hashes of the original fit and shard receipts. The rollout arrays and per-start JSONL files are byte-identical to the execution outputs. [Data packaging](export_paired_panda_data.py)

From this directory, the following commands verify the published measurement archives using Python and NumPy. They recompute the recorded distances, native successes, trajectory hashes, unchanged-policy repeats and paired results. Comparing the JSON files also checks the saved analyses.

```sh
mkdir -p measurements
for part in data/*.zip; do python -m zipfile -e "$part" measurements; done
python analyze_paired_panda.py measurements/base/eval measurements/base/fit/fit.json --out measurements/analysis_128.json
python analyze_panda_susceptibility.py measurements/fragility/eval measurements/fragility/fit/fit.json --out measurements/analysis_1024.json
python analyze_panda_settling.py measurements/fragility/eval measurements/analysis_1024.json --out measurements/settling.json
cmp analysis_128.json measurements/analysis_128.json
cmp analysis_1024.json measurements/analysis_1024.json
cmp settling.json measurements/settling.json
python -m unittest -q test_paired_panda_analysis
```

To regenerate the rollouts, use a Linux x86-64 CPU environment with CPython 3.10, NumPy 1.26.4, PyTorch 2.2.0, Matplotlib and the usual runtime dependencies of Stable-Baselines3 (including SciPy and python-dateutil). The manifest pins the original Gym, SB3, SB3-Contrib, Panda-Gym, PyBullet and other packages used by the experiment. The actor loads the released state dictionary into its original policy class. Original training used TQC with hindsight experience replay. The one-demo intervention uses behavior cloning on the deterministic actor. The example uses successive shards to limit concurrent CPU use. [Pinned source assets](../paired_panda_assets_20261129.json) · [Training-only collection fix](../paired_panda_collection_note_20261129.json)

```sh
mkdir -p generated
cp *.py ../paired_panda_*_20261129.json generated/
cd generated
python paired_panda_assets.py paired_panda_assets_20261129.json assets
python paired_panda_assets.py paired_panda_assets_20261129.json assets --unpack modules
export PYTHONPATH="$PWD/modules:$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python paired_panda_fit.py --out base_fit
for s in 0 1 2 3; do python paired_panda_evaluate.py --fit base_fit --shard "$s" --out "base_eval/shard_$s"; done
python paired_panda_susceptibility.py fit --original-fit base_fit/fit.json --out fresh_fit
for s in 0 1 2 3 4 5 6 7; do python paired_panda_susceptibility.py evaluate --fit fresh_fit --shard "$s" --out "fresh_eval/shard_$s"; done
```

Yan et al. already measured examples that a new classifier gets wrong after the old classifier got them right. Uesato et al. used outcomes from other policies to find initial conditions likely to produce failures. This study measures a particular intersection of those questions using independently verified single-demonstration updates and paired physical trajectories. These runs cover one simulated pushing task, one pretrained actor, one scripted teacher family and one update size. They leave transfer to human demonstrations, other robot skills and hardware open. [Yan et al., CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/html/Yan_Positive-Congruent_Training_Towards_Regression-Free_Model_Updates_CVPR_2021_paper.html) · [Uesato et al., ICLR 2019](https://arxiv.org/abs/1812.01647)
