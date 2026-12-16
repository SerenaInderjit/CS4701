# CS 4701 Project: Reinforcement Learning for Super Mario Bros 1

Training RL agents (PPO and DQN) to play Super Mario Bros using
`gym-super-mario-bros` and PyTorch. Most work is on level 1-1; any World 1
level can be trained and evaluated with `--level`.

**Current result:** both agents beat every baseline on 1-1. PPO finishes the
level in 82% of episodes when sampling actions and in 100% when playing
greedily (2M training steps). DQN (Double DQN with 3-step returns, 3M
training steps) finishes 100% of greedy episodes, including from all 31
no-op start offsets, and 57% with epsilon = 0.05. Random, always-right
and zero never finish (see [Results](#results-level-1-1-100-episodes)). The
1-1 agent does not generalize to 1-2/1-3/1-4 zero-shot, but starting from it
speeds up learning on 1-2, and continued training finishes 1-2 in 61% of
sampled episodes (see [Other World 1 levels](#other-world-1-levels)).

## Setup

Requires Python 3.9+ (developed on 3.12) and a C++ compiler, because `nes-py`
builds the emulator on install. On macOS, run `xcode-select --install` first.

```bash
bash build.sh                 # creates .venv and installs requirements.txt
source .venv/bin/activate
python -c "import gym_super_mario_bros; print('emulator ok')"
```

The Gym / NumPy / step-API warnings printed on import are expected and harmless
(`gym-super-mario-bros` requires the old Gym API, so we pin `gym==0.25.1`).

On Ubuntu/WSL, the emulator may require the GLU library:

```bash
sudo apt update
sudo apt install -y libglu1-mesa
```

## Running

All commands are run from the repo root. `run.sh` activates `.venv` and sets
`PYTHONPATH` for you. When calling a script directly, do this first:

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD"
```

| Command | What it does |
|---|---|
| `bash run.sh test` | Run the full test suite |
| `bash run.sh train` | Train PPO (also starts the dashboard) |
| `bash run.sh train_dqn` | Train DQN (also starts the dashboard) |
| `bash run.sh eval --episodes 100 --timeout 2000` | Evaluate the baseline policies |
| `bash run.sh eval_dqn --run <run_dir> --episodes 100` | Evaluate a trained DQN run and add it to the comparison |
| `python scripts/evaluate_ppo.py --run <run_dir>` | Evaluate a trained PPO run and add it to the comparison |
| `python scripts/analyze_results.py` | Calculate statistics with pandas |
| `python scripts/plot_results.py` | Generate comparison plots |
| `python scripts/plot_run_levels.py --run <run_dir>` | Generate static per-level training and episode plots |
| `bash run.sh analysis` | Baselines end to end: eval, analyze, plot |
| `bash run.sh play` | Watch a baseline policy play with the game window open |
| `python scripts/train.py --level 1-2` | Train PPO on another level (also `train_dqn.py`, the evaluation scripts and `play_mario.py` take `--level`) |
| `python scripts/train.py --level 1-2 --init-from <checkpoint>` | Fine-tune a trained PPO agent on another level (transfer) |
| `python scripts/make_plots.py` | Regenerate every plot in `data/plots/` (exact commands and file names for each) |
| `python scripts/plot_levels.py` | Per-level statistics and plots from `data/results/levels.json` |
| `python scripts/plot_training_curves.py --run <dir>=<label> ... [--out <png>]` | Overlay training curves of PPO/DQN runs against environment steps |
| `python scripts/analyze_ppo_failures.py --run <run_dir>` | Sampled-vs-greedy failure analysis for a PPO run |
| `python scripts/plot_dqn_diagnostics.py --run <run_dir>` | Loss, TD error, Q-values, gradient norm, epsilon and distance of a DQN run |

`play` doesn't forward arguments. To choose a policy or episode count, call the
script directly:

```bash
python scripts/play_mario.py --policy right --episodes 2
```

`--policy` is `random`, `right`, `ppo` or `dqn`. The window runs as fast as the
emulator allows unless you pass `--fps`.

To watch a trained agent:

```bash
python scripts/play_mario.py --policy ppo --episodes 3 --fps 15 \
  --checkpoint "data/runs/<run_id>/checkpoints/best.pt"
```

The network size and frame settings are read automatically from
`data/runs/<run_id>/config.yaml`, so the checkpoint always loads with the
architecture it was trained with. Add `--greedy` to play the most likely
action instead of sampling. For DQN that means epsilon = 0; without it the
standard evaluation epsilon of 0.05 is used.

## Training

```bash
bash run.sh train                                          # 1000 updates, all defaults
bash run.sh train --config configs/ppo.yaml --updates 500  # custom run
```

Hyperparameters live in `configs/ppo.yaml`; any value can be overridden from
the command line. Each update collects `rollout_size` transitions across
episode boundaries, computes GAE advantages, and runs `epochs` minibatch PPO
updates.

Each run lives in `data/runs/<run_id>/`: `config.yaml` (resolved config),
`run.json` (git commit, seed, start time), `metrics.jsonl` (one line per
update), `episodes.json` (written with each checkpoint), `checkpoints/`
and `plots/`. `--resume` reloads `episodes.json`, so per-level history
continues across resumed sessions.

### What makes PPO train here

An earlier version of the agent did not learn at all (the mean distance stayed
at about 800 for 2M steps and the critic loss never decreased). The current
version trains reliably because of these changes:

- **Normalized value targets.** The critic trains on returns normalized with
  running mean/std, while `act()` and `value_of()` still return raw reward
  units so GAE is unaffected. (The [ablation](#ppo-ablations) shows that,
  with the other changes in place, turning this off alone does not slow
  learning: the critic's loss is in raw units but its explained variance is
  the same. The earlier failure was the combination of changes, not this one
  alone.)
- **Orthogonal initialization**, with a small output gain on the policy head
  so the policy starts near uniform.
- **Entropy bonus** (`ent_coef`) and **gradient clipping** (`max_grad_norm`).
- **Learning-rate annealing** (`lr_anneal: true`): linear decay to 0 over the run.
- **Larger learning rate** (2.5e-4) and `reward_scale: 1.0`.

### Training diagnostics

The log line and `metrics.jsonl` include these per update. Check them in the
first ~50 updates of any new run:

| Metric | Healthy behavior |
|---|---|
| `value_loss` | Falls well below its starting value |
| `explained_variance` | Rises above 0 (reached ~0.97 in a good run) |
| `entropy` | Starts near 1.95 (ln 7) and declines gradually; collapsing to ~0 early means too little exploration |
| `approx_kl` | Stays small, roughly under 0.05 |
| `clip_fraction` | Around 0.1-0.2 |
| `mean_distance` | Trends upward |

### Checkpoints and resuming

Checkpoints are written to `data/runs/<run_id>/checkpoints/` every
`--checkpoint-every` updates (and at the end). During training: `latest.pt`
(for `--resume`), `best.pt` (best mean distance over a 10-episode window so
far) and periodic `checkpoint_<step>.pt`, capped at the top 3 by score. When
training finishes, `latest.pt` is deleted. Checkpoints store the full agent
(policy and value models, both optimizers and the return statistics).

Each save writes two full checkpoints, so make sure you have free disk space
(`df -h .`), or save less often with `--checkpoint-every 25`.

**To resume an interrupted run you must point at its existing folder.** A plain
`--resume` would start a new timestamped run with no checkpoints:

```bash
RUN="data/runs/ppo_<run_id>"
rm -f "$RUN"/checkpoints/*.tmp          # remove any half-written save

bash run.sh train \
  --config "$RUN/config.yaml" \
  --run-dir "$RUN" \
  --checkpoint-dir "$RUN/checkpoints" \
  --resume
```

Notes: updates since the last checkpoint are repeated, so a few lines in
`metrics.jsonl` will appear twice (dedupe by `update` when plotting).
`episodes.json` is written with each checkpoint and reloaded by `--resume`,
so only the episodes since the last checkpoint are lost; `metrics.jsonl` still
has the full training curve.

## Training with DQN

```bash
bash run.sh train_dqn                                            # configs/dqn.yaml
bash run.sh train_dqn --config configs/dqn.yaml --total-steps 50000
```

DQN is an off-policy alternative to PPO, implemented in
`src/algorithms/dqn.py` with the training loop in
`src/training/dqn_trainer.py`. The differences that matter:

- **One gradient step every `train_freq` environment steps** (default 4, as
  in the Atari DQN papers) after a burn-in (`train_start`), instead of
  `epochs` passes over a fresh rollout. On an M1 with MPS this runs at
  ~80 steps/s alone (~50 with other training jobs sharing the GPU), so the
  default 500k-step run takes ~1.7 hours. With `train_freq: 1` it is several
  times slower. Watch the `steps/s` field in the log line.
- **A replay buffer** (`src/training/replay_buffer.py`) stores the last
  `buffer_size` transitions and samples mini-batches uniformly at random.
  Consecutive Mario frames are highly correlated; shuffling decorrelates
  them and lets every collected transition be reused.
- **A target network** that is resynced every `target_update_freq` gradient
  steps, so the TD target stays fixed while the online network regresses on
  it. The target is `r + gamma * (1 - done) * max_a' Q_target(s', a')` and
  the loss is Huber.
- **Epsilon-greedy exploration**, annealed linearly from `epsilon_start` to
  `epsilon_end` over `epsilon_decay_steps`.
- The network is the standard Nature-DQN architecture: 32/64/64 conv
  channels and a 512-unit dense layer, with no softmax (the output is a
  Q-value per action, so the greedy action is the argmax).

### What makes DQN learn here

The first DQN (plain DQN, one gradient step per env step, 70k steps) never
got past x = 722 greedy and never reached the flag in training. The current
config adds three standard extensions, each switchable in `configs/dqn.yaml`:

- **n-step returns (`n_step: 3`).** The buffer stores
  `(s_t, a_t, r_t + g r_{t+1} + g^2 r_{t+2}, s_{t+3})` and the bootstrap is
  discounted by `gamma^3`. Reward travels back three steps per update instead
  of one, which matters for delayed outcomes like a jump that only pays off
  when Mario lands. Built by `NStepAccumulator` in `replay_buffer.py`;
  at episode end the pending transitions are flushed as terminal with their
  truncated returns.
- **Double DQN (`double: true`).** The online network picks the next action
  and the target network evaluates it, which removes the upward bias of
  `max`.
- **`train_freq: 4`.** Four times as many environment steps in the same
  wall-clock time, plus a larger buffer (50k), longer epsilon decay (100k)
  and a lower learning rate (1e-4).

With these, the training mean distance rose steadily from ~750 to ~2100 over
500k steps and the agent started reaching the flag in training from ~200k
steps on (see `data/plots/comparison/ppo_vs_dqn.png`).

### Training DQN to finish the level

500k steps was not enough: greedy play stood still in front of the flagpole
and epsilon = 0.05 finished only 10% of episodes. The final run,
`data/runs/dqn_20261215_130701`, is that same agent trained further with the
same config, resumed twice with a larger `--total-steps` (0-500k, then to
1.95M, then to 3M; see its `continued_from.json`). Because the learning rate
anneals linearly to 0 at `total_steps`, each extension is a mild learning-rate
warm restart. Greedy evaluations started reaching the flag around 1M steps
and do so in most periodic evaluations from 1.1M on; training
completion (with epsilon = 0.05) rose from 5% at 500k to about 65% at 3M
(`data/plots/dqn_20261215_130701/training_diagnostics.png`).

To continue a run the same way: a finished run has no `latest.pt`, so copy
the checkpoint to continue from into its place, then resume with the new
total:

```bash
RUN="data/runs/dqn_<timestamp>"
cp "$RUN/checkpoints/checkpoint_<step>.pt" "$RUN/checkpoints/latest.pt"
bash run.sh train_dqn --config "$RUN/config.yaml" --run-dir "$RUN" \
  --checkpoint-dir "$RUN/checkpoints" --total-steps 3000000 --resume
```

Only `best.pt` and the top 3 periodic checkpoints by score are kept, so copy
any checkpoint you want to keep out of `checkpoints/` while training runs.

Things that were tried and did not help, each as a branch from the main run
(both options are off by default and can be set in the config or on the
command line):

- **Dueling head (`dueling: true`, `--dueling true`).** Q = V + A - mean(A)
  (Wang et al. 2016). A fresh dueling run was no better than the plain
  network at the same step count (at 475k steps greedy play was stuck at the
  flagpole and epsilon = 0.05 finished 30%).
- **Stall limit (`stall_limit: 60`, `--stall-limit 60`).** Ends a training
  episode as a failure after 60 agent steps without a new maximum x, to make
  standing still costly. The evaluation environment never uses it. Added at
  1.5M steps it gave greedy play a new stall (on the staircase, 0/30) and
  lowered epsilon = 0.05 completion to 40%.
- **Less exploration late (`--epsilon-end 0.01`).** Raised training
  completion to 85%, but only because fewer random actions are taken; greedy
  play from no-op starts got worse (66-72% vs 86% for the main run).

**Checkpoints differ a lot.** Late in training, checkpoints 25k steps apart
finish anywhere from about 60% to 100% of no-op starts, so the
last checkpoint is not automatically the best. The evaluated model is the
run's `best.pt` (step 2.925M, the trainer's best 10-episode training window),
which was also one of only two of the 20 checkpoints screened between 2.5M
and 3M that finished from every no-op start offset.

Runs are written to `data/runs/dqn_<timestamp>/` with the same layout as PPO.
`metrics.jsonl` records `loss`, `td_error`, `q_mean`, `epsilon` and the
episode statistics.

**Memory.** The buffer stores two stacked `(4, 84, 84)` uint8 observations
per transition, about 56 KB each. The default `buffer_size: 50000` therefore
needs ~2.8 GB of RAM. Lower it if you are short on memory.

**Reward shaping.** The dense part of the reward (progress minus time
penalty) is clipped to `[-dense_clip, dense_clip]` and the flag bonus and
death penalty are added *after* the clip. Clipping the total reward would
flatten the terminal bonus into the same range as a single step and make
"survive longer" the objective.

### DQN training diagnostics

| Metric | Healthy behavior |
|---|---|
| `loss` | Falls well below its starting value, then stays low and noisy |
| `td_error` | Shrinks over the first few thousand steps |
| `q_mean` | Rises away from 0 as the agent learns what is worth |
| `epsilon` | Decreases linearly from 1.0 towards `epsilon_end` |
| `mean_distance` | Trends upward |
| `eval_mean_distance` | Only on evaluation rows (`eval_every`): the greedy score. Once the agent is competent it should beat the sampled score; while it is still near-random it often does not |

Evaluation rows also carry `eval_completion_rate`. Both fields are absent from
rows where no evaluation ran.

`python scripts/plot_dqn_diagnostics.py --run <run_dir>` plots all of these
in one figure (`data/plots/<run name>/training_diagnostics.png`).

### Evaluating DQN

```bash
bash run.sh eval_dqn --run data/runs/dqn_<timestamp> --episodes 100
```

This evaluates the checkpoint three ways and merges them into
`data/results/baselines.json` so the analysis scripts and the dashboard
compare them against the baselines and PPO:

- `dqn_greedy`: always the argmax action (epsilon = 0).
- `dqn_eps005`: epsilon = 0.05, the standard DQN evaluation protocol and the
  honest estimate, because the agent is trained with exploration.
  `--epsilon 0.01` evaluates another epsilon instead (labeled `dqn_eps001`).
- `dqn_greedy_noop`: greedy after 0, 1, ..., 30 no-op actions at the start
  (the no-op starts of Mnih et al. 2015), one episode per offset
  (`--noop-starts N` changes the count, 0 skips it). Greedy play and the
  emulator are both deterministic, so the 100 `dqn_greedy` episodes are one
  trajectory repeated; the offsets check that the agent finishes from
  different starts instead of replaying one memorized path.

### Resuming a DQN run

Same as PPO, but point at the existing run directory:

```bash
RUN="data/runs/dqn_<timestamp>"
bash run.sh train_dqn --config "$RUN/config.yaml" --run-dir "$RUN" \
  --checkpoint-dir "$RUN/checkpoints" --resume
```

The checkpoint stores the target network and the epsilon schedule as well, so
a resumed run continues with the same exploration state instead of starting
over.

**The replay buffer is not checkpointed.** A resumed run starts with an empty
buffer and pauses gradient updates for a few dozen steps while it refills.
That is deliberate: the buffer is large (~2.8 GB at the default size) and the
old transitions are only mildly useful. The network, target network, optimizer
and epsilon all resume exactly where they left off.

If `--resume` cannot find anything it fails with a `FileNotFoundError` naming
the directory it looked in. That usually means `--run-dir` points somewhere
other than the directory the training run actually used.

### Verifying the DQN implementation

Unit tests cover the components in isolation, but these check the pieces
against the real emulator:

```bash
python scripts/verify_dqn.py      # env + agent + buffer + a gradient step, ~1 min
python scripts/verify_dashboard.py  # dashboard dispatch + template rendering
```

`verify_dqn.py` ends by overfitting a single batch: the loss should fall from
roughly 7 to below 1. If it does not, the learning machinery is broken (as
opposed to merely untrained). For a learning-dynamics check, run a few
thousand steps and confirm `q_mean` rises, `epsilon` falls linearly and
`mean_distance` trends upward — see the diagnostics table above.

## Evaluating and comparing against the baselines

All policies (baselines and trained PPO/DQN) are evaluated through the same
harness (`src/evaluation/evaluation.py`), so the numbers are directly
comparable. Do not compare against the training `episodes.json`: training
episodes use sampled actions and are not a clean evaluation.

**1. List the baselines to run** in `configs/baselines.yaml`:

```yaml
policies:
  - random
  - always_right
  - zero
```

- `random`: selects actions randomly
- `always_right`: always selects action `1`
- `zero`: always selects action `0` (never moves)

**2. Evaluate the baselines** (100 episodes gives much less noisy numbers than 20):

```bash
bash run.sh eval --episodes 100 --timeout 2000
```

**3. Evaluate the trained PPO model** with the same episode count and timeout:

```bash
python scripts/evaluate_ppo.py --run "data/runs/<run_id>" --episodes 100
```

This evaluates `best.pt` twice and adds both to `data/results/baselines.json`
next to the baselines:

- `ppo_sampled`: samples actions, as during training. **This is the honest
  performance estimate.**
- `ppo_greedy`: always takes the most likely action. The emulator and policy
  are both deterministic, so all episodes are essentially the same run; treat
  it as a demonstration, not a statistical result.

It also prints a 95% confidence interval on the completion rate. Useful options:

- `--checkpoint <path>`: evaluate a different checkpoint (e.g. the last
  `checkpoint_<step>.pt`) instead of `best.pt`
- `--name <label>`: label prefix, so several checkpoints can be kept side by
  side (e.g. `--name ppo_final` gives `ppo_final_sampled`/`ppo_final_greedy`)
- `--device cuda|mps|cpu`, `--timeout`, `--output`

The network architecture and environment settings are read from the run's
`config.yaml`, so they always match the checkpoint.

**4. Generate the statistics table and plots:**

```bash
python scripts/analyze_results.py     # -> data/results/statistics.json
python scripts/plot_results.py        # -> data/plots/baseline_<timestamp>/
```

The dashboard's **Results** page shows the same statistics and plots, and
lets you overlay episode curves of any policies/runs.

To rebuild every plot in `data/plots/` (the 1-1 comparison, per-run plots and
cross-run comparisons) from the saved runs and results, run
`python scripts/make_plots.py`. It lists the run each plot comes from and the
file name it is written to:

| Plot | Made from |
|---|---|
| `baseline_<timestamp>/*.png` | `plot_results.py` on `data/results/baselines.json`, every policy and level (newest folder refreshed in place) |
| `ppo_20261012_144448/ablations.png` | full run vs. the two ablation runs, first 250 updates |
| `ppo_20261012_144448/confidence_vs_deaths.png` | `analyze_ppo_failures.py` |
| `dqn_20261215_130701/training_diagnostics.png` | `plot_dqn_diagnostics.py` |
| `comparison/ppo_vs_dqn.png` | main PPO and DQN runs |
| `comparison/ppo_1-2_transfer_vs_scratch.png` | the three 1-2 runs |
| `comparison/levels_*.png` | `plot_levels.py` |

Training runs are named `ppo_<timestamp>` / `dqn_<timestamp>` by default. The
1-2 and ablation runs were given descriptive names with `--run-dir`.

Notes on comparing fairly:

- Compare **mean distance** and **completion rate**. Mean reward is only
  comparable between policies evaluated with the same reward settings.
- `best.pt` is selected on the best 10-episode window during training, which
  partly selects on luck. If its sampled completion rate comes out lower than
  the late-training rate, also evaluate a late periodic checkpoint
  (`--checkpoint ... --name ppo_final`).

## Results (level 1-1, 100 episodes)

| Policy | Mean distance | Completion | Mean episode length |
|---|---|---|---|
| zero | 40 | 0% | 2000 (hits timeout) |
| always_right | 296 | 0% | 40 |
| random | 663 | 0% | 314 |
| **PPO (sampled)** | **2889** | **82%** | 288 |
| **PPO (greedy)** | **3161** | **100%** | 283 |
| DQN (epsilon = 0.05) | 2593 | 57% | 256 |
| **DQN (greedy)** | **3161** | **100%** | 284 |
| **DQN (greedy, 31 no-op starts)** | **3161** | **100% (31/31)** | 274 |

PPO was trained for 2M environment steps and DQN for 3M. The flag is at
x = 3161. "Always right" dies at the first goomba (x = 296) every time.
Completion rates have Wilson 95% confidence intervals: PPO sampled 82%
(73.4-88.3%), DQN epsilon = 0.05 57% (47.2-66.3%), DQN no-op starts 31/31
(89.0-100%). All numbers are in `data/results/statistics.json`, with plots in
`data/plots/baseline_20261212_213716/`.

PPO here is `data/runs/ppo_20261012_144448`. A later 1-1 PPO run,
`ppo_1-1_20261215_125915` (`models/ppo_1-1_20261215_125915.safetensors`),
finishes 10% sampled (mean distance 1932) and 0% greedy (2021); its rows are
`ppo_wave1_sampled` / `ppo_wave1_greedy` in `baselines.json`.

**DQN.** The greedy policy finishes the level in 284 steps, about as fast as
greedy PPO (283), and it finishes from every one of the 31 no-op start
offsets. In a wider check (not in the results files) it finished from 88 of
90 offsets (0-89) and 89/100 episodes with epsilon = 0.01. With epsilon =
0.05 it finishes 57% of the time; a second 100-episode run of the same
checkpoint gave 71%, so this number is noisy. The failures are deaths spread
over the whole level after a random action knocks Mario off his usual path:
DQN learns the states its own policy visits well and recovers from
perturbations less well than sampled PPO does.

The 500k-step DQN of the earlier milestone finished 10% of episodes with
epsilon = 0.05 and 0% greedy: greedy play stood in front of the flagpole
block, pushing right without jumping, until the 2000-step timeout. Its
Q-values there were nearly tied and all overestimated, the usual weakness of
an argmax policy early in training. Training longer fixed it with no change
to the algorithm (see [Training DQN to finish the
level](#training-dqn-to-finish-the-level)).

**PPO vs DQN sample efficiency.** `data/plots/comparison/ppo_vs_dqn.png` puts both
training curves on an environment-step axis. Over the first 500k steps DQN's
training distance rises faster than PPO's (about 2000 vs 1600 at 500k). PPO
keeps improving and its sampled policy clears the level by 2M steps. DQN's
greedy evaluations reach the flag from about 1M steps, but its training
distance (measured with epsilon = 0.05) levels off around 2500, because
random actions keep killing it. The DQN run took roughly 15 hours on MPS,
much of it sharing the machine with other runs.

### Why sampled PPO finishes less often than greedy PPO

`python scripts/analyze_ppo_failures.py --run data/runs/ppo_20261012_144448`
writes `data/results/ppo_failures.json` and
`data/plots/ppo_20261012_144448/confidence_vs_deaths.png`.

- The 18 sampled failures are spread over about 10 different 100-px stretches
  of the level. The biggest clusters are 1700-1800 (5 deaths) and 2400-2500
  (3). No single obstacle explains the gap.
- On the greedy run, the policy gives its chosen action only 0.645
  probability on average (below 0.5 at 84 steps). Even counting only
  "jump vs. no jump", it puts 0.87 on the greedy choice.
- So a sampled run is very unlikely to follow the greedy run: the chance is
  about 10^-61 for the exact actions and 10^-20 for the jump pattern. Sampled
  runs constantly leave the greedy path and usually recover (82%). Confidence
  is not lower where deaths happen (mean p_greedy 0.66 in death bins vs 0.64
  elsewhere).
- Conclusion: the gap comes from the policy still being fairly random (high
  entropy) everywhere, not from one hard spot. Greedy play removes that
  randomness. The same reasoning is why the
  no-entropy ablation below finishes more often when sampled.

### PPO ablations

Reproduce with `python scripts/train.py --updates 1000 --normalize-returns false`
or `--ent-coef 0`, stopped after 250 updates.

Each run turns off one ingredient, trains on 1-1 with the same 1000-update LR
schedule as the full run, and is stopped after 250 updates (512k steps, single
seed). Plot: `data/plots/ppo_20261012_144448/ablations.png`. Metrics are averaged over
updates 221-250. Evaluation is 30 episodes of the update-250 checkpoint
(`data/results/ablations.json`).

| Run | Train mean distance | Entropy | Explained variance | Value loss | Eval sampled (distance / completion) |
|---|---|---|---|---|---|
| Full (first 250 updates of the main run) | 1640 | 1.22 | 0.80 | 0.19 | n/a (no checkpoint kept at 250) |
| No return normalization | 1734 | 1.21 | 0.80 | 5425 | 1810 / 10% |
| No entropy bonus | 2815 | 0.51 | 0.94 | 0.04 | 2805 / 70% |

- **Return normalization** did not matter in this window. The critic's loss
  is in raw reward units (around 5000 instead of 0.2), but explained variance
  and learning speed are the same as the full run.
- **Without the entropy bonus**, PPO learns much faster in the first 250
  updates: entropy falls to 0.5 and sampled play already finishes 70% of the
  time. Its greedy policy got stuck (0/30), as DQN's did. The entropy bonus
  keeps the policy exploratory, which slows early progress. That is also why
  the full run's sampled policy is random enough to die 18% of the time. One
  short run with one seed cannot show whether removing the bonus hurts in the
  long run (premature convergence). That would need full-length runs.

## Other World 1 levels

Every script takes `--level` (default `1-1`; `--env` takes a full env id, and
training also accepts `world1` or a comma-separated list to train on several
levels at once). The evaluation scripts merge other levels into
`data/results/baselines.json` with a level suffix, e.g. `ppo_sampled_1-2`.
The transfer and scratch runs below were evaluated before that convention and
are in `data/results/levels.json` with labels like `ppo12_transfer_sampled@1-2`;
`python scripts/plot_levels.py` summarizes them into
`data/results/level_statistics.json` and `data/plots/comparison/levels_*.png`.

**Zero-shot generalization (PPO trained on 1-1 only, 100 sampled / 20 greedy
episodes per level).** The agent does not generalize. It does only slightly
better than random and finishes nothing:

| Level | PPO sampled | PPO greedy | Random | Always-right |
|---|---:|---:|---:|---:|
| 1-2 | 0% (mean 639) | 0% (677) | 0% (537) | 0% (180) |
| 1-3 | 0% (mean 399) | 0% (420) | 0% (331) | 0% (292) |
| 1-4 | 0% (mean 489) | 0% (549) | 0% (363) | 0% (230) |

**Training on 1-2: transfer vs. scratch.** Two runs of 100 updates (205k
steps): one from random weights, one initialized from the 1-1 agent
(`--init-from`, which loads the weights with fresh optimizers). The transfer
run is ahead the whole time (training mean distance about 1700 vs 1170 at
the end). Plot: `data/plots/comparison/ppo_1-2_transfer_vs_scratch.png`.

| Run (30 episodes on 1-2, best.pt) | Sampled distance | Greedy distance | Completion |
|---|---|---|---|
| Scratch, 100 updates | 1238 | 1192 | 0% |
| Transfer, 100 updates | 1459 | 969 | 0% |

**Continued transfer run.** Starting from the transfer run's update-100
checkpoint, PPO trained for another 200 updates (410k steps), so it has seen
615k steps on 1-2 plus the 1-1 pre-training. The curve first dips, because
`--init-from` resets the optimizer and restarts the LR schedule at its peak.
It then climbs to a training mean distance of about 2550. Training
completion rose from 0% to 32% and then 67% over the last ~470 episodes.
Evaluation, 100 episodes on 1-2:

| Checkpoint | Sampled distance | Sampled completion | Greedy |
|---|---|---|---|
| best.pt | 2577 | **36%** (27.3-45.8%) | 2946, 0% (stuck) |
| final (update 200) | 2703 | **61%** (51.2-70.0%) | 2930, 0% (stuck) |

`best.pt` was picked on a lucky 10-episode window earlier in the run. The
final checkpoint is clearly better, matching the late-training completion rate.

So the agent learns to finish 1-2, but only when it starts from the 1-1
weights and trains about three times longer than the first runs. Greedy play
gets stuck here as well, so on 1-2 sampled play is the better choice. On 1-1
it was the other way around.

**A separate 1-2 run.** `ppo_1-2_20261215_125915` (exported as
`models/ppo_1-2_20261215_125915.safetensors`) finishes 1-2 in 53% of 100
sampled episodes (mean distance 2631) and 0% greedy (2674). Its rows are
`ppo12_wave1_sampled_1-2` / `ppo12_wave1_greedy_1-2` in `baselines.json`.

## Tests

```bash
bash run.sh test
```

Expected: all tests pass. Most tests use a fake environment (`tests/fakes.py`),
so they run without the emulator. `test_environment.py` and `test_runner.py`
use the real game and open a window briefly.

To run only the emulator-free tests:

```bash
export PYTHONPATH="$PWD"
pytest tests/test_preprocessing.py tests/test_reward.py tests/test_rollout_buffer.py \
       tests/test_logger.py tests/test_evaluation.py tests/test_checkpoint.py \
       tests/test_ppo.py tests/test_trainer.py tests/test_policies.py tests/test_config.py \
       tests/test_replay_buffer.py tests/test_dqn.py tests/test_dqn_trainer.py \
       tests/test_dashboard_levels.py tests/test_plot_run_levels.py
```

The DQN tests are emulator-free too, and can also be run on their own with
`pytest -k dqn`.

## Dashboard

```bash
bash scripts/start_dashboard.sh       # http://localhost:8000
```

Pages: **Overview** (all runs), **Train** (launch/stop training), **Grid
Search** (hyper-parameter sweeps), **Play** (live game view of a checkpoint)
and **Results** (baseline statistics, plots and policy comparison).

The **Train** page has an algorithm selector: choosing DQN shows the DQN
hyperparameters (total steps, buffer size, batch size, epsilon schedule,
target update frequency) and launches `scripts/train_dqn.py` instead of
`scripts/train.py`. The run pages read `loss`/`td_error` for DQN runs and
`policy_loss`/`value_loss` for PPO runs. Runs trained on multiple levels also
show a per-level metrics chart and per-level distance/completion plots.

### Static per-level plots

Generate report-ready PNGs for one run without the dashboard:

```bash
python scripts/plot_run_levels.py --run data/runs/<run_id>
```

Outputs go to `data/plots/<run_id>_levels/` by default. The script writes
per-level training curves from `metrics.jsonl` (`mean_distance`,
`completion_rate`, `mean_reward`, `mean_episode_length`) and, when
`episodes.json` exists, a per-level distance boxplot and completion-rate bars.
Use `--output-dir` to choose another destination. Single-update runs still
produce visible markers.

## Project layout

```
src/
  paths.py              Data directory layout (runs/, results/, plots/)
  environment/
    mario_environment.py   Environment wrapper (frame skip, preprocessing, reward shaping)
    preprocessing.py       Grayscale, resize, 4-frame stacking
    reward.py              Shaped reward (progress, time penalty, death/flag)
  algorithms/
    cnn.py                 CNN policy/value network
    ppo.py                 PPO agent (act, GAE, normalized-value critic, clipped minibatch updates)
    dqn.py                 DQN agent (epsilon-greedy, target network, Huber TD loss,
                           optional Double DQN and n-step targets)
  training/
    rollout_buffer.py      Trajectory storage for on-policy training
    replay_buffer.py       Circular transition buffer + n-step accumulator for DQN
    runner.py              Runs episodes and collects rollouts
    trainer.py             PPO training loop (rollout -> GAE -> update -> checkpoint)
    dqn_trainer.py         DQN training loop (act -> store -> sample -> gradient step)
    logger.py              Per-step records and per-episode statistics
    levels.py              Shared per-level metric key parsing
    checkpoint.py          Save/load models, keep top-k by score plus best
    config.py              YAML config load/save, seeding, device resolution
  policies/
    baselines.py           Random and constant baseline policies
    ppo_policy.py          Loads a trained checkpoint for play/eval (sampled or greedy)
    dqn_policy.py          Loads a trained checkpoint for play/eval (epsilon-greedy)
  evaluation/
    evaluation.py          Shared evaluation for every agent
scripts/
  train.py               Train PPO (./run.sh train)
  train_dqn.py           Train DQN (./run.sh train_dqn)
  play_mario.py          Watch a policy play (random/right/ppo/dqn --checkpoint ...)
  evaluate_baseline.py   Evaluate baselines with the shared harness
  evaluate_ppo.py        Evaluate a trained PPO run and merge into the comparison
  evaluate_dqn.py        Evaluate a trained DQN run (greedy, eps=0.05, no-op starts) and merge
  verify_dqn.py          Smoke test: env + agent + buffer + a gradient step
  verify_dashboard.py    Check the dashboard dispatch and template rendering
  analyze_results.py     Calculate statistics with pandas
  analyze_ppo_failures.py  Where sampled PPO dies vs. policy confidence on the greedy run
  plot_levels.py         Per-level (World 1) statistics and plots
  plot_training_curves.py  Overlay training curves of several runs vs. env steps
  plot_results.py        Generate plots from saved results
  plot_dqn_diagnostics.py  All training diagnostics of one DQN run in one figure
  plot_run_levels.py     Generate static per-level training and episode plots
  make_plots.py          Regenerate every plot in data/plots/ (one entry per plot)
  full_analysis.py       End-to-end baseline analysis (eval + analyze + plot)
  grid_search.py         Hyper-parameter sweep runner (N processes at a time)
  weights.py             Export/push/pull model weight artifacts
  start_dashboard.sh     Start the dashboard in the background
  train_daemon.sh        Daemonized training that auto-resumes on crash
configs/
  ppo.yaml               Default PPO training configuration
  dqn.yaml               Default DQN training configuration
  baselines.yaml         Baseline policies for evaluation
tests/                   pytest suite (fakes.py is an emulator-free fake environment)
dashboard/
  server/                FastAPI app: runs, results, training, play, grid search APIs
  templates/             Jinja2 pages
  static/                CSS
data/
  runs/<run_id>/        One training run: config, metrics.jsonl, episodes.json,
                        checkpoints/, plots/            (gitignored)
  results/              baselines.json + statistics.json (all policies and
                        levels), levels.json + level_statistics.json (earlier
                        per-level runs), ablations.json, ppo_failures.json
                        (gitignored)
  plots/                PNGs (tracked in git; rebuild with make_plots.py):
    baseline_<timestamp>/   plot_results.py: every policy and level in baselines.json
    <run_id>/               plots for one run (ppo_*: ablations,
                            failure analysis; dqn_*: training diagnostics)
    <run_id>_levels/        plot_run_levels.py: per-level plots of one run
    comparison/             across runs: PPO vs DQN, 1-2 transfer,
                            per-level results
```

## Using the environment

```python
from src.environment.mario_environment import make_training_environment

env = make_training_environment()   # frame skip 4, (4, 84, 84) observations, shaped reward
result = env.reset()
result = env.step(1)                # dict: observation, reward, raw_reward, episode_ended, info
env.close()
```

`MarioEnvironment()` with no arguments gives raw frames and the built-in reward.

## Status

- **PPO (1-1):** trained and evaluated (100 eps): sampled 82% completion
  (mean 2889), greedy 100% (3161). Via `src/algorithms/ppo.py` +
  `src/training/trainer.py`, run with `./run.sh train`.
- **DQN (1-1):** Double DQN with 3-step returns (`src/algorithms/dqn.py` +
  `src/training/dqn_trainer.py`, `./run.sh train_dqn`), trained for 3M steps
  on MPS. Greedy play finishes 100% of episodes, including from all 31 no-op
  start offsets, and epsilon = 0.05 finishes 57%.
- **Other levels:** the 1-1 PPO agent does not clear 1-2/1-3/1-4 zero-shot
  (0% completion, partial distance transfer). Starting from it speeds up
  learning on 1-2, and continued training finishes 1-2 in 61% of sampled
  episodes.
- **Analysis:** PPO ablations (return normalization, entropy bonus), the
  sampled-vs-greedy failure analysis, PPO vs DQN sample efficiency, and
  reproducible exports + R regression (`scripts/export_analysis_data.py`,
  `analysis/regression.R`, Q1-Q5; Q3/Q4 activate when data is present).
- **Model artifacts/service:** weights-only safetensors export + FastAPI
  predict service (`scripts/weights.py export`, `scripts/serve_model.py`,
  `models/ppo_1-1.*`).
- **Remaining:** final report and video.

## Model weights

Training checkpoints (`*.pt`, gitignored) are the resume artifact; exported `.safetensors` are the serving artifact (see `models/README.md`).

```bash
python scripts/weights.py export --run data/runs/ppo_20261012_144448 --output models/ppo_1-1.safetensors
python scripts/weights.py push --repo-id <user>/mario-ppo --run-id <run_id>
python scripts/weights.py pull --repo-id <user>/mario-ppo --run-id <run_id>
```
