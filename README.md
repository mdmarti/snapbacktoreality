# Mastering Diverse Domains through World Models


A fork of [DreamerV3][website], meant to test how much benefit we get from fine-tuning the policy, using experience in the world,
on top of a fixed, imperfect internal model (a partially trained Dreamerv3 model).

This code is built on the DreamerV3 reimplementation by Danijar Hafner. If you
find it useful, please reference the original paper:

```
@article{hafner2025dreamerv3,
  title={Mastering diverse control tasks through world models},
  author={Hafner, Danijar and Pasukonis, Jurgis and Ba, Jimmy and Lillicrap, Timothy},
  journal={Nature},
  pages={1--7},
  year={2025},
  publisher={Nature Publishing Group}
}
```

To learn more about DreamerV3: the [research paper][paper] and the
[project website][website].

## Manual

Install [JAX][jax] and then the other dependencies:

```sh
uv pip install -U -r requirements.txt
```

Packages for each of the test environments must be installed additionally to use them, using, e.g.:

```sh
uv pip install crafter dm_control
```

Plotting needs `matplotlib` (and `numpy`), which are not in `requirements.txt`:

```sh
uv pip install matplotlib
```

## Training

### Train DreamerV3 (the base model)

```sh
python dreamerv3/main.py --logdir ~/logdir/dreamer --configs crafter
```

Pick the task with a config block (`crafter`, `dmc_proprio`, `dmc_vision`,
`atari`, ...; see `dreamerv3/configs.yaml`), e.g. `--configs atari --task
atari_pong`. Use `--run.steps` for the run length. By default checkpoints are saved
every `--run.save_every` seconds and only the latest is kept
(`--run.keep_ckpts`). To save `N` checkpoints evenly spread over the whole run
by environment step instead (one every `run.steps / N` steps), use
`--run.num_ckpts N`, and set `--run.keep_ckpts` to at least `N + 1` to keep
them all (the extra one is the step-0 checkpoint). (The sweep scripts below do both for you.)

### Fine-tune the policy with PPO

`dreamerv3/ppo_finetune.py` loads a trained Dreamer checkpoint, freezes the
world model, and fine-tunes with PPO on the rewards the real environment
returns:

```sh
python dreamerv3/ppo_finetune.py --ckpt ~/logdir/dreamer/ckpt \
    --configs crafter --logdir ~/logdir/ppo --run.envs 16 --ppo.iters 500
```

The model flags (`--configs`, `--agent.*`) must match the ones used to train
the checkpoint (or pass `--base <dreamer logdir>/config.yaml` to use that run's
settings). Each iteration collects `batch_length` steps from each of
`run.envs` environments, and `run.envs` must be a multiple of `--batch_size` (unless `--ppo.minibatch`
is set).
Variants: `--ppo.critic True` also trains the value head on the real returns,
and `--ppo.learn False` updates nothing (the control below). The step counter
continues from the checkpoint's step.

Note `agent.opt.warmup` is 1000 updates by default, and PPO only makes
`ppo.iters * ppo.epochs * run.envs / batch_size` updates (or `... * run.envs *
batch_length / ppo.minibatch` with `--ppo.minibatch N`, which shuffles N steps
across all envs and time points per minibatch instead of whole trajectories;
default 0 = trajectories), so a short run never leaves the learning rate warmup
(the scripts print a warning). Pass
`--agent.opt.warmup 0` (and tune `--agent.opt.lr`) for PPO.

### The experiment: branch every checkpoint into arms

The question is whether training with real experience on top of an imperfect
world model can match what improving the world model gives, for fewer
environment steps. Each Dreamer checkpoint (step `s`) is branched into arms
that all run for the steps the Dreamer run had left, so every arm ends at the
same total number of environment steps:

| Arm | What it does |
|---|---|
| `continue` (A) | keep training Dreamer (world model and actor-critic) from the checkpoint, with its replay buffer: improving the world model |
| `control` (C) | the checkpoint's own policy acting for the same steps, no updates at all: what "nothing happens" looks like |
| `ppo_critic` (E) | PPO on real rewards with the world model frozen, training the policy and the value head |
| `ppo` (B, optional) | as E but with the value head frozen |

Each arm runs `--replicates` times with different random seeds, and **all arms
are evaluated with the same protocol** (`embodied/run/evaluator.py`): at the
branch point, every `--eval_every` steps, and at the end, on `--eval_episodes`
complete episodes in separate evaluation environments, where every environment
plays the same number of episodes (stopping at the first N finished episodes
would favor short ones). Evaluation steps do not count as training experience.
Evaluations go to `eval.jsonl` of each branch. The Dreamer arm uses the same
evaluator through `--run.eval_every N --run.eval_episodes M` of
`dreamerv3/main.py`.

Two options are available for running this: a Python script
(`scripts/run_ppo_finetune_checkpoints.py`) and a Slurm script
(`scripts/ppo_finetune_checkpoints.sh`). Both train the Dreamer run first
(unless you point them at trained runs) and then call
`scripts/ppo_finetune_checkpoints.py`, which launches one process per branch.

From the command line (no Slurm), running the seeds one after another:

```sh
python scripts/run_ppo_finetune_checkpoints.py --seeds 5 --out runs/sweep \
    --configs crafter --dreamer_steps 3.5e5 --num_ckpts 10 \
    --branch_steps 0 150000 300000 --replicates 3 \
    --eval_every 10000 --eval_episodes 20 --ppo_flags "--agent.opt.warmup 0"
```

Options: `--seeds N` and `--first_seed`, `--out`, `--configs`, `--extra_configs`
(e.g. `size12m`), `--dreamer_steps` (the Dreamer run length and the step count
every branch ends at), `--num_ckpts` (default 10: one Dreamer checkpoint every
`dreamer_steps / num_ckpts` steps, all kept, plus the untrained step-0
checkpoint, so branches can also start from the initial model), `--arms`
(default `continue control ppo_critic`), `--replicates`, `--branch_steps`
(branch only from the checkpoints nearest to these steps; default: every
checkpoint), `--max_branch_steps`, `--eval_every`, `--eval_episodes`,
`--eval_envs`, `--ppo_envs`, `--ppo_flags` (PPO arms only), `--dreamer_flags`
(continue arm only), `--platform cpu`, and `--dry_run` to print the commands
only. To reuse Dreamer runs you already trained, pass `--dreamer_dir
'/path/seed{seed}/dreamer'` (`{seed}` is replaced by the seed) and set
`--dreamer_steps` to what they were trained for; the `continue` arm also needs
each run's `replay/` folder next to its `ckpt/`. To check that the elements
work without running a full model, use `--extra_configs debug` on a small
number of steps.

The cost is dominated by the `continue` arm, which trains Dreamer for
`dreamer_steps - s` steps from each branch point (from step 0 it repeats the
whole run), times arms times replicates times seeds. Choose a few branch points
with `--branch_steps` instead of branching from every checkpoint.

Re-running the same command with the same `--out` resumes: Dreamer continues
from its latest checkpoint and finished branches are skipped (an unfinished
branch is run again from scratch). Use a new `--out` for a fresh experiment.

On a Slurm cluster, `scripts/ppo_finetune_checkpoints.sh` does the same as a
job array, one task per seed (default `--array=0-4`). Edit the cluster settings
at the top of the script (account, `MOUNT_DIR`, singularity `OVERLAY` and
`IMAGE`), then configure it with environment variables:

```sh
CONFIGS=dmc_proprio EXTRA_CONFIGS=size12m NUM_CKPTS=10 DREAMER_STEPS=3.5e5 \
    BRANCH_STEPS="0 150000 300000" REPLICATES=3 PPO_FLAGS="--agent.opt.warmup 0" \
    sbatch --account=<your-account> scripts/ppo_finetune_checkpoints.sh
```

Variables: `CONFIGS`, `EXTRA_CONFIGS`, `DREAMER_STEPS`, `NUM_CKPTS`, `ARMS`,
`REPLICATES`, `BRANCH_STEPS`, `MAX_BRANCH_STEPS`, `EVAL_EVERY`,
`EVAL_EPISODES`, `EVAL_ENVS`, `PPO_ENVS`, `PPO_FLAGS`, `DREAMER_FLAGS`,
`PLATFORM`. The optional positional arguments are a trained `dreamer_dir` (may
contain `{seed}`) and an output directory. Mind the job's time limit: pick
`DREAMER_STEPS` that finishes in time, and split stage 2 over several
submissions with `BRANCH_STEPS` or `ARMS` if needed (finished branches are
skipped). `scripts/crafter_dreamer_then_ppo.sh` is a simpler single-run version
(Dreamer, then PPO from its final checkpoint).

**Chained experiments.** Three launchers, run on the login node, submit the whole
pipeline as chained job arrays (one task per seed; task *i* of each job waits
for task *i* of the previous one, `--dependency=aftercorr`): Dreamer for 350k
steps on a GPU, with checkpoints at exactly the steps you choose
(`run.ckpt_steps`), then the branches on CPUs only, since PPO on the real
environment waits for environment steps and leaves a GPU idle (the cluster
cancels jobs using under 50% of a GPU). `BRANCH_STEPS` is required:

```sh
export BRANCH_STEPS="50000 100000 150000 200000 250000"
scripts/exp1_ppo_plateau.sh        # PPO actor+critic from each branch point, until the score plateaus
scripts/exp2_ppo_fixed_budget.sh   # the same, each branch to 350k total Dreamer + PPO env steps
scripts/exp3_imag_then_ppo.sh      # imagination refinement, then real-world PPO, each stage until plateau
```

Each prints the job ids; the options (`DREAMER_DIR` to reuse trained Dreamer
runs, `ARRAY`, `AFTER=<job id>` to run the experiments one after another,
resources, `PPO_FLAGS`, plateau settings, `DRY_RUN=1` to only print the `sbatch`
commands) are documented at the top of each launcher and of
`scripts/exp_common.sh`. Run the experiments one after another (`AFTER`) or
give them different `OVERLAY_OFFSET`s (with overlay copies for those indices):
the read-write container overlay is one copy per array index and cannot be
shared by jobs that run at the same time.
A branch's `branch.json` records why and at which step it stopped. Under the
launchers, `scripts/ppo_finetune_checkpoints.sh` (`STAGES`, `CKPT_STEPS`,
`PLATEAU`) and `scripts/imag_then_ppo.sh` do the work, calling
`ppo_finetune_checkpoints.py --until_plateau` and
`imag_then_ppo.py --branch_steps`.

Output layout, for seed `N`:

```
<out>/seed<N>/dreamer/                                  Dreamer run: ckpt/, replay/, config.yaml, scores.jsonl, metrics.jsonl
<out>/seed<N>/branch/<checkpoint>/<arm>/rep<R>/         one branch: branch.json (what it is), eval.jsonl (evaluations),
                                                        config.yaml, metrics.jsonl, scores.jsonl, run.log
```

## View results

All runs write scalar metrics as JSON lines (`metrics.jsonl`, and
`scores.jsonl` for episode scores; the score key is `episode/score`).

**Branch arms** (scores of every arm, mean over replicates, band across seeds):

```sh
python scripts/plot_branches.py runs/sweep --out branches.png
```

One panel per branch point shows the evaluation score of each arm against
total environment steps, and the last panel shows the gain over the
checkpoint's own score against the steps after the branch, averaged over
branch points. The checkpoint's score is the mean of all arms' evaluations at
the branch point, which are the same policy. A table of final scores and gains
(mean ± s.e.m. over seeds) is printed. `--arms` restricts the arms, `--band`
sets the band width in standard deviations, and `--columns` the panels per row.

**Legacy sweep plot** (results of the earlier PPO-only sweep, in
`<out>/seed<N>/ppo/<checkpoint>/`): `python scripts/plot_ppo_sweep.py <out>
--smooth 5`. It plots training episode scores and does not apply to the arms
above.

**Dreamer-only vs Dreamer-then-PPO** (single runs made by
`scripts/crafter_dreamer_then_ppo.sh`):

```sh
python scripts/plot_dreamer_vs_ppo.py <dreamer_outdir> <ppo_outdir> --out plot.png
```

**Interactive HTML page of every logged metric** for one or more runs (smoothing
slider, name filter, zoom, summary table; one self-contained file, up to 8
runs overlaid):

```sh
python scripts/plot_metrics_html.py <logdir> [<logdir> ...] --out metrics.html
```

Training runs also write Scope summaries, which can be browsed live in the
upstream viewer (`uv pip install -U scope`, then `python -m scope.viewer
--basedir <logdir> --port 8000`). `scripts/jsonl_to_scope.py <metrics.jsonl> <outdir>` converts a
JSONL file to Scope summaries.

# Tips (retained from original repo)

- All config options are listed in `dreamerv3/configs.yaml` and you can
  override them as flags from the command line.
- The `debug` config block reduces the network size, batch size, duration
  between logs, and so on for fast debugging (but does not learn a good model).
- By default, the code tries to run on GPU. You can switch to CPU or TPU using
  the `--jax.platform cpu` flag.
- You can use multiple config blocks that will override defaults in the
  order they are specified, for example `--configs crafter size50m`.
- By default, metrics are printed to the terminal, appended to a JSON lines
  file, and written as Scope summaries. Other outputs like WandB and
  TensorBoard can be enabled in the training script.
- If you get a `Too many leaves for PyTreeDef` error, it means you're
  reloading a checkpoint that is not compatible with the current config. This
  often happens when reusing an old logdir by accident.
- If you are getting CUDA errors, scroll up because the cause is often just an
  error that happened earlier, such as out of memory or incompatible JAX and
  CUDA versions. Try `--batch_size 1` to rule out an out of memory error.
- Many environments are included, some of which require installing additional
  packages. See the `Dockerfile` for reference.
- To continue stopped training runs, simply run the same command line again and
  make sure that the `--logdir` points to the same directory.

# Disclaimer

This repository is a fork of a reimplementation of DreamerV3 based on the open
source DreamerV2 code base. The upstream implementation is unrelated to Google
or DeepMind and has been tested to reproduce the official results on a range of
environments. The PPO fine-tuning code and scripts added in this fork have not
been validated against any published results. The original code is released
under the MIT license (see `LICENSE`).

[jax]: https://github.com/google/jax#pip-installation-gpu-cuda
[paper]: https://arxiv.org/pdf/2301.04104
[website]: https://danijar.com/dreamerv3
