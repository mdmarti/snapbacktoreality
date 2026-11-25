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
world model and value head, and fine-tunes only the policy with PPO on the
rewards the real environment returns:

```sh
python dreamerv3/ppo_finetune.py --ckpt ~/logdir/dreamer/ckpt \
    --configs crafter --logdir ~/logdir/ppo --run.envs 16 --ppo.iters 500
```

The model flags (`--configs`, `--agent.*`) must match the ones used to train
the checkpoint. Each iteration collects `batch_length` steps from each of
`run.envs` environments, and `run.envs` must be a multiple of `--batch_size`.

### Sweep every checkpoint, across seeds

This is the main experiment: train Dreamer, then start PPO from each of its
checkpoints and run it until the Dreamer run's total step count, so that
"Dreamer at step T" and "checkpoint at step s + PPO for T - s steps" have seen
the same number of environment steps. Two options are available for running this:
a python script (`scripts/run_ppo_finetune_checkpoints.py`) and a SLURM
script (`scripts/ppo_finetune_checkpoints.sh`).

From the command line (no Slurm), running the seeds one after another:

```sh
python scripts/run_ppo_finetune_checkpoints.py --seeds 5 --out runs/sweep \
    --configs crafter --dreamer_steps 3.5e5 --num_ckpts 10
```

Options: `--seeds N` and `--first_seed`, `--out`, `--configs`, `--extra_configs`
(e.g. `size12m`), `--dreamer_steps` (the Dreamer run length and the step count
every PPO run finishes at), `--num_ckpts` (default 10: one Dreamer checkpoint every
`dreamer_steps / num_ckpts` steps, all kept, plus the untrained step-0
checkpoint, so PPO also starts from the initial model),
`--ppo_envs`, `--ppo_flags "--agent.opt.lr 1e-4 --ppo.clip 0.1"`, `--platform
cpu`, and `--dry_run` to print the commands only. To reuse Dreamer runs you
already trained, pass `--dreamer_dir '/path/seed{seed}/dreamer'` (`{seed}` is
replaced by the seed) and set `--dreamer_steps` to what they were trained for.
To check most elements are functioning as expected, 
without running a full model, use `--extra_configs debug`.

Re-running the same command with the same `--out` resumes: Dreamer continues
from its latest checkpoint and finished PPO checkpoints are skipped. Use a new
`--out` for a fresh experiment.

On a Slurm cluster, `scripts/ppo_finetune_checkpoints.sh` does the same as a
job array, one task per seed (default `--array=0-4`). Edit the cluster settings
at the top of the script (account, `MOUNT_DIR`, singularity `OVERLAY` and
`IMAGE`), then configure it with environment variables:

```sh
CONFIGS=dmc_proprio EXTRA_CONFIGS=size12m NUM_CKPTS=10 DREAMER_STEPS=3.5e5 \
    sbatch --account=<your-account> scripts/ppo_finetune_checkpoints.sh
```

Variables: `CONFIGS`, `EXTRA_CONFIGS`, `DREAMER_STEPS`, `NUM_CKPTS`,
`PPO_ENVS`, `PPO_FLAGS`, `PLATFORM`. The optional
positional arguments are a trained `dreamer_dir` (may contain `{seed}`) and an
output directory. Mind the job's time limit: pick `DREAMER_STEPS` that finishes
in time, and note that each PPO run lasts `DREAMER_STEPS - checkpoint step`
steps, so early checkpoints are expensive. `scripts/crafter_dreamer_then_ppo.sh`
is a simpler single-run version (Dreamer, then PPO from its final checkpoint).

Output layout, for seed `N`:

```
<out>/seed<N>/dreamer/                      Dreamer run: ckpt/, config.yaml, scores.jsonl, metrics.jsonl
<out>/seed<N>/ppo/<checkpoint name>/        one PPO fine-tune per checkpoint (ckpt/, config.yaml, scores.jsonl, metrics.jsonl)
```

## View results

All runs write scalar metrics as JSON lines (`metrics.jsonl`, and
`scores.jsonl` for episode scores; the score key is `episode/score`).

**Sweep plot** (Dreamer and each PPO branch, mean ± std across seeds):

```sh
python scripts/plot_ppo_sweep.py runs/sweep --smooth 5 --out sweep.png
```

The Dreamer curve is drawn once, and each PPO fine-tune is drawn starting at
the Dreamer step of its checkpoint. The plot is clipped to the region where PPO
ran. `--smooth` is the moving-average window in episodes (default 20; PPO runs
are short, so a small value is better), `--band` the band width in standard
deviations, and `--dreamer '/path/seed{seed}/dreamer'` points at Dreamer runs
stored elsewhere. Leave out `--out` to open a window instead. Checkpoint steps
are read from each Dreamer checkpoint's `step.pkl`; if that file is missing
they are estimated from the PPO run lengths, with a warning.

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
