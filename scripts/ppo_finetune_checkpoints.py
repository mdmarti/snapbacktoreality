"""PPO fine-tune every checkpoint of a DreamerV3 run up to the run's total steps.

Takes a DreamerV3 run directory (the logdir containing `ckpt/` and, ideally,
`config.yaml`) or its `ckpt/` directory. For each checkpoint, oldest first, the
frozen world model, value head and initial policy are loaded, and the policy is
fine-tuned with PPO for the environment steps the Dreamer run still had to go
after that checkpoint: total - checkpoint step. So Dreamer at its final step
and "checkpoint + PPO" have both seen the same total number of environment
steps, which makes them directly comparable. A checkpoint at step 100k of a
350k-step run gets a 250k-step PPO run, and one at 300k gets 50k.

The total is --total_steps if given, otherwise the last step logged by the
Dreamer run (scores.jsonl / metrics.jsonl), or the last checkpoint's step if
that is larger. Checkpoints at or past the total are skipped.

Each fine-tuned model is written to its own directory:

  <out>/<checkpoint name>/
    ckpt/          fine-tuned PPO checkpoint
    metrics.jsonl  all metrics of that fine-tuning run
    scores.jsonl   episode scores
    config.yaml    the config used

Example:

  python scripts/ppo_finetune_checkpoints.py \
    --dreamer ~/logdir/dreamer/20250101T000000 \
    --out ~/logdir/ppo_sweep \
    --run.envs 16 --jax.platform cuda

Unrecognized flags (e.g. --ppo.epochs, --agent.opt.lr, --run.envs) are passed
through to ppo_finetune. The model config is read from the Dreamer run's
config.yaml, so model flags need not be repeated; if there is no config.yaml,
pass --configs as for ppo_finetune.py. Fine-tuned checkpoints that already
have a `done` marker in <out> are skipped, so an interrupted sweep can resume.
"""

import argparse
import gc
import json
import pathlib
import pickle
import sys

root = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))

import elements
import ruamel.yaml as yaml

from dreamerv3 import ppo_finetune


def checkpoint_step(path):
  """Env step of a checkpoint.

  Dreamer saves the step counter inside the checkpoint (`step.pkl`) and names
  the folder only by timestamp; a `-<step>` suffix is used if present.
  """
  if '-' in path.name:
    try:
      return int(path.name.rsplit('-', 1)[1])
    except ValueError:
      pass
  return int(pickle.loads((path / 'step.pkl').read_bytes()))


def list_checkpoints(directory):
  """Completed checkpoints as (step, path), sorted by step."""
  directory = elements.Path(directory)
  if (directory / 'ckpt').exists():
    directory = directory / 'ckpt'
  found = []
  for path in directory.glob('*'):
    if path.name == 'latest' or not (path / 'done').exists():
      continue
    found.append((checkpoint_step(path), path))
  found.sort(key=lambda x: (x[0], x[1].name))
  if not found:
    raise FileNotFoundError(f'No completed checkpoints in {directory}')
  return found


def logged_total_steps(dreamer):
  """Largest step in the Dreamer run's scores.jsonl / metrics.jsonl, or 0."""
  best = 0
  for base in (dreamer, dreamer.parent):
    for name in ('scores.jsonl', 'metrics.jsonl'):
      path = base / name
      if not path.exists():
        continue
      for line in path.read().splitlines():
        if line.strip():
          try:
            best = max(best, int(json.loads(line).get('step', 0)))
          except ValueError:
            pass
      if best:
        return best
  return best


def remaining_steps(ckpts, total):
  """Env steps from each checkpoint to the end of the Dreamer run."""
  return [max(0, total - step) for step, _ in ckpts]


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--dreamer', required=True, help='Dreamer run dir or ckpt dir')
  ap.add_argument('--out', required=True, help='Output directory')
  ap.add_argument(
      '--total_steps', type=float, default=None,
      help='Total env steps of the Dreamer run; each PPO run lasts this minus '
      "its checkpoint's step. Default: the last step the run logged.")
  args, other = ap.parse_known_args()

  dreamer = elements.Path(str(pathlib.Path(args.dreamer).expanduser()))
  out = elements.Path(str(pathlib.Path(args.out).expanduser()))
  ckpts = list_checkpoints(dreamer)
  total = int(args.total_steps) if args.total_steps else max(
      logged_total_steps(dreamer), ckpts[-1][0])
  steps = remaining_steps(ckpts, total)
  print(f'Dreamer run total: {total} env steps')

  base = None
  cfgfile = dreamer / 'config.yaml'
  if not cfgfile.exists() and (dreamer.parent / 'config.yaml').exists():
    cfgfile = dreamer.parent / 'config.yaml'
  if cfgfile.exists():
    base = yaml.YAML(typ='safe').load(cfgfile.read())
    print('Model config from', cfgfile)

  print(f'{len(ckpts)} checkpoints:')
  for (step, path), n in zip(ckpts, steps):
    print(f'  {path.name}: fine-tune for ~{n} steps (to total {total})')

  for (step, path), n in zip(ckpts, steps):
    logdir = out / path.name
    if (logdir / 'ckpt').exists() and elements.Checkpoint(
        logdir / 'ckpt').latest():
      print(f'Skipping {path.name}: already fine-tuned')
      continue
    if n <= 0:
      print(f'Skipping {path.name}: at the end of the Dreamer run')
      continue

    flags = ['--ckpt', str(path), '--logdir', str(logdir), *other]
    # Parse once with a placeholder iteration count to learn the number of env
    # steps per iteration (envs * batch_length), which depends on the flags.
    config = ppo_finetune.parse_config(flags, base)
    if base is not None and not any(
        f.startswith('--logger.outputs') for f in other):
      config = config.update(logger=dict(outputs=['jsonl']))
    per_iter = config.run.envs * config.batch_length
    iters = max(1, round(n / per_iter))
    # Save only at the end (save_every = iters): a mid-run save would make an
    # interrupted run look finished and be skipped on resume.
    config = config.update(ppo=dict(iters=iters, save_every=iters))
    print(f'=== {path.name}: {iters} iterations x {per_iter} steps '
          f'= {iters * per_iter} steps (target {n}) ===')
    ppo_finetune.run(config)
    gc.collect()


if __name__ == '__main__':
  main()
