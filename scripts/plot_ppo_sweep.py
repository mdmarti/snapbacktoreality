"""Plot a Dreamer run and its per-checkpoint PPO fine-tunes, across seeds.

  python scripts/plot_ppo_sweep.py SWEEP_DIR [--out plot.png]

SWEEP_DIR holds one directory per seed N:

  SWEEP_DIR/seed<N>/dreamer/                 Dreamer run (ckpt/, scores.jsonl)
  SWEEP_DIR/seed<N>/ppo/<ckpt name>/         one PPO fine-tune per checkpoint

(The older SWEEP_DIR/<N>/seed<N>/... layout also works.)

Plotted (episode/score, moving-averaged, mean +- std band across seeds):
  * the Dreamer run, on its own env-step axis;
  * for each checkpoint index k, the PPO fine-tune branching off Dreamer at
    that checkpoint. Its steps restart at 0, so they are shifted by the
    checkpoint's Dreamer step (mean across seeds, since checkpoints are
    saved by wall-clock time and fall at slightly different steps per seed).
    The k-th checkpoint of every seed is grouped together.

Checkpoint folders are named by timestamp (e.g. 20261104T111236F996268), which
sort chronologically. Each one's step comes from a "-<step>" name suffix, else
from step.pkl in the Dreamer ckpt directory. If neither is available (e.g.
step.pkl was not downloaded) it is reconstructed: each PPO run lasts about
one checkpoint interval, so the last checkpoint is placed at the end of the
Dreamer run and earlier ones are spaced back from it by the PPO run lengths. If the Dreamer run is shared
between seeds (a dreamer_dir given to the .sh), pass --dreamer with a path
template, e.g. --dreamer '/scratch/me/runs/seed{seed}/dreamer'.
"""

import argparse
import json
import pathlib
import pickle
import re
import sys

import matplotlib.pyplot as plt
import numpy as np

KEY = 'episode/score'
DREAMER_COLOR = '#0072B2'
PPO_COLOR = '#8B0000'


def load_scores(logdir, key=KEY):
  logdir = pathlib.Path(logdir)
  for name in ('scores.jsonl', 'metrics.jsonl'):
    path = logdir / name
    if path.exists():
      break
  else:
    return None
  steps, scores = [], []
  with path.open() as f:
    for line in f:
      if not line.strip():
        continue
      row = json.loads(line)
      if key in row:
        steps.append(row['step'])
        scores.append(row[key])
  if not steps:
    return None
  order = np.argsort(steps, kind='stable')
  return np.array(steps, float)[order], np.array(scores, float)[order]


def smooth(x, y, k):
  """Moving average over k episodes, positioned at the window's last step."""
  k = max(1, min(k, len(y)))
  ys = np.convolve(y, np.ones(k) / k, mode='valid')
  return x[k - 1:], ys


def aggregate(curves, num=200):
  """Mean/std across curves [(x, y)] on a shared grid, NaN outside range.

  Returns (grid, mean, std) or None. Grid spans [0, longest curve end];
  where fewer than all curves reach, the statistic uses those that do.
  """
  curves = [c for c in curves if c is not None and len(c[0])]
  if not curves:
    return None
  lo = min(c[0][0] for c in curves)
  hi = max(c[0][-1] for c in curves)
  grid = np.linspace(lo, hi, num)
  stack = np.full((len(curves), num), np.nan)
  for i, (x, y) in enumerate(curves):
    inside = (grid >= x[0]) & (grid <= x[-1])
    stack[i, inside] = np.interp(grid[inside], x, y)
  with np.errstate(all='ignore'):
    mean = np.nanmean(stack, 0)
    std = np.nanstd(stack, 0)
  keep = np.isfinite(mean)
  return grid[keep], mean[keep], std[keep]


def checkpoint_step(name, dreamer_dir):
  m = re.search(r'-(\d+)$', name)
  if m:
    return int(m.group(1))
  for base in (dreamer_dir / 'ckpt', dreamer_dir):
    pkl = base / name / 'step.pkl'
    if pkl.exists():
      return int(pickle.loads(pkl.read_bytes()))
  return None


def seed_dirs(sweep):
  """(seed, directory holding dreamer/ and ppo/), sorted by seed."""
  found = {}
  for p in sweep.iterdir():
    if not p.is_dir():
      continue
    if re.fullmatch(r'seed\d+', p.name):
      found[int(p.name[4:])] = p
    elif re.fullmatch(r'\d+', p.name) and (p / f'seed{p.name}').is_dir():
      found.setdefault(int(p.name), p / f'seed{p.name}')  # older layout
  return sorted(found.items())


def main():
  parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  parser.add_argument('sweep_dir')
  parser.add_argument('--dreamer', help='Dreamer logdir template with {seed} '
                      '(default: SWEEP_DIR/seed<N>/dreamer)')
  parser.add_argument('--smooth', type=int, default=20,
                      help='moving-average window in episodes (default 20)')
  parser.add_argument('--band', type=float, default=1.0,
                      help='band half-width in std deviations (default 1)')
  parser.add_argument('--out', help='save to this file instead of showing')
  args = parser.parse_args()

  sweep = pathlib.Path(args.sweep_dir).expanduser()
  seeds = seed_dirs(sweep)
  if not seeds:
    sys.exit(f'No seed<N> directories in {sweep}')

  dreamer_curves = []
  # branches[k] = list of (checkpoint step, smoothed (rel_step, score) curve)
  branches = {}
  for seed, sd in seeds:
    ddir = (pathlib.Path(args.dreamer.format(seed=seed)).expanduser()
            if args.dreamer else sd / 'dreamer')
    d = load_scores(ddir)
    if d is None:
      print(f'seed{seed}: no Dreamer scores in {ddir}', file=sys.stderr)
    else:
      dreamer_curves.append(smooth(*d, args.smooth))

    ppo = sd / 'ppo'
    names = [p.name for p in ppo.iterdir() if p.is_dir()] if ppo.exists() else []
    names.sort()  # timestamp names sort chronologically
    scores = {n: load_scores(ppo / n) for n in names}
    for n in names:
      if scores[n] is None:
        print(f'seed{seed}/{n}: no scores, skipped', file=sys.stderr)
    names = [n for n in names if scores[n] is not None]
    steps = [checkpoint_step(n, ddir) for n in names]
    if names and None in steps:
      if d is None:
        print(f'seed{seed}: checkpoint steps unknown and no Dreamer scores '
              'to reconstruct them, skipped', file=sys.stderr)
        continue
      # Interval after checkpoint k ~ length of PPO run k; the last
      # checkpoint is the end of the Dreamer run.
      lengths = [scores[n][0].max() for n in names]
      steps = [d[0].max() - sum(lengths[k:-1]) for k in range(len(names))]
      print(f'seed{seed}: checkpoint steps not found, estimated from PPO '
            'run lengths', file=sys.stderr)
    for k, (step, name) in enumerate(zip(steps, names)):
      s = scores[name]
      x, y = smooth(*s, args.smooth)
      branches.setdefault(k, []).append((step, (x, y)))

  fig, ax = plt.subplots(figsize=(11, 6))

  def draw(agg, offset, color, label=None, lw=2):
    grid, mean, std = agg
    ax.plot(grid + offset, mean, color=color, linewidth=lw, label=label)
    ax.fill_between(grid + offset, mean - args.band * std,
                    mean + args.band * std, color=color, alpha=0.15,
                    linewidth=0)

  # PPO branches first: they define the region to plot.
  drawn = []
  for k in sorted(branches):
    items = branches[k]
    agg = aggregate([c for _, c in items])
    if agg is None:
      continue
    start = float(np.mean([s for s, _ in items]))
    drawn.append((agg, start, len(items)))
  lo = min((st for _, st, _ in drawn), default=None)
  hi = max((st + a[0][-1] for a, st, _ in drawn), default=None)

  agg = aggregate(dreamer_curves)
  if agg is not None:
    grid, mean, std = agg
    if lo is not None:  # Dreamer only where PPO updates occurred
      keep = (grid >= lo) & (grid <= hi)
      grid, mean, std = grid[keep], mean[keep], std[keep]
    if len(grid):
      draw((grid, mean, std), 0, DREAMER_COLOR,
           f'Dreamer (n={len(dreamer_curves)} seeds)', lw=2.5)
  for i, (agg, start, _) in enumerate(drawn):
    label = 'Fine-tune PPO' if i == 0 else None  # one legend entry
    draw(agg, start, PPO_COLOR, label, lw=1.5)
  if lo is not None:
    ax.set_xlim(lo, hi)

  ax.set_xlabel('Dreamer env step (PPO branches shifted to their checkpoint)')
  ax.set_ylabel(f'episode score ({args.smooth}-ep mean, mean $\\pm$ '
                f'{args.band:g} std over seeds)')
  ax.set_title('Dreamer and PPO fine-tuning from each checkpoint')
  ax.grid(alpha=0.2)
  for side in ('top', 'right'):
    ax.spines[side].set_visible(False)
  ax.legend(frameon=False, loc='upper left', fontsize=8, ncol=2)
  fig.tight_layout()

  if args.out:
    fig.savefig(args.out, dpi=150)
    print('Saved', args.out)
  else:
    plt.show()


if __name__ == '__main__':
  main()
