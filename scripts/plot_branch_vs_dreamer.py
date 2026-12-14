"""Two plots of the branch arms against the Dreamer run (see ppo_finetune_checkpoints.py).

  python scripts/plot_branch_vs_dreamer.py SWEEP_DIR [--out branches]

Writes <out>_scores.png and <out>_difference.png.

  1. scores: the uninterrupted Dreamer run (no branching) over all of its
     environment steps, with every branch point on top: the evaluation score of
     each arm against total environment steps, with error bars of --band
     standard deviations. A branch point is drawn with its own marker and a
     dotted line at its checkpoint step.
  2. difference: each arm's evaluation score minus the original Dreamer run's
     score at the same total steps, for every branch point.

The Dreamer curve of plot 1 is SWEEP_DIR/seed<N>/dreamer/eval.jsonl if the run
evaluated (run.eval_every > 0), otherwise its training episode scores
(scores.jsonl) averaged in windows of --bin steps; the legend says which.

The Dreamer reference of plot 2 is the same original run, seed by seed: an arm
branched from seed N's Dreamer run is compared with seed N's curve,
interpolated at the arm's total steps. If that curve is the training episode
scores, it is a different measurement from the arms' evaluations (and noisier),
so use a wider --bin to smooth it. The error bars are the spread across seeds
(across replicates if there is only one seed).
"""

import argparse
import json
import pathlib
import sys
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from plot_branches import (
    ORDER, STYLE, aggregate, branch_points, grid_for, interp, load_runs)

MARKERS = ['o', 's', '^', 'D', 'v', 'P']


def read_rows(path, key):
  rows = [json.loads(x) for x in path.read_text().splitlines() if x]
  return [(r['step'], r[key]) for r in rows if key in r and 'step' in r]


def dreamer_curves(sweep, bin_steps):
  """The original Dreamer run of every seed: ({seed: (steps, scores)}, label)."""
  curves = {}
  label = None
  for logdir in sorted(sweep.glob('seed*/dreamer')):
    seed = int(logdir.parent.name[len('seed'):])
    evals = logdir / 'eval.jsonl'
    scores = logdir / 'scores.jsonl'
    if evals.exists() and read_rows(evals, 'eval/score'):
      rows, label = read_rows(evals, 'eval/score'), 'Dreamer (evaluation)'
    elif scores.exists():
      rows = read_rows(scores, 'episode/score')
      label = f'Dreamer (training episodes, {bin_steps:,.0f}-step windows)'
    else:
      continue
    if not rows:
      continue
    steps, vals = (np.array(x, float) for x in zip(*rows))
    if 'evaluation' not in label:  # Average episodes within windows.
      idx = (steps // bin_steps).astype(int)
      steps, vals = (
          np.array([x[idx == i].mean() for i in np.unique(idx)])
          for x in (steps, vals))
    curves[seed] = (steps, vals)
  return curves, label


def dreamer_mean(curves):
  """Mean and spread over seeds on the union of their steps."""
  grid = np.unique(np.concatenate([c[0] for c in curves.values()]))
  stack = np.array([
      np.interp(grid, s, v, left=np.nan, right=np.nan)
      for s, v in curves.values()])
  spread = np.nanstd(stack, 0) if len(curves) > 1 else 0 * grid
  return grid, np.nanmean(stack, 0), spread


def style_axes(ax):
  ax.grid(alpha=0.2)
  for side in ('top', 'right'):
    ax.spines[side].set_visible(False)


def main():
  ap = argparse.ArgumentParser(
      description=__doc__.split('\n')[0],
      formatter_class=argparse.RawDescriptionHelpFormatter,
      epilog=__doc__.split('\n', 2)[2])
  ap.add_argument('sweep_dir')
  ap.add_argument('--arms', nargs='+', choices=ORDER, default=None,
                  help='only these arms (default: all that were run)')
  ap.add_argument('--band', type=float, default=1.0,
                  help='error bar half-width in standard deviations (default 1)')
  ap.add_argument('--bin', type=float, default=5000,
                  help='window of the Dreamer training-score curve (steps)')
  ap.add_argument('--out', default='branches',
                  help='output prefix (default: branches)')
  ap.add_argument('--show', action='store_true', help='also show the plots')
  args = ap.parse_args()

  sweep = pathlib.Path(args.sweep_dir).expanduser()
  runs = load_runs(sweep)
  if args.arms:
    runs = [r for r in runs if r['arm'] in args.arms or r['arm'] == 'continue']
  if not runs:
    sys.exit(f'No finished branches with evaluations in {args.sweep_dir}')
  arms = [a for a in ORDER if any(r['arm'] == a for r in runs)]
  points = branch_points(runs)
  every = float(np.median([r['eval_every'] for r in runs]))
  seeds = sorted({r['trunk_seed'] for r in runs})
  note = f'{len(seeds)} seed(s); error bars: {args.band:g} std'

  # Plot 1: the Dreamer run, with the branch points on top.
  fig, ax = plt.subplots(figsize=(9, 5))
  curves, label = dreamer_curves(sweep, args.bin)
  if curves:
    x, mean, spread = dreamer_mean(curves)
    ax.plot(x, mean, color='k', lw=1.5, alpha=0.8, label=label)
    ax.fill_between(x, mean - args.band * spread, mean + args.band * spread,
                    color='k', alpha=0.1, linewidth=0)
  else:
    print('No seed*/dreamer/{eval,scores}.jsonl found: no Dreamer curve.',
          file=sys.stderr)
  for (rank, pruns), marker in zip(points.items(), MARKERS * 4):
    grid = grid_for(pruns, every)
    start = np.mean([r['checkpoint_step'] for r in pruns])
    ax.axvline(start, color='k', ls=':', lw=0.8, alpha=0.5)
    for arm in arms:
      by_seed = defaultdict(list)
      for r in pruns:
        if r['arm'] == arm:
          by_seed[r['trunk_seed']].append(interp(r, grid))
      if not by_seed:
        continue
      mean, spread, _ = aggregate(by_seed)
      label, color = STYLE[arm]
      ax.errorbar(
          start + grid, mean, yerr=args.band * spread, color=color,
          marker=marker, ms=4, lw=1.5, capsize=2, alpha=0.9,
          label=f'{label}, branch at {start:,.0f}')
  ax.set_xlabel('total env steps')
  ax.set_ylabel('score')
  ax.set_title(f'Dreamer and its branch points ({note})', fontsize=10)
  style_axes(ax)
  ax.legend(fontsize=7, frameon=False, loc='center left',
            bbox_to_anchor=(1.01, 0.5))
  fig.tight_layout()
  path = f'{args.out}_scores.png'
  fig.savefig(path, dpi=150)
  print('Saved', path)

  # Plot 2: each arm minus the original Dreamer run of the same seed.
  if not curves:
    print('Difference plot needs seed*/dreamer/{eval,scores}.jsonl.',
          file=sys.stderr)
  else:
    fig2, ax2 = plt.subplots(figsize=(9, 5))
    table = []
    for (rank, pruns), marker in zip(points.items(), MARKERS * 4):
      grid = grid_for(pruns, every)
      start = np.mean([r['checkpoint_step'] for r in pruns])
      for arm in arms:
        by_seed = defaultdict(list)
        for r in pruns:
          if r['arm'] == arm and r['trunk_seed'] in curves:
            steps, vals = curves[r['trunk_seed']]
            # Beyond the curve's last window the last value is held.
            ref = np.interp(start + grid, steps, vals)
            by_seed[r['trunk_seed']].append(interp(r, grid) - ref)
        if not by_seed:
          continue
        mean, spread, _ = aggregate(by_seed)
        label_, color = STYLE[arm]
        ax2.errorbar(
            start + grid, mean, yerr=args.band * spread, color=color,
            marker=marker, ms=4, lw=1.5, capsize=2, alpha=0.9,
            label=f'{label_}, branch at {start:,.0f}')
        table.append((start, arm, mean[-1], spread[-1]))
    ax2.axhline(0, color='k', lw=0.8, alpha=0.5)
    ax2.set_xlabel('total env steps')
    ax2.set_ylabel('score - original Dreamer run')
    ax2.set_title(f'Difference from the original Dreamer run ({note})',
                  fontsize=10)
    style_axes(ax2)
    ax2.legend(fontsize=7, frameon=False, loc='center left',
               bbox_to_anchor=(1.01, 0.5))
    fig2.tight_layout()
    path = f'{args.out}_difference.png'
    fig2.savefig(path, dpi=150)
    print('Saved', path)
    print(f'\n{"branch":>9} {"arm":<11} final difference (mean +- std)')
    for start, arm, m, sd in table:
      print(f'{start:>9,.0f} {arm:<11} {m:>7.2f} +- {sd:.2f}')

  if args.show:
    plt.show()


if __name__ == '__main__':
  main()
