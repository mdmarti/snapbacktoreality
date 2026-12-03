"""Plot the evaluation scores of the branch arms (see ppo_finetune_checkpoints.py).

  python scripts/plot_branches.py SWEEP_DIR [--out plot.png]

SWEEP_DIR is searched for finished branches, i.e. directories containing a
branch.json, such as SWEEP_DIR/seed<N>/branch/<checkpoint>/<arm>/rep<R>/. Every
branch has the evaluations (eval.jsonl) made with the one shared protocol:
mean score over complete episodes at the branch point (k = 0), every eval_every
steps after it, and at the end.

Aggregation: replicates of one arm are averaged first, then the band shows the
spread across seeds (or across replicates if there is only one seed).

  * One panel per branch point (same rank of checkpoint in every seed): score
    against total environment steps for each arm. The Dreamer run itself is
    the `continue` arm; `control` is the checkpoint's policy with no updates.
  * A last panel: gain over the checkpoint's score against steps after the
    branch, averaged over branch points. The checkpoint's score is the mean of
    all arms' evaluations at k = 0, which are the same policy, so it is a
    low-noise baseline.

A table of final scores and gains is printed.
"""

import argparse
import json
import pathlib
import sys
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

STYLE = {  # arm: (label, color)
    'continue': ('A: continue Dreamer (improve world model)', '#0072B2'),
    'control': ('C: no updates (checkpoint policy)', '#7f7f7f'),
    'ppo': ('B: PPO, critic frozen', '#E69F00'),
    'ppo_critic': ('E: PPO, critic trained', '#8B0000'),
}
ORDER = ['continue', 'control', 'ppo', 'ppo_critic']


def load_runs(sweep):
  """All finished branches with their evaluations."""
  runs = []
  for meta_file in sorted(sweep.rglob('branch.json')):
    meta = json.loads(meta_file.read_text())
    if meta.get('status') != 'done':
      print(f'skipping {meta_file.parent} ({meta.get("status")})',
            file=sys.stderr)
      continue
    eval_file = meta_file.parent / 'eval.jsonl'
    if not eval_file.exists():
      print(f'skipping {meta_file.parent}: no eval.jsonl', file=sys.stderr)
      continue
    rows = [json.loads(x) for x in eval_file.read_text().splitlines() if x]
    rows = [r for r in rows if 'eval/score' in r]
    if not rows:
      continue
    rows.sort(key=lambda r: r['step'])
    meta['k'] = np.array([r['step'] - meta['checkpoint_step'] for r in rows],
                         float)
    meta['score'] = np.array([r['eval/score'] for r in rows], float)
    runs.append(meta)
  return runs


def branch_points(runs):
  """Group runs into branch points: the rank of the checkpoint within its seed.

  Returns {rank: [runs]}, sorted by rank.
  """
  by_seed = defaultdict(set)
  for r in runs:
    by_seed[r['trunk_seed']].add((r['checkpoint_step'], r['checkpoint']))
  ranks = {
      seed: {ck: i for i, ck in enumerate(sorted(cks))}
      for seed, cks in by_seed.items()}
  points = defaultdict(list)
  for r in runs:
    rank = ranks[r['trunk_seed']][(r['checkpoint_step'], r['checkpoint'])]
    points[rank].append(r)
  return dict(sorted(points.items()))


def grid_for(runs, every):
  last = min(r['k'].max() for r in runs)
  grid = np.arange(0, last + 1e-9, every)
  if last - grid[-1] > 0.02 * every:
    grid = np.append(grid, last)
  return grid


def interp(run, grid):
  return np.interp(grid, run['k'], run['score'])


def aggregate(curves_by_seed):
  """curves_by_seed: {seed: [curve, ...]} -> mean, spread, {seed: mean curve}.

  Replicates of a seed are averaged first; the mean and spread are over the
  seeds. With a single seed the spread is across its replicates.
  """
  seed_means = {s: np.nanmean(c, 0) for s, c in curves_by_seed.items()}
  per_seed = np.array(list(seed_means.values()))
  if len(per_seed) > 1:
    return np.nanmean(per_seed, 0), np.nanstd(per_seed, 0), seed_means
  only = np.array(next(iter(curves_by_seed.values())))
  spread = np.nanstd(only, 0) if len(only) > 1 else 0 * only[0]
  return np.nanmean(only, 0), spread, seed_means


def draw(ax, x, mean, spread, color, band, label=None):
  ax.plot(x, mean, color=color, lw=2, marker='o', ms=3, label=label)
  ax.fill_between(x, mean - band * spread, mean + band * spread, color=color,
                  alpha=0.15, linewidth=0)


def sem(x):
  x = np.asarray(x, float)
  return x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float('nan')


def main():
  ap = argparse.ArgumentParser(
      description=__doc__.split('\n')[0],
      formatter_class=argparse.RawDescriptionHelpFormatter,
      epilog=__doc__.split('\n', 2)[2])
  ap.add_argument('sweep_dir')
  ap.add_argument('--arms', nargs='+', choices=ORDER, default=None,
                  help='only these arms (default: all that were run)')
  ap.add_argument('--band', type=float, default=1.0,
                  help='band half-width in standard deviations (default 1)')
  ap.add_argument('--columns', type=int, default=3,
                  help='panels per row (default 3)')
  ap.add_argument('--out', help='save to this file instead of showing')
  args = ap.parse_args()

  runs = load_runs(pathlib.Path(args.sweep_dir).expanduser())
  if args.arms:
    runs = [r for r in runs if r['arm'] in args.arms]
  if not runs:
    sys.exit(f'No finished branches with evaluations in {args.sweep_dir}')
  arms = [a for a in ORDER if any(r['arm'] == a for r in runs)]
  points = branch_points(runs)
  seeds = sorted({r['trunk_seed'] for r in runs})
  every = float(np.median([r['eval_every'] for r in runs]))

  panels = len(points) + 1
  cols = min(args.columns, panels)
  rows = -(-panels // cols)
  fig, axes = plt.subplots(
      rows, cols, figsize=(4.6 * cols, 3.6 * rows), squeeze=False)
  axes = axes.flatten()
  table = []
  gains = {a: defaultdict(list) for a in arms}  # arm -> seed -> [(grid, gain)]

  for ax, (rank, pruns) in zip(axes, points.items()):
    grid = grid_for(pruns, every)
    start = np.mean([r['checkpoint_step'] for r in pruns])
    # Baseline: all arms and replicates evaluate the same policy at k = 0.
    baseline = {}
    for seed in seeds:
      first = [r['score'][0] for r in pruns if r['trunk_seed'] == seed]
      if first:
        baseline[seed] = np.mean(first)
    for arm in arms:
      by_seed = defaultdict(list)
      for r in pruns:
        if r['arm'] == arm:
          by_seed[r['trunk_seed']].append(interp(r, grid))
      if not by_seed:
        continue
      label, color = STYLE[arm]
      mean, spread, seed_means = aggregate(by_seed)
      draw(ax, start + grid, mean, spread, color, args.band,
           label if rank == 0 else None)
      final = [m[-1] for m in seed_means.values()]
      final_gain = [m[-1] - baseline[s] for s, m in seed_means.items()]
      table.append((rank, start, arm, len(by_seed),
                    sum(len(c) for c in by_seed.values()),
                    np.mean(final), sem(final),
                    np.mean(final_gain), sem(final_gain)))
      for seed, m in seed_means.items():
        gains[arm][seed].append((grid, m - baseline[seed]))
    ax.set_title(f'branch at step {start:,.0f}', fontsize=10)
    ax.set_xlabel('total env steps')
    ax.set_ylabel('eval score')
    ax.grid(alpha=0.2)

  # Summary: gain over the checkpoint against steps after the branch.
  ax = axes[len(points)]
  kmax = max(g.max() for arm in gains.values() for v in arm.values()
             for g, _ in v)
  common = np.arange(0, kmax + 1e-9, every)
  if kmax - common[-1] > 0.02 * every:
    common = np.append(common, kmax)  # The longest branch's final evaluation.
  for arm in arms:
    per_seed = []
    for seed, items in gains[arm].items():
      # Branch points have different lengths; each contributes only where its
      # own evaluations reach.
      stack = np.array([
          np.interp(common, grid, gain, left=np.nan, right=np.nan)
          for grid, gain in items])
      per_seed.append(np.nanmean(stack, 0))
    per_seed = np.array(per_seed)
    mean = np.nanmean(per_seed, 0)
    spread = np.nanstd(per_seed, 0) if len(per_seed) > 1 else 0 * mean
    draw(ax, common, mean, spread, STYLE[arm][1], args.band)
  ax.axhline(0, color='k', lw=0.8, alpha=0.4)
  ax.set_title('gain over the checkpoint (all branch points)', fontsize=10)
  ax.set_xlabel('env steps after the branch point')
  ax.set_ylabel('eval score - checkpoint score')
  ax.grid(alpha=0.2)
  for ax in axes[len(points) + 1:]:
    ax.axis('off')

  for ax in axes[:len(points) + 1]:
    for side in ('top', 'right'):
      ax.spines[side].set_visible(False)
  handles, labels = axes[0].get_legend_handles_labels()
  fig.legend(handles, labels, loc='lower center', ncol=min(len(arms), 2),
             frameon=False, fontsize=9)
  fig.suptitle(
      f'{len(seeds)} seed(s); band: {args.band:g} std over seeds', fontsize=10)
  fig.tight_layout(rect=(0, 0.06, 1, 0.97))

  print(f'{"point":>5} {"start":>9} {"arm":<11} {"seeds":>5} {"runs":>4} '
        f'{"final":>14} {"gain":>14}   (mean +- s.e.m. over seeds)')
  for rank, start, arm, nseeds, nruns, f, fs, g, gs in table:
    print(f'{rank:>5} {start:>9,.0f} {arm:<11} {nseeds:>5} {nruns:>4} '
          f'{f:>7.2f} +-{fs:>5.2f} {g:>7.2f} +-{gs:>5.2f}')

  if args.out:
    fig.savefig(args.out, dpi=150)
    print('Saved', args.out)
  else:
    plt.show()


if __name__ == '__main__':
  main()
