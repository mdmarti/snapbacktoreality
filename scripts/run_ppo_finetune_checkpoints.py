"""Run the DreamerV3 -> branched comparison arms experiment from the command line.

The same task as ppo_finetune_checkpoints.sh, without Slurm or containers:

  python scripts/run_ppo_finetune_checkpoints.py --seeds 5 --out runs/sweep

For each seed, one after another (seeds 0 .. N-1):
  1. Train DreamerV3 into <out>/seed<seed>/dreamer (skipped when
     --dreamer_dir is given). The run resumes if that directory already holds a
     checkpoint, so it is safe to re-run after an interruption.
  2. Branch the Dreamer checkpoints into arms (scripts/ppo_finetune_checkpoints.py):
     A continue Dreamer, C no updates (control), E PPO with the critic trained
     (B, PPO with a frozen critic, is optional). Every arm runs from its
     checkpoint to dreamer_steps, --replicates times, and all are evaluated
     with the same protocol. Results go to
     <out>/seed<seed>/branch/<checkpoint name>/<arm>/rep<R>/. Finished
     branches are skipped on a re-run.

Plot the result with: python scripts/plot_branches.py <out>

Examples:
  # quick smoke test of both stages
  python scripts/run_ppo_finetune_checkpoints.py --seeds 1 --extra_configs debug \\
      --platform cpu --dreamer_steps 2000 --num_ckpts 3 --ppo_envs 4

  # DMC proprio, 10 evenly spaced checkpoints, 3 seeds
  python scripts/run_ppo_finetune_checkpoints.py --seeds 3 --configs dmc_proprio \\
      --extra_configs size12m --dreamer_steps 3.5e5 --num_ckpts 10

  # reuse already trained Dreamer runs (one per seed), branch from three
  # checkpoints with 3 replicates per arm
  python scripts/run_ppo_finetune_checkpoints.py --seeds 5 \\
      --dreamer_dir '/path/to/runs/seed{seed}/dreamer' --dreamer_steps 3.5e5 \\
      --branch_steps 0 150000 300000 --replicates 3 \\
      --ppo_flags "--agent.opt.warmup 0"

Run it inside the Python environment that has the repo's requirements installed.
"""

import argparse
import os
import pathlib
import shlex
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def parse_args():
  p = argparse.ArgumentParser(
      description=__doc__.split('\n')[0],
      formatter_class=argparse.RawDescriptionHelpFormatter,
      epilog=__doc__.split('\n', 2)[2])
  p.add_argument('--seeds', type=int, default=5,
                 help='number of seeds, run one after another (default 5)')
  p.add_argument('--first_seed', type=int, default=0,
                 help='first seed; runs first_seed .. first_seed+seeds-1')
  p.add_argument('--out', default='ppo_ckpt_sweep',
                 help='output directory (default ./ppo_ckpt_sweep)')
  p.add_argument('--dreamer_dir', default='',
                 help='trained Dreamer run to use, skipping stage 1; may '
                 'contain {seed}, replaced by the seed')
  p.add_argument('--platform', default='cuda', help='jax platform: cuda or cpu')
  p.add_argument('--configs', default='crafter',
                 help='config blocks for stage 1 (default crafter)')
  p.add_argument('--extra_configs', default='',
                 help='extra config blocks after --configs, e.g. size12m or '
                 'debug')
  p.add_argument('--dreamer_steps', default='3.5e5',
                 help='env steps for stage 1, and the total every PPO '
                 'fine-tune finishes at (default 3.5e5). When reusing '
                 '--dreamer_dir, set it to that run\'s steps.')
  p.add_argument('--num_ckpts', type=int, default=10,
                 help='number of stage 1 checkpoints after step 0 (default '
                 '10), saved evenly by env step, one every dreamer_steps / '
                 'num_ckpts. The step-0 checkpoint is kept too, so PPO also '
                 'starts from the initial model. Each includes the replay '
                 'buffer, so they are large. The last is at the end of the '
                 'run and gets no PPO.')
  p.add_argument('--ppo_envs', type=int, default=16,
                 help='parallel PPO envs, a multiple of the batch size')
  p.add_argument('--arms', nargs='+', default=['continue', 'control', 'ppo_critic'],
                 choices=['continue', 'control', 'ppo', 'ppo_critic'],
                 help='arms to run (default: continue control ppo_critic)')
  p.add_argument('--replicates', type=int, default=1,
                 help='runs per arm and checkpoint, with different seeds')
  p.add_argument('--branch_steps', type=float, nargs='+', default=None,
                 help='branch only from the checkpoints nearest to these '
                 'steps (default: every checkpoint). The continue arm trains '
                 'Dreamer for dreamer_steps - s steps, so branching from '
                 'every checkpoint is expensive.')
  p.add_argument('--max_branch_steps', type=float, default=None,
                 help='cap on the steps of one branch')
  p.add_argument('--eval_every', type=int, default=10000,
                 help='steps between evaluations of every arm (default 10000)')
  p.add_argument('--eval_episodes', type=int, default=20,
                 help='episodes per evaluation (default 20)')
  p.add_argument('--eval_envs', type=int, default=4,
                 help='parallel evaluation envs (default 4)')
  p.add_argument('--ppo_flags', default='',
                 help='extra flags for the PPO arms, e.g. "--agent.opt.lr 1e-4 '
                 '--agent.opt.warmup 0 --ppo.epochs 8"')
  p.add_argument('--dreamer_flags', default='',
                 help='extra flags for the continue arm only')
  p.add_argument('--verbose', action='store_true',
                 help='print the output of every branch (always in run.log)')
  p.add_argument('--dry_run', action='store_true',
                 help='print the commands without running them')
  return p.parse_args()


def run(cmd, env, dry):
  print('$', shlex.join(cmd), flush=True)
  if dry:
    return 0
  return subprocess.call(cmd, cwd=ROOT, env=env)


def run_seed(args, seed, env):
  out = pathlib.Path(args.out).expanduser().resolve() / f'seed{seed}'
  print(f'\n##### Seed {seed}: {out}', flush=True)
  if not args.dry_run:
    out.mkdir(parents=True, exist_ok=True)

  if args.dreamer_dir:
    dreamer = str(pathlib.Path(
        args.dreamer_dir.replace('{seed}', str(seed))).expanduser().resolve())
    print(f'Using trained Dreamer run, skipping stage 1: {dreamer}')
  else:
    dreamer = str(out / 'dreamer')
    print(f'=== Stage 1: DreamerV3 ({args.configs} {args.extra_configs}, '
          f'{args.dreamer_steps} steps) ===', flush=True)
    cmd = [
        sys.executable, str(ROOT / 'dreamerv3' / 'main.py'),
        '--configs', *args.configs.split(), *args.extra_configs.split(),
        '--jax.platform', args.platform,
        '--batch_size', '16',
        '--batch_length', '64',
        '--seed', str(seed),
        '--logdir', dreamer,
        '--run.steps', str(args.dreamer_steps),
        '--run.num_ckpts', str(args.num_ckpts),
        '--run.keep_ckpts', str(args.num_ckpts + 1),  # also keep step 0
        '--logger.outputs', 'jsonl',
        # Same evaluation protocol as the stage 2 arms (dreamer/eval.jsonl).
        '--run.eval_every', str(args.eval_every),
        '--run.eval_episodes', str(args.eval_episodes),
        '--run.eval_envs', str(args.eval_envs),
    ]
    if run(cmd, env, args.dry_run):
      return False

  print(f'=== Stage 2: branch each checkpoint of {dreamer} into arms: '
        f'{" ".join(args.arms)} ===', flush=True)
  cmd = [
      sys.executable, str(ROOT / 'scripts' / 'ppo_finetune_checkpoints.py'),
      '--dreamer', dreamer,
      '--out', str(out / 'branch'),
      '--seed', str(seed),
      '--platform', args.platform,
      '--total_steps', str(args.dreamer_steps),
      '--arms', *args.arms,
      '--replicates', str(args.replicates),
      *(['--branch_steps', *map(str, args.branch_steps)]
        if args.branch_steps else []),
      *(['--max_branch_steps', str(args.max_branch_steps)]
        if args.max_branch_steps else []),
      '--eval_every', str(args.eval_every),
      '--eval_episodes', str(args.eval_episodes),
      '--eval_envs', str(args.eval_envs),
      *(['--dreamer_flags', args.dreamer_flags] if args.dreamer_flags else []),
      *(['--verbose'] if args.verbose else []),
      '--run.envs', str(args.ppo_envs),
      '--run.debug', 'False',
      *shlex.split(args.ppo_flags),
  ]
  if args.dry_run:
    cmd.append('--dry_run')
  return run(cmd, env, False) == 0


def main():
  args = parse_args()
  if args.num_ckpts < 1:
    sys.exit('--num_ckpts must be a positive integer')
  env = dict(os.environ)
  # DMC renders every step and needs a headless OpenGL backend.
  env.setdefault('MUJOCO_GL', 'egl')
  env.setdefault('PYOPENGL_PLATFORM', 'egl')

  seeds = range(args.first_seed, args.first_seed + args.seeds)
  failed = [s for s in seeds if not run_seed(args, s, env)]
  print()
  if failed:
    print(f'Seeds that failed: {failed}')
    sys.exit(1)
  print(f'Done: {len(seeds)} seed(s) in {args.out}')


if __name__ == '__main__':
  main()
