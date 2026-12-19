"""Trained DreamerV3 -> policy/critic training in imagination -> PPO.

Starting from a trained Dreamer checkpoint, with the world model frozen
throughout, two arms (--arms, default imag_ppo):

imag_ppo, in two stages:

  1. imag  Continue training the policy and value head in imagination
           (dreamerv3/imag_finetune.py) until the real-environment evaluation
           score plateaus. No new environment experience is collected.
  2. ppo   Continue from that policy and value head with PPO on real rewards,
           training both (dreamerv3/ppo_finetune.py --ppo.critic True) until
           the evaluation score converges, i.e. stops improving.

ppo_only, for comparison: just stage 2, starting directly from the Dreamer
checkpoint (PPO on real rewards, policy and value head trained, until the
evaluation score converges), with exactly the same PPO settings and stopping
rule as stage 2 of imag_ppo.

Every stage stops with the same rule (embodied.run.Plateau): `patience`
consecutive evaluations that fail to beat the best moving average of the score
by more than `min_delta`. Evaluations use the shared protocol of
embodied/run/evaluator.py. Stage 1 evaluates every --imag_eval_every updates and
stage 2 every --eval_every env steps; both have caps (--imag_max_updates and
--ppo_max_steps or --ppo_max_iters), so neither runs forever.

  python scripts/imag_then_ppo.py --dreamer ~/logdir/seed0/dreamer \\
    --out ~/logdir/seed0/imag_ppo --platform cuda --ppo_flags "--run.envs 16"
  # PPO alone from the same checkpoint, as the baseline (add imag_ppo to run both)
  python scripts/imag_then_ppo.py ... --arms ppo_only

Results: <out>/imag/ and <out>/ppo/ (imag_ppo), <out>/ppo_only/, each with config.yaml, eval.jsonl (the
evaluations; x axis: updates in imag, env steps in ppo, which continue from the
checkpoint's step), metrics.jsonl and a run.log; each stage's stage.json says
why it stopped (and marks it finished). A finished stage is skipped when re-running.

Several branch points: --branch_steps S1 S2 ... runs the pipeline from the
checkpoints of the Dreamer run nearest to those steps, --replicates times each
(different seeds), --parallel at a time. Results then go to
<out>/<checkpoint name>/imag_ppo/rep<R>/{imag,ppo}/ and
<out>/<checkpoint name>/ppo_only/rep<R>/, and every imag_ppo/rep<R>/ has a
branch.json saying what it is. Checkpoints at exactly the wanted steps come
from training Dreamer with --run.ckpt_steps; --max_step_gap makes a missing one
an error. An unfinished stage of an earlier attempt is deleted and run again.

The two kinds of stage have opposite resource needs: imagination training is
GPU-bound, PPO on real rewards is bound by stepping the environments on the CPU
and leaves a GPU mostly idle. --stages runs only some of them (e.g. imag on a
GPU job, then ppo on a CPU-only job with the same --out; a finished stage is
skipped) and --ppo_platform sets the jax platform of the PPO stages separately:

  python scripts/imag_then_ppo.py ... --platform cuda --stages imag
  python scripts/imag_then_ppo.py ... --ppo_platform cpu --stages ppo \\
    --ppo_flags "--jax.compute_dtype float32"

--ckpt picks the Dreamer checkpoint (default: the latest). Extra flags for one
stage go in --imag_flags / --ppo_flags (quoted), e.g.
--imag_flags "--agent.opt.lr 4e-5" --ppo_flags "--agent.opt.warmup 0
--ppo.minibatch 1024". The model flags must match the Dreamer run, which they
do by default (its config.yaml is the base of both stages).
"""

import argparse
import concurrent.futures
import json
import os
import pathlib
import shlex
import shutil
import subprocess
import sys
import threading

root = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))


class StageFailed(Exception):
  pass


def run_stage(name, cmd, log, dry_run, echo=True):
  print(f'\n== {name} ==\n$ {shlex.join(cmd)}', flush=True)
  if dry_run:
    return
  env = dict(os.environ)
  env.setdefault('MUJOCO_GL', 'egl')  # DMC renders every step.
  env.setdefault('PYOPENGL_PLATFORM', 'egl')
  with open(log, 'w') as f:
    f.write('$ ' + shlex.join(cmd) + '\n')
    proc = subprocess.Popen(
        cmd, cwd=root, env=env, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
      f.write(line)
      if echo:
        sys.stdout.write(line)
    code = proc.wait()
  if code:
    raise StageFailed(f'{name} failed with exit code {code}; see {log}')


def main():
  ap = argparse.ArgumentParser(
      description=__doc__.split('\n')[0],
      formatter_class=argparse.RawDescriptionHelpFormatter,
      epilog=__doc__.split('\n', 2)[2])
  ap.add_argument('--dreamer', required=True, help='Dreamer run logdir')
  ap.add_argument('--out', required=True, help='output directory')
  ap.add_argument('--ckpt', default='', help='Dreamer checkpoint (default: latest)')
  ap.add_argument('--branch_steps', type=float, nargs='+', default=None,
                  help='run from the checkpoints nearest to these steps')
  ap.add_argument('--max_step_gap', type=float, default=None,
                  help='exit if a --branch_steps entry is farther than this '
                  'from its nearest checkpoint (default: no check)')
  ap.add_argument('--replicates', type=int, default=1,
                  help='with --branch_steps: runs per checkpoint, with '
                  'different seeds')
  ap.add_argument('--parallel', type=int, default=1,
                  help='with --branch_steps: pipelines run at the same time '
                  '(default 1); turns off JAX memory preallocation so they can '
                  'share a GPU')
  ap.add_argument('--seed', type=int, default=0,
                  help='seed of the run; with --branch_steps the seed of the '
                  'Dreamer run, from which each replicate derives its own')
  ap.add_argument('--platform', default=None, help='jax platform')
  ap.add_argument('--ppo_platform', default=None,
                  help='jax platform of the PPO stages (stage 2 and ppo_only); '
                  'default: --platform')
  ap.add_argument('--stages', nargs='+', choices=['imag', 'ppo'],
                  default=['imag', 'ppo'],
                  help='imag: the imagination stage; ppo: the PPO stages '
                  '(default: both)')
  ap.add_argument('--eval_episodes', type=int, default=20)
  ap.add_argument('--eval_envs', type=int, default=4)
  ap.add_argument('--eval_every', type=float, default=10000,
                  help='stage 2: env steps between evaluations')
  ap.add_argument('--imag_eval_every', type=int, default=2000,
                  help='stage 1: updates between evaluations')
  ap.add_argument('--imag_max_updates', type=int, default=200000)
  ap.add_argument('--imag_patience', type=int, default=5)
  ap.add_argument('--ppo_max_iters', type=int, default=None,
                  help='stage 2 cap in iterations (default 2000)')
  ap.add_argument('--ppo_max_steps', type=float, default=None,
                  help='stage 2 cap in env steps (instead of --ppo_max_iters; '
                  'an iteration is run.envs * batch_length steps)')
  ap.add_argument('--ppo_patience', type=int, default=5)
  ap.add_argument('--min_delta', type=float, default=0.0,
                  help='score improvement that counts, in both stages')
  ap.add_argument('--window', type=int, default=3,
                  help='evaluations averaged before comparing, in both stages')
  ap.add_argument('--imag_flags', default='', help='extra flags for stage 1')
  ap.add_argument('--ppo_flags', default='', help='extra flags for stage 2')
  ap.add_argument('--arms', nargs='+', default=['imag_ppo'],
                  choices=['imag_ppo', 'ppo_only'],
                  help='what to run (default: imag_ppo)')
  ap.add_argument('--keep_going', action='store_true',
                  help='with several runs: exit 0 even if some failed (they '
                  'are listed), unless all did. For a job that a following '
                  'job in a Slurm chain should not be cancelled by.')
  ap.add_argument('--dry_run', action='store_true')
  args = ap.parse_args()

  if args.ppo_max_iters is not None and args.ppo_max_steps:
    sys.exit('Pass --ppo_max_iters or --ppo_max_steps, not both.')
  if args.branch_steps and args.ckpt:
    sys.exit('Pass --ckpt or --branch_steps, not both.')
  if args.replicates > 1 and not args.branch_steps:
    sys.exit('--replicates needs --branch_steps.')

  dreamer = pathlib.Path(args.dreamer).expanduser().resolve()
  if dreamer.name == 'ckpt':
    dreamer = dreamer.parent
  out = pathlib.Path(args.out).expanduser().resolve()
  if not (dreamer / 'config.yaml').exists():
    sys.exit(f'No config.yaml in {dreamer}: pass the Dreamer run logdir.')
  run_imag = 'imag_ppo' in args.arms and 'imag' in args.stages
  run_ppo = 'ppo' in args.stages
  if run_imag and not (dreamer / 'replay').is_dir():
    sys.exit(f'Stage 1 needs the replay buffer {dreamer}/replay (missing).')
  if not args.dry_run:
    out.mkdir(parents=True, exist_ok=True)

  # The jobs: one per checkpoint and replicate (a single one without
  # --branch_steps, with the original output layout).
  if args.branch_steps:
    from ppo_finetune_checkpoints import (
        branch_seed, check_branch_points, list_checkpoints,
        select_branch_points)
    ckpts = list_checkpoints(dreamer)
    check_branch_points(ckpts, args.branch_steps, args.max_step_gap)
    points = select_branch_points(ckpts, args.branch_steps)
    jobs = []
    for step, path in points:
      for rep in range(args.replicates):
        base = out / path.name
        jobs.append(dict(
            name=f'{path.name}/rep{rep}', ckpt=path, ckpt_step=step,
            replicate=rep, seed=branch_seed(args.seed, rep),
            imag=base / 'imag_ppo' / f'rep{rep}' / 'imag',
            ppo=base / 'imag_ppo' / f'rep{rep}' / 'ppo',
            ppo_only=base / 'ppo_only' / f'rep{rep}',
            meta=base / 'imag_ppo' / f'rep{rep}' / 'branch.json'))
  else:
    jobs = [dict(
        name='', ckpt=pathlib.Path(args.ckpt) if args.ckpt else None,
        ckpt_step=None, replicate=0, seed=args.seed, imag=out / 'imag',
        ppo=out / 'ppo', ppo_only=out / 'ppo_only', meta=None)]
  echo = args.parallel <= 1
  py = sys.executable
  lock = threading.Lock()
  evalflags = [
      '--run.eval_episodes', str(args.eval_episodes),
      '--run.eval_envs', str(args.eval_envs)]

  def common(seed, platform):
    flags = ['--logger.outputs', 'jsonl', '--seed', str(seed)]
    if args.parallel > 1:  # Preallocation would let one run take the GPU.
      flags += ['--jax.prealloc', 'False']
    if platform:
      flags += ['--jax.platform', platform]
    return flags

  ppo_iters_cache = []
  iters_lock = threading.Lock()

  def ppo_iters():
    """Iterations of the PPO stages' cap."""
    if not args.ppo_max_steps:
      return args.ppo_max_iters or 2000
    with iters_lock:  # Computed once, by whichever thread comes first.
      if not ppo_iters_cache:
        from dreamerv3 import ppo_finetune  # Heavy import, only if needed.
        probe = ppo_finetune.parse_config([
            '--base', str(dreamer / 'config.yaml'), '--ckpt', str(dreamer),
            '--logdir', str(out / 'probe'), *shlex.split(args.ppo_flags)])
        per_iter = probe.run.envs * probe.batch_length
        ppo_iters_cache.append(max(1, round(args.ppo_max_steps / per_iter)))
        print(f'PPO cap: {int(args.ppo_max_steps):,} steps = '
              f'{ppo_iters_cache[0]} iterations of {per_iter} steps')
      return ppo_iters_cache[0]

  def ppo_command(job, ckpt, logdir):
    # Identical for both arms: only the starting checkpoint differs.
    return [
        py, str(root / 'dreamerv3' / 'ppo_finetune.py'),
        '--base', str(dreamer / 'config.yaml'), '--ckpt', str(ckpt),
        '--logdir', str(logdir), '--ppo.critic', 'True',
        '--ppo.iters', str(ppo_iters()),
        '--ppo.patience', str(args.ppo_patience),
        '--ppo.min_delta', str(args.min_delta),
        '--ppo.window', str(args.window),
        '--run.eval_every', str(int(args.eval_every)), *evalflags,
        *common(job['seed'], args.ppo_platform or args.platform),
        *shlex.split(args.ppo_flags)]

  def imag_command(job):
    return [
        py, str(root / 'dreamerv3' / 'imag_finetune.py'),
        '--dreamer', str(dreamer), '--logdir', str(job['imag']),
        '--imag.max_updates', str(args.imag_max_updates),
        '--imag.eval_every', str(args.imag_eval_every),
        '--imag.patience', str(args.imag_patience),
        '--imag.min_delta', str(args.min_delta),
        '--imag.window', str(args.window),
        # Only switches evaluation on; stage 1 times it in updates.
        '--run.eval_every', '1', *evalflags,
        *common(job['seed'], args.platform),
        *(['--ckpt', str(job['ckpt'])] if job['ckpt'] else []),
        *shlex.split(args.imag_flags)]

  def stage(label, name, cmd, logdir):
    """Runs one stage unless it finished before (its stage.json exists)."""
    marker = logdir / 'stage.json'
    tag = f'{label}: ' if label else ''
    if marker.exists():
      print(f'{tag}{name} finished already ({marker}), skipping', flush=True)
      return
    if logdir.exists() and not args.dry_run:
      if not (logdir / 'run.log').exists():
        raise StageFailed(
            f'{logdir} exists but {name} did not finish, and it is not from '
            'this script (no run.log); delete it to rerun.')
      print(f'{tag}removing the unfinished attempt in {logdir}', flush=True)
      shutil.rmtree(logdir)
    if not args.dry_run:
      logdir.mkdir(parents=True)
    run_stage(f'{tag}{name}', cmd, logdir / 'run.log', args.dry_run, echo)
    if not echo and not args.dry_run:
      print(f'{tag}{name} finished', flush=True)

  def write_meta(job):
    """branch.json of an imag_ppo run: what it is and how its stages ended."""
    if not job['meta'] or args.dry_run or 'imag_ppo' not in args.arms:
      return
    stages = {}
    for key in ('imag', 'ppo'):
      marker = job[key] / 'stage.json'
      if marker.exists():
        stages[key] = json.loads(marker.read_text())
    if not stages:
      return
    job['meta'].write_text(json.dumps(dict(
        arm='imag_ppo', checkpoint=job['ckpt'].name,
        checkpoint_step=job['ckpt_step'], replicate=job['replicate'],
        seed=job['seed'], trunk_seed=args.seed,
        status='done' if len(stages) == 2 else 'partial',
        stages=stages), indent=2))

  def run_job(job):
    label = job['name']
    try:
      if 'imag_ppo' in args.arms:
        if run_imag:
          stage(label, 'stage 1: imagination', imag_command(job), job['imag'])
        if run_ppo:
          if not (job['imag'] / 'stage.json').exists() and not args.dry_run:
            raise StageFailed(
                f'stage 2 needs the finished imagination stage {job["imag"]} '
                '(no stage.json): run --stages imag first, with the same --out.')
          stage(label, 'stage 2: PPO',
                ppo_command(job, job['imag'], job['ppo']), job['ppo'])
      if 'ppo_only' in args.arms and run_ppo:
        start = job['ckpt'] or dreamer
        stage(label, 'PPO only', ppo_command(job, start, job['ppo_only']),
              job['ppo_only'])
      return None
    except StageFailed as e:
      with lock:
        print(f'FAILED {label}: {e}', flush=True)
      return f'{label or "run"}: {e}'
    finally:
      write_meta(job)

  failures = []
  with concurrent.futures.ThreadPoolExecutor(max(1, args.parallel)) as pool:
    for result in pool.map(run_job, jobs):
      if result:
        failures.append(result)

  if not args.dry_run:
    print('\nDone.')
    for job in jobs:
      for name, key in [('Stage 1', 'imag'), ('Stage 2', 'ppo'),
                        ('PPO only', 'ppo_only')]:
        marker = job[key] / 'stage.json'
        if marker.exists():
          reason = json.loads(marker.read_text())['reason']
          print(f'{job["name"] + ": " if job["name"] else ""}{name}:', reason)
  if failures:
    message = 'Failed:\n  ' + '\n  '.join(failures)
    if args.keep_going and len(failures) < len(jobs):
      print(f'\n{message}\n({len(jobs) - len(failures)} of {len(jobs)} '
            'runs succeeded: exiting normally because of --keep_going)')
    else:
      sys.exit(message)


if __name__ == '__main__':
  main()
