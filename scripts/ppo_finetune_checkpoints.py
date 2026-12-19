"""Branch every checkpoint of a DreamerV3 run into comparison arms.

Tests whether training with experience from the real environment on top of an
imperfect world model can match what improving the world model gives. Each
selected Dreamer checkpoint (step s) is branched into arms that all run for the
steps the Dreamer run had left, total - s, so every arm ends at the same total
number of environment steps:

  continue     A: keep training Dreamer (world model and actor-critic, with the
               replay buffer as it was at the checkpoint) - improving the model
  control      C: the checkpoint's own policy acting for the same steps with no
               updates at all - shows what "nothing happens" looks like
  ppo_critic   E: PPO on real rewards with the world model frozen, training the
               policy and the value head
  ppo          B: as ppo_critic but with the value head frozen (not a default)

With --until_plateau (PPO arms only) a branch does not end at the Dreamer run's
total but when its evaluation score stops improving (--patience, --window and
--min_delta, see embodied.run.Plateau), or after --max_branch_steps (required,
the cap). The branch's branch.json then records why it stopped.

Every arm is run `--replicates` times with different random seeds, and every arm
is evaluated with the same protocol (embodied/run/evaluator.py): at the branch
point, every --eval_every steps, and at the end, on --eval_episodes complete
episodes in separate environments.

  python scripts/ppo_finetune_checkpoints.py \\
    --dreamer ~/logdir/seed0/dreamer --out ~/logdir/seed0/branch \\
    --seed 0 --replicates 3 --branch_steps 0 100000 200000 \\
    --eval_every 10000 --eval_episodes 20 --platform cuda --run.envs 16

--dreamer is the Dreamer run's logdir: ckpt/ and config.yaml are needed, and for
the `continue` arm also replay/. Results of one branch go to
<out>/<checkpoint name>/<arm>/rep<R>/ (branch.json with what it is, eval.jsonl
with its evaluations, config.yaml, metrics.jsonl, scores.jsonl, run.log).
Branches that finished are skipped when re-running, so an interrupted sweep
resumes; an unfinished branch is run again from scratch.

Flags not recognized here go to the PPO arms (e.g. --run.envs 16 --agent.opt.lr
1e-4 --ppo.epochs 8), which see the model settings of the Dreamer run's
config.yaml. Use --dreamer_flags for flags of the `continue` arm only.
"""

import argparse
import concurrent.futures
import json
import os
import pathlib
import pickle
import shlex
import shutil
import subprocess
import sys
import threading
import time

root = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))

ARMS = {
    'continue': 'A: continue Dreamer',
    'control': 'C: no updates',
    'ppo': 'B: PPO, frozen critic',
    'ppo_critic': 'E: PPO, critic trained',
}
DEFAULT_ARMS = ('continue', 'control', 'ppo_critic')
ARM_FLAGS = {  # Extra flags of the PPO arms.
    'control': ['--ppo.learn', 'False'],
    'ppo': [],
    'ppo_critic': ['--ppo.critic', 'True'],
}


def checkpoint_step(path):
  """Env step of a checkpoint.

  Dreamer saves the step counter inside the checkpoint (`step.pkl`) and names
  the folder by timestamp; a `-<step>` suffix is used if present.
  """
  if '-' in path.name:
    try:
      return int(path.name.rsplit('-', 1)[1])
    except ValueError:
      pass
  return int(pickle.loads((path / 'step.pkl').read_bytes()))


def list_checkpoints(directory):
  """Completed checkpoints as (step, path), sorted by step."""
  directory = pathlib.Path(directory)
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


def logged_total_steps(logdir):
  """Largest step in the Dreamer run's scores.jsonl / metrics.jsonl, or 0."""
  best = 0
  for name in ('scores.jsonl', 'metrics.jsonl'):
    path = logdir / name
    if not path.exists():
      continue
    for line in path.read_text().splitlines():
      if line.strip():
        try:
          best = max(best, int(json.loads(line).get('step', 0)))
        except ValueError:
          pass
    if best:
      return best
  return best


def select_branch_points(ckpts, steps):
  """Checkpoints nearest to each requested step (all of them if none)."""
  if not steps:
    return ckpts
  chosen = {}
  for want in steps:
    best = min(ckpts, key=lambda c: abs(c[0] - want))
    chosen[best[1].name] = best
  return sorted(chosen.values(), key=lambda c: (c[0], c[1].name))


def check_branch_points(ckpts, steps, max_gap=None):
  """Prints which checkpoint each requested step maps to; exits if too far.

  A step far from every checkpoint usually means the Dreamer run did not save
  checkpoints where the sweep expects them (see run.ckpt_steps).
  """
  for want in steps or []:
    got = min(ckpts, key=lambda c: abs(c[0] - want))[0]
    print(f'branch step {want:,.0f} -> checkpoint at step {got:,}')
    if max_gap is not None and abs(got - want) > max_gap:
      sys.exit(f'The nearest checkpoint to step {want:,.0f} is at {got:,}, '
               f'more than --max_step_gap {max_gap:,.0f} away. Checkpoints '
               f'exist at: {[c[0] for c in ckpts]}')


def branch_seed(trunk_seed, replicate):
  return trunk_seed + 1000 * (replicate + 1)


def link_or_copy(src, dst):
  """Hard link when possible (instant, no extra space), else copy."""
  try:
    os.link(src, dst)
  except OSError:
    shutil.copy2(src, dst)


def prepare_continuation(trunk, ckpt, branch):
  """Makes `branch` look like the Dreamer run did at checkpoint `ckpt`.

  Dreamer resumes from <logdir>/ckpt/latest and reloads its replay buffer from
  <logdir>/replay (the checkpoint itself only holds parameters, optimizer state
  and the step counter). The trunk's replay directory keeps growing, so only
  the chunks that existed when the checkpoint was written are linked: chunk
  file names start with their creation timestamp, the same format as the
  checkpoint folder name. Files are never modified after they are written, so
  hard links are safe.
  """
  replay = trunk / 'replay'
  if not replay.is_dir():
    raise FileNotFoundError(
        f'The continue arm needs the Dreamer replay buffer, but {replay} does '
        'not exist.')
  (branch / 'ckpt').mkdir(parents=True)
  shutil.copytree(
      ckpt, branch / 'ckpt' / ckpt.name, copy_function=link_or_copy)
  (branch / 'ckpt' / 'latest').write_text(ckpt.name)
  stamp = ckpt.name.split('-')[0]
  (branch / 'replay').mkdir()
  count = 0
  for chunk in replay.glob('*.npz'):
    if chunk.name.split('-')[0] <= stamp:
      link_or_copy(chunk, branch / 'replay' / chunk.name)
      count += 1
  return count


def run_command(cmd, log, verbose):
  """Runs cmd, writing its output to `log` (and the terminal if verbose)."""
  env = dict(os.environ)
  # DMC renders every step and needs a headless OpenGL backend.
  env.setdefault('MUJOCO_GL', 'egl')
  env.setdefault('PYOPENGL_PLATFORM', 'egl')
  with open(log, 'w') as f:
    f.write('$ ' + shlex.join(cmd) + '\n')
    proc = subprocess.Popen(
        cmd, cwd=root, env=env, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
      f.write(line)
      if verbose:
        sys.stdout.write(line)
    return proc.wait()


def tail(path, lines=15):
  try:
    return ''.join(path.read_text().splitlines(keepends=True)[-lines:])
  except OSError:
    return ''


def main():
  ap = argparse.ArgumentParser(
      description=__doc__.split('\n')[0],
      formatter_class=argparse.RawDescriptionHelpFormatter,
      epilog=__doc__.split('\n', 2)[2])
  ap.add_argument('--dreamer', required=True, help='Dreamer run logdir')
  ap.add_argument('--out', required=True, help='Output directory')
  ap.add_argument('--seed', type=int, default=0,
                  help='seed of the Dreamer run; branch seeds derive from it')
  ap.add_argument('--arms', nargs='+', default=list(DEFAULT_ARMS),
                  choices=list(ARMS), help='arms to run (default: %(default)s)')
  ap.add_argument('--replicates', type=int, default=1,
                  help='runs per arm and checkpoint, with different seeds')
  ap.add_argument('--branch_steps', type=float, nargs='+', default=None,
                  help='branch from the checkpoints nearest to these steps '
                  '(default: every checkpoint)')
  ap.add_argument('--total_steps', type=float, default=None,
                  help='Total env steps of the Dreamer run; every arm ends '
                  'here. Default: the last step the run logged.')
  ap.add_argument('--max_branch_steps', type=float, default=None,
                  help='cap on the steps of one branch (after its checkpoint)')
  ap.add_argument('--max_step_gap', type=float, default=None,
                  help='exit if a --branch_steps entry is farther than this '
                  'from its nearest checkpoint (default: no check)')
  ap.add_argument('--until_plateau', action='store_true',
                  help='PPO arms: train until the evaluation score plateaus '
                  'instead of to --total_steps; --max_branch_steps is the cap')
  ap.add_argument('--patience', type=int, default=5,
                  help='--until_plateau: evaluations without improvement '
                  'before stopping (default 5)')
  ap.add_argument('--min_delta', type=float, default=0.0,
                  help='--until_plateau: improvement that counts (default 0)')
  ap.add_argument('--window', type=int, default=3,
                  help='--until_plateau: evaluations averaged before '
                  'comparing (default 3)')
  ap.add_argument('--eval_every', type=float, default=10000,
                  help='steps between evaluations (default 10000)')
  ap.add_argument('--eval_episodes', type=int, default=20,
                  help='episodes per evaluation (default 20)')
  ap.add_argument('--eval_envs', type=int, default=4,
                  help='parallel evaluation envs (default 4)')
  ap.add_argument('--parallel', type=int, default=1,
                  help='branches to run at the same time on the device '
                  '(default 1); raises GPU utilisation, and turns off JAX '
                  'memory preallocation so the runs can share the GPU')
  ap.add_argument('--platform', default=None, help='jax platform for all arms')
  ap.add_argument('--dreamer_flags', default='',
                  help='extra flags for the continue arm only')
  ap.add_argument('--keep_checkpoints', action='store_true',
                  help='keep the PPO arms\' final checkpoints (large)')
  ap.add_argument('--verbose', action='store_true',
                  help='also print each branch\'s output (always in run.log)')
  ap.add_argument('--dry_run', action='store_true',
                  help='print the commands without running them')
  args, ppo_flags = ap.parse_known_args()

  dreamer = pathlib.Path(args.dreamer).expanduser().resolve()
  if dreamer.name == 'ckpt':
    dreamer = dreamer.parent
  out = pathlib.Path(args.out).expanduser().resolve()
  config_file = dreamer / 'config.yaml'
  if not config_file.exists():
    sys.exit(f'No config.yaml in {dreamer}: pass the Dreamer run logdir.')
  if 'continue' in args.arms and not (dreamer / 'replay').is_dir():
    sys.exit(
        f'The continue arm needs the Dreamer replay buffer {dreamer}/replay, '
        'which is missing. Copy it over, or drop that arm with --arms.')

  if args.until_plateau:
    if set(args.arms) - {'ppo', 'ppo_critic'}:
      sys.exit('--until_plateau only applies to the PPO arms (ppo, ppo_critic); '
               f'got --arms {" ".join(args.arms)}')
    if not args.max_branch_steps:
      sys.exit('--until_plateau needs --max_branch_steps, the cap on the '
               'steps of one branch')

  ckpts = list_checkpoints(dreamer)
  check_branch_points(ckpts, args.branch_steps, args.max_step_gap)
  points = select_branch_points(ckpts, args.branch_steps)
  if args.until_plateau:
    total = None  # Branches end by plateau (or at the cap), not at a total.
  else:
    total = int(args.total_steps) if args.total_steps else max(
        logged_total_steps(dreamer), ckpts[-1][0])
    points = [(s, p) for s, p in points if total - s > 0]
  eval_every = int(args.eval_every)

  # Heavy imports only now, so --help is quick. Used to size the PPO runs.
  from dreamerv3 import ppo_finetune

  common = ['--logger.outputs', 'jsonl']
  if args.parallel > 1:  # Preallocation would let one run take the GPU.
    common += ['--jax.prealloc', 'False']
  if args.platform:
    common += ['--jax.platform', args.platform]
  evalflags = [
      '--run.eval_every', str(eval_every),
      '--run.eval_episodes', str(args.eval_episodes),
      '--run.eval_envs', str(args.eval_envs)]
  ppo_flags = [
      *common, '--ppo.checkpoints', str(bool(args.keep_checkpoints)),
      *evalflags, *ppo_flags]

  print(f'Dreamer run: {dreamer}')
  ending = (f'until plateau (patience {args.patience}, window {args.window}, '
            f'cap {int(args.max_branch_steps):,} steps)' if args.until_plateau
            else f'total steps: {total}')
  print(f'{len(points)} branch points x {len(args.arms)} arms x '
        f'{args.replicates} replicates, {ending}')
  # The size of a PPO iteration and its updates do not depend on the
  # checkpoint, so the config is read once (--ckpt only has to be non-empty).
  probe = ppo_finetune.parse_config([
      '--base', str(config_file), '--ckpt', str(ckpts[0][1]),
      '--logdir', str(out / 'probe'), *ppo_flags])
  per_iter = probe.run.envs * probe.batch_length
  updates_per_iter = probe.ppo.epochs * ppo_finetune.updates_per_epoch(probe)
  warmup = probe.agent.opt.warmup
  jobs = []
  for step, path in points:
    if args.until_plateau:
      budget = int(args.max_branch_steps)  # The cap.
    else:
      budget = total - step
      if args.max_branch_steps:
        budget = min(budget, int(args.max_branch_steps))
    iters = max(1, round(budget / per_iter))
    for rep in range(args.replicates):
      for arm in args.arms:
        jobs.append(dict(
            arm=arm, ckpt=path, ckpt_name=path.name, ckpt_step=step,
            budget=budget, iters=iters, updates=iters * updates_per_iter,
            replicate=rep, seed=branch_seed(args.seed, rep)))
  fewest = min((j['updates'] for j in jobs if j['arm'] != 'continue'),
               default=None)
  if fewest is not None and warmup > fewest:
    print(f'WARNING: agent.opt.warmup is {warmup} updates but the '
          f'shortest PPO branch makes only {fewest}: the learning rate stays '
          'in its warmup ramp and PPO barely moves. Consider '
          '--agent.opt.warmup 0 (and a suitable --agent.opt.lr).')

  failed = []
  lock = threading.Lock()

  def run_job(n, job):
    arm = job['arm']
    branch = out / job['ckpt_name'] / arm / f"rep{job['replicate']}"
    name = f"{job['ckpt_name']}/{arm}/rep{job['replicate']}"
    meta_file = branch / 'branch.json'
    if meta_file.exists() and json.loads(
        meta_file.read_text()).get('status') == 'done':
      print(f'[{n}/{len(jobs)}] {name}: done already, skipping')
      return

    steps_goal = job['ckpt_step'] + job['budget']
    if arm == 'continue':
      cmd = [
          sys.executable, str(root / 'dreamerv3' / 'main.py'),
          '--base', str(config_file), '--logdir', str(branch),
          '--seed', str(job['seed']), '--run.steps', str(steps_goal),
          '--run.num_ckpts', '0', '--run.save_every', '0',
          *common, *evalflags, *shlex.split(args.dreamer_flags)]
    else:
      cmd = [
          sys.executable, str(root / 'dreamerv3' / 'ppo_finetune.py'),
          '--base', str(config_file), '--ckpt', str(job['ckpt']),
          '--logdir', str(branch), '--seed', str(job['seed']),
          '--ppo.iters', str(job['iters']),
          *(['--ppo.patience', str(args.patience),
             '--ppo.min_delta', str(args.min_delta),
             '--ppo.window', str(args.window)] if args.until_plateau else []),
          *ARM_FLAGS[arm], *ppo_flags]
    print(f'[{n}/{len(jobs)}] {name}: step {job["ckpt_step"]} -> '
          f'{steps_goal}' + (' (cap, until plateau)' if args.until_plateau
                            else ''), flush=True)
    if args.dry_run:
      print('  $', shlex.join(cmd))
      return

    if branch.exists():  # An earlier, unfinished attempt.
      assert meta_file.exists(), f'Refusing to delete foreign directory {branch}'
      shutil.rmtree(branch)
    branch.mkdir(parents=True)
    meta = dict(
        arm=arm, description=ARMS[arm], checkpoint=job['ckpt_name'],
        checkpoint_step=job['ckpt_step'], total_steps=steps_goal,
        budget=job['budget'], replicate=job['replicate'], seed=job['seed'],
        trunk_seed=args.seed, until_plateau=args.until_plateau,
        eval_every=eval_every,
        eval_episodes=args.eval_episodes, eval_envs=args.eval_envs,
        status='running', command=cmd)
    meta_file.write_text(json.dumps(meta, indent=2))

    start = time.time()
    if arm == 'continue':
      count = prepare_continuation(dreamer, job['ckpt'], branch)
      print(f'  linked {count} replay chunks', flush=True)
    code = run_command(cmd, branch / 'run.log', args.verbose)
    meta['seconds'] = round(time.time() - start)
    if code == 0:
      meta['status'] = 'done'
      stage_file = branch / 'stage.json'  # Written by ppo_finetune.
      if args.until_plateau and stage_file.exists():
        meta['stopped'] = json.loads(stage_file.read_text())
        print(f'  {name}: {meta["stopped"]["reason"] or "reached the cap"} '
              f'(env step {meta["stopped"]["env_step"]:,})', flush=True)
      if arm == 'continue':  # Only links of the Dreamer run's files.
        shutil.rmtree(branch / 'replay', ignore_errors=True)
        shutil.rmtree(branch / 'ckpt', ignore_errors=True)
    else:
      meta['status'] = f'failed ({code})'
      with lock:
        failed.append(name)
      print(f'  FAILED with exit code {code}; last output:\n'
            + tail(branch / 'run.log'), flush=True)
    meta_file.write_text(json.dumps(meta, indent=2))

  with concurrent.futures.ThreadPoolExecutor(max(1, args.parallel)) as pool:
    for future in [pool.submit(run_job, n, j) for n, j in enumerate(jobs, 1)]:
      future.result()

  if failed:
    print('\nFailed branches:\n  ' + '\n  '.join(failed))
    sys.exit(1)


if __name__ == '__main__':
  main()
