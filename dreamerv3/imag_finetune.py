"""Keep training the policy and value head of a trained DreamerV3 agent purely
in imagination, until the real-environment score plateaus.

The world model (encoder, RSSM, decoder, reward and continue heads) is frozen.
Each update is a normal DreamerV3 actor-critic update: imagined rollouts start
from latent states of replayed real sequences and the policy and value head are
trained on the imagined returns. No new environment experience is collected,
so the environment steps counter stays where the checkpoint left it; training
progress is counted in updates instead (the x axis of this stage's logs).

Every --imag.eval_every updates the current policy is evaluated in the real
environment with the shared protocol (embodied/run/evaluator.py; set
--run.eval_every to any positive number to enable it, plus --run.eval_episodes
and --run.eval_envs). Training stops when --imag.patience consecutive
evaluations fail to beat the best moving average (--imag.window evaluations) by
more than --imag.min_delta, or after --imag.max_updates. The final policy and
value head are written to <logdir>/ckpt, ready for dreamerv3/ppo_finetune.py
(--ckpt <logdir>), which continues from the checkpoint's env step.

  python dreamerv3/imag_finetune.py --dreamer ~/logdir/dreamer \\
    --logdir ~/logdir/imag --run.eval_every 1 --run.eval_episodes 20

--dreamer is the Dreamer run's logdir (config.yaml, ckpt/ and replay/ are
used; --replay_dir overrides the replay location); --ckpt picks another checkpoint (default: the latest), and then only the
replay chunks written before it are used. Other flags are config overrides.
scripts/imag_then_ppo.py runs this and the PPO stage back to back.
"""

import json
import pathlib
import sys
from functools import partial as bind

folder = pathlib.Path(__file__).parent
sys.path.insert(0, str(folder.parent))
sys.path.insert(1, str(folder.parent.parent))
__package__ = folder.name

import elements
import embodied
import portal
import ruamel.yaml as yaml

from . import agent as dreamer
from . import main as dmain
from . import ppo_finetune


class ImagAgent(dreamer.Agent):
  """DreamerV3 agent that only optimizes the policy and value head."""

  def __init__(self, obs_space, act_space, config):
    super().__init__(obs_space, act_space, config)
    # Restricting the optimizer is what freezes the world model: its
    # parameters get no gradient and no update.
    self.modules = [self.pol, self.val]
    self.opt.modules = self.modules


def make_agent(config):
  env = dmain.make_env(config, 0)
  notlog = lambda k: not k.startswith('log/')
  obs_space = {k: v for k, v in env.obs_space.items() if notlog(k)}
  act_space = {k: v for k, v in env.act_space.items() if k != 'reset'}
  env.close()
  return ImagAgent(obs_space, act_space, elements.Config(
      **config.agent,
      logdir=config.logdir,
      seed=config.seed,
      jax=config.jax,
      batch_size=config.batch_size,
      batch_length=config.batch_length,
      replay_context=config.replay_context,
      report_length=config.report_length,
      replica=config.replica,
      replicas=config.replicas,
  ))


def parse_config(argv=None):
  configs = elements.Path(folder / 'configs.yaml').read()
  configs = yaml.YAML(typ='safe').load(configs)
  parsed, other = elements.Flags(
      dreamer='', ckpt='', base='', replay_dir='',
      imag=dict(
          max_updates=200000, eval_every=2000, patience=5, min_delta=0.0,
          window=1, checkpoints=True),
  ).parse_known(argv)
  assert parsed.dreamer, 'Pass the Dreamer run logdir with --dreamer'
  dreamer_dir = elements.Path(parsed.dreamer)
  base = parsed.base or str(dreamer_dir / 'config.yaml')
  config = elements.Config(configs['defaults']).update(
      yaml.YAML(typ='safe').load(elements.Path(base).read()))
  config = elements.Config(
      **config, imag=parsed.imag, dreamer=parsed.dreamer,
      ckpt=parsed.ckpt, replay_from=parsed.replay_dir or str(dreamer_dir / 'replay'))
  config = elements.Flags(config).parse(other)
  config = config.update(logdir=(
      config.logdir.format(timestamp=elements.timestamp())))
  assert config.run.eval_every > 0 and config.run.eval_episodes > 0, (
      'Plateau detection needs evaluation: pass --run.eval_every and '
      '--run.eval_episodes')
  assert config.imag.eval_every > 0 and config.imag.patience > 0
  return config


def link_replay(source, ckpt, target):
  """Hard links the replay chunks that existed when `ckpt` was written.

  Chunk file names start with their creation timestamp, the same format as the
  checkpoint folder name. Returns the number of chunks linked.
  """
  import os
  import shutil
  source = pathlib.Path(str(source))
  target = pathlib.Path(str(target))
  assert source.is_dir(), f'No replay buffer at {source}'
  target.mkdir(parents=True, exist_ok=True)
  stamp = pathlib.Path(str(ckpt)).name.split('-')[0]
  count = 0
  for chunk in source.glob('*.npz'):
    if chunk.name.split('-')[0] <= stamp:
      try:
        os.link(chunk, target / chunk.name)
      except FileExistsError:
        pass
      except OSError:
        shutil.copy2(chunk, target / chunk.name)
      count += 1
  return count


def main(argv=None):
  run(parse_config(argv))


def run(config):
  args = config.run
  logdir = elements.Path(config.logdir)
  print('Logdir:', logdir)
  logdir.mkdir()
  config.save(logdir / 'config.yaml')
  portal.setup(
      errfile=config.errfile and logdir / 'error',
      clientkw=dict(logging_color='cyan'),
      serverkw=dict(logging_color='cyan'),
      ipv6=config.ipv6,
  )

  source = ppo_finetune.resolve_checkpoint(
      config.ckpt or config.dreamer)
  agent = make_agent(config)
  # Progress is counted in updates: the logger's step is the update counter.
  # The env step counter (kept in the checkpoint) is untouched, because no
  # environment steps are taken for training.
  logger = dmain.make_logger(config, multiplier=1)
  updates = logger.step
  env_step = elements.Counter()
  elements.checkpoint.load(source, dict(
      agent=bind(agent.load, regex=ppo_finetune.LOAD_REGEX),
      step=env_step.load))
  print(f'Loaded Dreamer checkpoint {source} (env step {int(env_step)})')

  count = link_replay(config.replay_from, source, logdir / 'replay')
  replay = dmain.make_replay(config, 'replay')
  replay.load()
  print(f'Replay buffer: {len(replay)} sequences from {count} chunks')
  assert len(replay), (
      f'No replay sequences to imagine from: the checkpoint at env step '
      f'{int(env_step)} has {count} replay chunks, fewer than one '
      f'sequence of batch_length {config.batch_length} steps. Branch from a '
      'later checkpoint (a checkpoint at step 0 has no experience at all).')
  stream = iter(agent.stream(dmain.make_stream(config, replay, 'train')))

  cp = elements.Checkpoint(logdir / 'ckpt')
  cp.step = env_step
  cp.agent = agent

  evaluator = embodied.run.make_evaluator(
      bind(dmain.make_env, config), args, parallel=not args.debug)
  plateau = embodied.run.Plateau(
      config.imag.patience, config.imag.min_delta, config.imag.window)

  def evaluate():
    agent.sync_policy()  # Evaluate the parameters as they are now.
    result = embodied.run.log_evaluation(logger, evaluator, agent)
    return plateau(result['score'])

  carry = agent.init_train(config.batch_size)
  train_agg = elements.Agg()
  reason = f'reached imag.max_updates ({config.imag.max_updates})'
  try:
    evaluate()  # The checkpoint's own policy: the baseline.
    while int(updates) < config.imag.max_updates:
      carry, outs, mets = agent.train(carry, next(stream))
      if 'replay' in outs:
        replay.update(outs['replay'])
      train_agg.add(mets, prefix='train')
      updates.increment()
      if int(updates) % config.imag.eval_every == 0:
        logger.add(train_agg.result())
        if evaluate():
          reason = (
              f'plateau: no improvement over {plateau.best:.2f} in the last '
              f'{plateau.patience} evaluations')
          break
  finally:
    if config.imag.checkpoints:
      cp.save()
    evaluator.close()
    logger.close()
  print(f'Stopped after {int(updates)} updates ({reason}); '
        f'checkpoint in {logdir / "ckpt"}')
  (pathlib.Path(str(logdir)) / 'stage.json').write_text(json.dumps(dict(
      updates=int(updates), best_score=plateau.best, reason=reason,
      source_checkpoint=str(source)), indent=2))


if __name__ == '__main__':
  main()
