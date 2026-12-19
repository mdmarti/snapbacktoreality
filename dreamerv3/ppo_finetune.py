"""Fine-tune the policy of a trained DreamerV3 agent with PPO on real rewards.

By default everything except the policy head is frozen: the encoder, RSSM,
decoder, reward head, continue head and value head are loaded from a trained
DreamerV3 checkpoint and never updated. The agent acts in the real environment,
the frozen world model turns the observation stream into recurrent latent
features, and the policy is optimized with PPO on advantages computed from the
rewards the environment actually returned (GAE, using the value head as the
baseline). No imagined rollouts are used.

Variants, selected with flags (used by scripts/ppo_finetune_checkpoints.py):

  --ppo.critic True   also train the value head on the real GAE returns
                      (the world model stays frozen)
  --ppo.learn False   control: act and collect experience exactly as usual but
                      never update anything, i.e. the checkpoint's own policy
  --ppo.checkpoints False  do not write checkpoints (only the logs are kept)

Evaluation: with --run.eval_every N --run.eval_episodes M the current policy is
evaluated in separate environments at the start and every N env steps (see
embodied/run/evaluator.py, the protocol shared with dreamerv3/main.py), and
written to eval.jsonl. The step counter continues from the checkpoint's step,
so logs of all variants and of continued Dreamer training share one axis.

Example:

  python dreamerv3/ppo_finetune.py \
    --ckpt ~/logdir/dreamer/20250101T000000/ckpt \
    --configs crafter \
    --batch_size 16 --run.envs 16 \
    --ppo.iters 500

The model flags (--configs, --agent.*) must match the ones used for training
the checkpoint. Each iteration collects `batch_length` steps from every one of
`run.envs` environments, and `run.envs` must be a multiple of `batch_size`
(unless `--ppo.minibatch` is set);
each PPO minibatch consists of `batch_size` environments. With
`--ppo.minibatch N` (a multiple of `batch_size`) it instead consists of N steps
shuffled across all environments and time points (the loss only uses cached
latents, so no trajectory structure is needed). `--ppo.normadv False` uses raw
advantages instead of standardising them over each batch.

Convergence: with `--ppo.patience P` (needs run.eval_every) training stops
early once P consecutive evaluations fail to beat the best moving average of
the evaluation score (`--ppo.window` evaluations, default 3; improvement threshold
`--ppo.min_delta`) - see embodied.run.Plateau. `--ppo.iters` is then the cap.
"""

import collections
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
import embodied.jax
import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np
import portal
import ruamel.yaml as yaml
from embodied.jax import internal

from . import agent as dreamer
from . import main as dmain

f32 = jnp.float32
sg = jax.lax.stop_gradient
sample = lambda xs: jax.tree.map(lambda x: x.sample(nj.seed()), xs)

# Parameters that are loaded from the Dreamer checkpoint. The optimizer state
# (opt/) is deliberately excluded because the PPO optimizer only tracks the
# policy and starts from scratch.
LOAD_REGEX = (
    r'^(enc|dyn|dec|rew|con|pol|val|slowval|retnorm|valnorm|advnorm)/')


class PPOAgent(dreamer.Agent):
  """DreamerV3 agent whose train step is PPO on the policy head (and, with
  ppo.critic, the value head)."""

  def __init__(self, obs_space, act_space, config):
    super().__init__(obs_space, act_space, config)
    assert not config.replay_context, 'PPO fine-tuning needs replay_context=0'
    self.ppo = config.ppo
    # The optimizer holds all modules by default. Restricting it to the policy
    # (and the value head with ppo.critic) is what freezes the rest: the other
    # parameters get no gradient and no update, and the slow-value target is
    # never updated.
    self.modules = [self.pol] + ([self.val] if self.ppo.critic else [])
    self.opt.modules = self.modules

  @property
  def policy_keys(self):
    # The actor needs the value head to produce baselines while acting.
    return '^(enc|dyn|dec|pol|val|valnorm)/'

  @property
  def ext_space(self):
    rssm = self.config.dyn.rssm
    size = rssm.deter + rssm.stoch * rssm.classes
    return {
        'ppo_feat': elements.Space(np.float32, (size,)),
        'ppo_logp': elements.Space(np.float32),
        'ppo_adv': elements.Space(np.float32),
        'ppo_ret': elements.Space(np.float32),
    }

  def policy(self, carry, obs, mode='train'):
    (enc_carry, dyn_carry, dec_carry, prevact) = carry
    kw = dict(training=False, single=True)
    reset = obs['is_first']
    enc_carry, _, tokens = self.enc(enc_carry, obs, reset, **kw)
    dyn_carry, _, feat = self.dyn.observe(
        dyn_carry, tokens, prevact, reset, **kw)
    if dec_carry:
      dec_carry, _, _ = self.dec(dec_carry, feat, reset, **kw)
    x = self.feat2tensor(feat)
    dist = self.pol(x, bdims=1)
    act = sample(dist)
    logp = sum([dist[k].logp(act[k]) for k in act])
    voffset, vscale = self.valnorm.stats()
    val = self.val(x, 1).pred() * vscale + voffset
    out = {'ppo_feat': x, 'ppo_logp': logp, 'ppo_val': val}
    out['finite'] = elements.tree.flatdict(jax.tree.map(
        lambda x: jnp.isfinite(x).all(range(1, x.ndim)),
        dict(obs=obs, carry=carry, tokens=tokens, feat=feat, act=act)))
    carry = (enc_carry, dyn_carry, dec_carry, act)
    return carry, act, out

  def train(self, carry, data):
    if nj.creating():
      # Parameter initialization only traces the code that runs, so touch the
      # frozen modules once here. Otherwise they would not exist as parameters
      # and the checkpoint could not be loaded into them.
      enc_carry, dyn_carry, dec_carry, lastact = carry
      obs = {k: data[k] for k in self.obs_space}
      prepend = lambda x, y: jnp.concatenate([x[:, None], y[:, :-1]], 1)
      prevact = {k: prepend(lastact[k], data[k]) for k in self.act_space}
      self.loss(
          (enc_carry, dyn_carry, dec_carry), obs, prevact, training=False)
    metrics, mets = self.opt(self.ppo_loss, data, has_aux=True)
    metrics.update(mets)
    return carry, {}, metrics

  def ppo_loss(self, data):
    cfg = self.ppo
    dist = self.pol(data['ppo_feat'], 2)
    logp = f32(sum([dist[k].logp(sg(data[k])) for k in self.act_space]))
    ent = f32(sum([dist[k].entropy() for k in self.act_space]))
    adv = sg(data['ppo_adv'])
    # Steps with is_last have no action (the env resets), so they are masked.
    valid = f32(~data['is_last'])
    count = jnp.maximum(valid.sum(), 1.0)
    mean = lambda x: (x * valid).sum() / count

    logratio = logp - sg(data['ppo_logp'])
    ratio = jnp.exp(logratio)
    clipped = jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip)
    policy_loss = -jnp.minimum(ratio * adv, clipped * adv)
    loss = mean(policy_loss - cfg.ent * ent)

    mets = {
        'ppo/ratio': sg(mean(ratio)),
        'ppo/clipfrac': sg(mean(f32(jnp.abs(ratio - 1) > cfg.clip))),
        'ppo/approx_kl': sg(mean(ratio - 1 - logratio)),
        'ppo/entropy': sg(mean(ent)),
    }
    if cfg.critic:
      # Value head regression onto the real GAE returns, in the same
      # normalized units as Dreamer's own value loss.
      ret = sg(data['ppo_ret'])
      voffset, vscale = self.valnorm(ret, True)
      value_loss = f32(self.val(data['ppo_feat'], 2).loss(
          sg((ret - voffset) / vscale)))
      loss = loss + cfg.vf * mean(value_loss)
      mets['ppo/value_loss'] = sg(mean(value_loss))
    return loss, mets

  def report(self, carry, data):
    return carry, {}


def make_agent(config):
  env = dmain.make_env(config, 0)
  notlog = lambda k: not k.startswith('log/')
  obs_space = {k: v for k, v in env.obs_space.items() if notlog(k)}
  act_space = {k: v for k, v in env.act_space.items() if k != 'reset'}
  env.close()
  return PPOAgent(obs_space, act_space, elements.Config(
      **config.agent,
      ppo=dict(
          clip=config.ppo.clip, ent=config.ppo.ent,
          critic=config.ppo.critic, vf=config.ppo.vf),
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


def resolve_checkpoint(path):
  """Accept a checkpoint dir, a run's ckpt dir, or a run logdir."""
  path = elements.Path(path)
  if (path / 'done').exists():
    return path
  if (path / 'ckpt').exists():
    path = path / 'ckpt'
  latest = elements.Checkpoint(path).latest()
  if not latest:
    raise FileNotFoundError(f'No checkpoint found in {path}')
  return latest


def gae(rew, last, term, val, gamma, lam):
  """Advantages from real rewards and the frozen value baseline.

  All inputs have shape (envs, T + 1). Entry t holds the observation at step t
  (including the reward received on arriving there), so the reward for the
  action taken at step t is rew[:, t + 1]. Returns advantages and returns for
  steps 0..T-1. Steps with last[:, t] set have no action and get garbage that
  must be masked by the caller.
  """
  T = rew.shape[1] - 1
  adv = np.zeros(rew[:, :T].shape, np.float32)
  running = np.zeros(rew.shape[0], np.float32)
  for t in reversed(range(T)):
    nonterm = 1.0 - term[:, t + 1]
    delta = rew[:, t + 1] + gamma * nonterm * val[:, t + 1] - val[:, t]
    # Cut the trace at episode boundaries but still bootstrap on time limits.
    cont = 1.0 - last[:, t + 1]
    running = delta + gamma * lam * cont * running
    adv[:, t] = running
  return adv, adv + val[:, :T]


def parse_config(argv=None, base=None):
  """Build the PPO config from flags. `base` (a mapping, e.g. the config.yaml
  saved by the Dreamer run) replaces the --configs blocks when given; the
  --base flag does the same from a file. Keys it lacks keep their defaults."""
  configs = elements.Path(folder / 'configs.yaml').read()
  configs = yaml.YAML(typ='safe').load(configs)
  parsed, other = elements.Flags(
      configs=['defaults'], ckpt='', base='',
      ppo=dict(
          iters=1000, epochs=4, clip=0.2, ent=3e-4, gamma=0.0, lam=0.95,
          save_every=50, learn=True, critic=False, vf=1.0, checkpoints=True,
          minibatch=0, normadv=True, patience=0, min_delta=0.0, window=3),
  ).parse_known(argv)
  if base is None and parsed.base:
    base = yaml.YAML(typ='safe').load(elements.Path(parsed.base).read())
  if base is not None:
    config = elements.Config(configs['defaults']).update(base)
  else:
    config = elements.Config(configs['defaults'])
    for name in parsed.configs:
      config = config.update(configs[name])
  config = config.update(
      replay_context=0,
      logger=dict(filter='score|length|fps|ppo/|train/opt/loss'))
  if parsed.ppo.minibatch:
    # The train step is otherwise compiled ahead of time for (batch_size,
    # batch_length) batches only, but minibatches are (batch_size, mb / batch_size).
    config = config.update(jax=dict(precompile=False))
  config = elements.Config(**config, ppo=parsed.ppo, ckpt=parsed.ckpt)
  config = elements.Flags(config).parse(other)
  config = config.update(logdir=(
      config.logdir.format(timestamp=elements.timestamp())))
  assert config.ckpt, 'Pass the trained Dreamer checkpoint with --ckpt'
  return config


def main(argv=None):
  run(parse_config(argv))


def updates_per_epoch(config):
  """Minibatches per PPO epoch: whole trajectories of `batch_size` envs, or,
  with ppo.minibatch, that many shuffled steps (remainder dropped)."""
  mb = config.ppo.minibatch
  if mb:
    return config.run.envs * config.batch_length // mb
  return config.run.envs // config.batch_size


def run(config):
  args = config.run
  B, T = config.batch_size, config.batch_length
  mb = config.ppo.minibatch
  assert mb or args.envs % B == 0, (
      f'run.envs ({args.envs}) must be a multiple of batch_size ({B}) '
      'unless ppo.minibatch is set')
  assert mb == 0 or (mb % B == 0 and mb <= args.envs * T), (
      f'ppo.minibatch ({mb}) must be 0, or a multiple of batch_size ({B}) '
      f'and at most run.envs * batch_length ({args.envs * T})')
  gamma = config.ppo.gamma or 1 - 1 / config.agent.horizon

  logdir = elements.Path(config.logdir)
  print('Logdir:', logdir)
  logdir.mkdir()
  config.save(logdir / 'config.yaml')

  def init():
    elements.timer.global_timer.enabled = config.logger.timer
  portal.setup(
      errfile=config.errfile and logdir / 'error',
      clientkw=dict(logging_color='cyan'),
      serverkw=dict(logging_color='cyan'),
      initfns=[init],
      ipv6=config.ipv6,
  )

  agent = make_agent(config)
  logger = dmain.make_logger(config)
  step = logger.step
  rng = np.random.default_rng(config.seed)

  cp = elements.Checkpoint(logdir / 'ckpt')
  cp.step = step
  cp.agent = agent
  source = resolve_checkpoint(config.ckpt)
  print(f'Loading Dreamer checkpoint: {source}')
  # The step counter continues from the checkpoint's step, so everything logged
  # here is on the same total-env-steps axis as the Dreamer run it branches
  # from.
  elements.checkpoint.load(source, dict(
      agent=bind(agent.load, regex=LOAD_REGEX), step=step.load))
  print(f'Branching at env step {int(step)}')
  num_updates = (
      config.ppo.iters * config.ppo.epochs * updates_per_epoch(config)
      if config.ppo.learn else 0)
  if num_updates and config.agent.opt.warmup > num_updates:
    print(
        f'WARNING: agent.opt.warmup is {config.agent.opt.warmup} updates but '
        f'this run makes only {num_updates}, so the learning rate never '
        f'leaves its warmup ramp (peak {num_updates / config.agent.opt.warmup:.0%} '
        'of agent.opt.lr). Set --agent.opt.warmup lower, e.g. 0.')

  episodes = collections.defaultdict(elements.Agg)
  fns = [bind(dmain.make_env, config, i) for i in range(args.envs)]
  driver = embodied.Driver(fns, parallel=not args.debug)
  driver.on_step(lambda tran, _: step.increment())

  def logfn(tran, worker):
    episode = episodes[worker]
    tran['is_first'] and episode.reset()
    episode.add('score', tran['reward'], agg='sum')
    episode.add('length', 1, agg='sum')
    if tran['is_last']:
      result = episode.result()
      logger.add({
          'score': result.pop('score'),
          'length': result.pop('length'),
      }, prefix='episode')
  driver.on_step(logfn)

  # Rolling per-env buffers. The last transition of an iteration is kept as
  # the first one of the next, so every iteration has T + 1 transitions: T
  # to train on plus the final one for bootstrapping.
  bufs = [[] for _ in range(args.envs)]
  driver.on_step(lambda tran, worker: bufs[worker].append(
      {k: v for k, v in tran.items() if not k.startswith('log/')}))

  def make_batch(data):
    # Mirrors what agent.stream does for batches coming from replay.
    data = internal.device_put(data, agent.train_sharded)
    with agent.n_batches.lock:
      counter = agent.n_batches.value
      agent.n_batches.value += 1
    seed = agent._seeds(counter, agent.train_mirrored)
    return {**data, 'seed': seed}

  carry = agent.init_train(B)
  train_agg = elements.Agg()
  policy = lambda *args: agent.policy(*args, mode='train')
  driver.reset(agent.init_policy)

  evaluator = embodied.run.make_evaluator(
      bind(dmain.make_env, config), args, parallel=not args.debug)
  plateau = None
  if config.ppo.patience:
    assert evaluator, 'ppo.patience needs run.eval_every > 0'
    plateau = embodied.run.Plateau(
        config.ppo.patience, config.ppo.min_delta, config.ppo.window)
  if evaluator:
    result = embodied.run.log_evaluation(logger, evaluator, agent)
    plateau and plateau(result['score'])  # The baseline.

  print('Start PPO loop')
  try:
    _loop(config, agent, driver, policy, bufs, carry, train_agg, rng, logger,
          cp, make_batch, gamma, evaluator, plateau)
  finally:
    driver.close()
    evaluator and evaluator.close()
    logger.close()


def _loop(config, agent, driver, policy, bufs, carry, train_agg, rng, logger,
          cp, make_batch, gamma, evaluator=None, plateau=None):
  args = config.run
  B, T = config.batch_size, config.batch_length
  step = logger.step
  if evaluator:
    should_eval = embodied.run.EveryNSteps(args.eval_every, step)
    last_eval = int(step)
  reason = f'reached ppo.iters ({config.ppo.iters})'
  it = -1
  for it in range(config.ppo.iters):
    rounds = T + 1 - len(bufs[0])
    driver(policy, steps=rounds * args.envs)
    assert all(len(b) == T + 1 for b in bufs)
    roll = {
        k: np.stack([np.stack([t[k] for t in b]) for b in bufs])
        for k in bufs[0][0]}
    for b in bufs:
      del b[:-1]

    adv, ret = gae(
        roll['reward'], f32np(roll['is_last']), f32np(roll['is_terminal']),
        roll['ppo_val'], gamma, config.ppo.lam)
    valid = ~roll['is_last'][:, :T]
    mean, std = adv[valid].mean(), adv[valid].std()
    if config.ppo.normadv:
      adv = np.where(valid, (adv - mean) / (std + 1e-8), 0.0)
    else:  # Raw advantages, like Dreamer's own actor (its advnorm is off).
      adv = np.where(valid, adv, 0.0)
    # Steps without an action have meaningless returns; use the prediction so
    # they cannot affect value statistics or targets.
    ret = np.where(valid, ret, roll['ppo_val'][:, :T])

    data = {
        k: roll[k][:, :T] for k in agent.spaces
        if k not in ('ppo_adv', 'ppo_ret')}
    data['ppo_adv'] = adv
    data['ppo_ret'] = ret
    data = {k: np.asarray(v, agent.spaces[k].dtype) for k, v in data.items()}

    # With ppo.learn False nothing is updated (control: the checkpoint's own
    # policy keeps acting).
    # The loss only reads cached latents, so with ppo.minibatch the (env, time)
    # points are shuffled freely. A minibatch is shaped (batch_size, mb /
    # batch_size) only to fit the train step; its time axis has no meaning.
    mb = config.ppo.minibatch
    if mb:
      flat = {k: v.reshape(-1, *v.shape[2:]) for k, v in data.items()}
    def minibatches():
      for _ in range(config.ppo.epochs if config.ppo.learn else 0):
        if mb:
          perm = rng.permutation(args.envs * T)
          for start in range(0, len(perm) - mb + 1, mb):
            idx = perm[start: start + mb]
            yield make_batch({
                k: v[idx].reshape(B, mb // B, *v.shape[1:])
                for k, v in flat.items()})
        else:
          perm = rng.permutation(args.envs)
          for start in range(0, args.envs, B):
            idx = perm[start: start + B]
            yield make_batch({k: v[idx] for k, v in data.items()})

    first = {}
    for n, batch in enumerate(minibatches()):
      carry, _, mets = agent.train(carry, batch)
      train_agg.add(mets, prefix='train')
      if n == 1:  # Metrics arrive one call late: these are the first update's.
        first = mets
    # The agent copies the trained parameters to the acting copy lazily (from
    # a snapshot taken before an update, applied after the next action), which
    # lags by a whole iteration here. Sync it so the next rollout is on-policy.
    if config.ppo.learn:
      agent.sync_policy()

    val = roll['ppo_val'][:, :T][valid]
    retv = ret[valid]
    logger.add(train_agg.result())
    logger.add({
        'iteration': it,
        'return_mean': retv.mean(),
        'value_mean': val.mean(),
        'explained_var': 1 - np.var(retv - val) / max(np.var(retv), 1e-8),
        'adv_raw_std': std,
        # The first update of an iteration is on-policy: both should be ~0.
        **{f'first_{k}': first[f'ppo/{v}'] for k, v in (
            ('kl', 'approx_kl'), ('clipfrac', 'clipfrac')) if f'ppo/{v}' in first},
    }, prefix='ppo')
    logger.write()

    if evaluator and should_eval(step):
      last_eval = int(step)
      result = embodied.run.log_evaluation(logger, evaluator, agent)
      if plateau and plateau(result['score']):
        reason = (f'converged: no improvement over {plateau.best:.2f} in the '
                  f'last {plateau.patience} evaluations')
        print(f'{reason} (iteration {it + 1})')
        break

    if config.ppo.checkpoints and (it + 1) % config.ppo.save_every == 0:
      cp.save()

  if evaluator and int(step) > last_eval:
    embodied.run.log_evaluation(logger, evaluator, agent)
  if config.ppo.checkpoints:
    cp.save()
  # Written last: its presence means the run finished (same file as the
  # imagination stage, see dreamerv3/imag_finetune.py).
  (pathlib.Path(str(config.logdir)) / 'stage.json').write_text(json.dumps(dict(
      iterations=it + 1, env_step=int(step),
      best_score=plateau.best if plateau else None,
      reason=reason), indent=2))


def f32np(x):
  return np.asarray(x, np.float32)


if __name__ == '__main__':
  main()
