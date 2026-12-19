from functools import partial as bind

import elements
import embodied
import numpy as np


class Evaluator:
  """One evaluation protocol shared by every training loop.

  Runs the agent's policy in a dedicated set of environments (never the
  training ones) and reports the scores of complete episodes. Every
  environment plays exactly `episodes // num_envs` episodes, and surplus
  episodes that other environments are still waiting for are ignored. Stopping
  as soon as N episodes have finished anywhere would over-represent short
  episodes, because all environments start together and the short ones finish
  first.

  Evaluation steps are not counted as training experience.
  """

  def __init__(self, make_env_fns, episodes, parallel=True):
    num = len(make_env_fns)
    assert episodes >= num and episodes % num == 0, (
        f'eval episodes ({episodes}) must be a positive multiple of the '
        f'number of eval envs ({num})')
    self.per_env = episodes // num
    self.driver = embodied.Driver(make_env_fns, parallel=parallel)
    self.driver.on_step(self._on_step)
    self._reset()

  def _reset(self):
    num = self.driver.length
    self.scores = [[] for _ in range(num)]
    self.lengths = [[] for _ in range(num)]
    self._score = np.zeros(num, np.float64)
    self._length = np.zeros(num, np.int64)

  def _on_step(self, tran, worker):
    if tran['is_first']:
      self._score[worker] = 0.0
      self._length[worker] = 0
    self._score[worker] += float(tran['reward'])
    self._length[worker] += 1
    if tran['is_last'] and len(self.scores[worker]) < self.per_env:
      self.scores[worker].append(float(self._score[worker]))
      self.lengths[worker].append(int(self._length[worker]))

  def __call__(self, agent, mode='eval'):
    """Evaluates the agent's current policy and returns summary scalars."""
    policy = lambda *args: agent.policy(*args, mode=mode)
    self.driver.reset(agent.init_policy)  # Also resets every environment.
    self._reset()
    while any(len(x) < self.per_env for x in self.scores):
      self.driver(policy, steps=self.driver.length)  # One step in every env.
    scores = np.array([s for xs in self.scores for s in xs], np.float64)
    lengths = np.array([s for xs in self.lengths for s in xs], np.float64)
    return {
        'score': scores.mean(),
        'score_std': scores.std(),
        'score_sem': scores.std(ddof=1) / np.sqrt(len(scores))
        if len(scores) > 1 else 0.0,
        'length': lengths.mean(),
        'episodes': float(len(scores)),
    }

  def close(self):
    self.driver.close()


class EveryNSteps:
  """True once each time `every` more steps have passed since creation.

  Unlike elements.when.Every this is relative to the step it was created at,
  so evaluations of a branch that starts at an arbitrary checkpoint step fall
  at the same offsets from that checkpoint in every arm.
  """

  def __init__(self, every, step):
    self.every = int(every)
    self.start = int(step)
    self.done = 0

  def __call__(self, step):
    if self.every <= 0:
      return False
    count = (int(step) - self.start) // self.every
    if count > self.done:
      self.done = count
      return True
    return False


class Plateau:
  """Detects when a stream of evaluation scores has stopped improving.

  The score is smoothed with a moving average over the last `window`
  evaluations (evaluations are noisy). An evaluation counts as an improvement
  when that average exceeds the best average so far by more than `min_delta`.
  The call returns True once `patience` consecutive evaluations were not
  improvements. Feed it the baseline evaluation too, so a policy that only gets
  worse is stopped as well.
  """

  def __init__(self, patience, min_delta=0.0, window=1):
    assert patience >= 1 and window >= 1, (patience, window)
    self.patience = patience
    self.min_delta = min_delta
    self.window = window
    self.scores = []
    self.best = -np.inf
    self.since = 0

  def __call__(self, score):
    self.scores.append(float(score))
    smooth = float(np.mean(self.scores[-self.window:]))
    if smooth > self.best + self.min_delta:
      self.best = smooth
      self.since = 0
    else:
      self.since += 1
    return self.since >= self.patience


def make_evaluator(make_env, args, parallel):
  """Builds the Evaluator for `args.run`-style settings, or None if disabled.

  Evaluation environments use indices after the training environments, so
  seeded environments never share a seed with a training one.
  """
  if not args.get('eval_every', 0):
    return None
  assert args.eval_episodes > 0, 'run.eval_every needs run.eval_episodes > 0'
  fns = [bind(make_env, args.envs + i) for i in range(args.eval_envs)]
  return Evaluator(fns, args.eval_episodes, parallel=parallel)


def log_evaluation(logger, evaluator, agent):
  """Evaluates now and writes the result at the logger's current step."""
  with elements.timer.section('evaluate'):
    result = evaluator(agent)
  logger.add(result, prefix='eval')
  logger.write()
  print(
      f"Eval at step {int(logger.step)}: score {result['score']:.2f} "
      f"(+-{result['score_sem']:.2f}, {int(result['episodes'])} episodes)")
  return result
