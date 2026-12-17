"""The seven shipped tasks behind one small interface: build an environment with its oracle and run it headlessly (CPU physics).

    run = make_task('peg', seed=0)                    # TaskRun(env, policy, ...)
    obs = run.reset()
    for step in range(run.max_steps):
        obs, reward, done, info = run.env.step(run.policy(obs))
        if run.finished(info) or done: break

Names: peg, bipeg, needlepick, regrasp, pickplace, rings, grape. Peg, bipeg and pickplace are built with the strict, per-tick gated weld
(`vantage.tasks.strict_grip`, cap 10); `strict=False` builds the stock environments instead. Importing this module imports nothing heavy;
the task classes are imported when a task is built.
"""
import os
from dataclasses import dataclass, field
from typing import Any, Callable

TASK_NAMES = ('peg', 'bipeg', 'needlepick', 'regrasp', 'pickplace', 'rings', 'grape')
TITLES = {'peg': 'PegTransfer', 'bipeg': 'BiPegTransferFar', 'needlepick': 'NeedlePickCentre', 'regrasp': 'NeedleRegraspBluntTipUp',
          'pickplace': 'PickAndPlace', 'rings': 'NeedleRingsRegraspV3', 'grape': 'GrapePeel'}
# What holds the object, stated per task (see vantage/docs/oracles-and-validation.md).
CAUSALITY = {'peg': 'weld-assisted (strict gated weld, cap 10)', 'bipeg': 'weld-assisted (strict gated weld, cap 10)',
             'pickplace': 'weld-assisted (strict gated weld, cap 10)', 'needlepick': 'weld-assisted (cap 20)',
             'regrasp': 'weld-assisted (cap 20)', 'rings': 'weld-assisted (cap 20)',
             'grape': 'proxy / hidden actuator (scripted anchor snaps, tip-gated seam release, no flap-jaw collision)'}
MAX_STEPS = {'peg': 120, 'bipeg': 240, 'pickplace': 160, 'needlepick': 90, 'regrasp': 140, 'rings': 420, 'grape': 170}
RIGID_STRICT = ('peg', 'bipeg', 'pickplace')


@dataclass
class TaskRun:
    name: str
    env: Any
    policy: Callable            # policy(obs) -> action
    max_steps: int
    finished: Callable          # finished(info) -> bool: the oracle has finished its script (success is read from info['is_success'])
    seed: int = 0
    state: dict = field(default_factory=dict)

    def reset(self):
        return self.env.reset(seed=self.seed)


def make_task(name, seed=0, *, strict=True, cap=10., target_ring=None):
    """Build task `name` with its oracle. `target_ring` (rings only): None, a ring id 7-12, or 'random'."""
    if name not in TASK_NAMES:
        raise ValueError(f'unknown task {name!r}; choose from {TASK_NAMES}')
    if name in RIGID_STRICT:
        from vantage.tasks import strict_grip as sg
        if name == 'peg':
            from vantage.oracles.peg_transfer_gentle import GentlePegOracle
            if strict:
                env = sg.make_peg(seed, cap)
            else:
                from surgical_sim.envs import make
                env = make('PegTransfer-v0', seed=seed, allow_experimental=True, source='main')
            pol = GentlePegOracle(); fin = lambda info: pol.retreat_steps > pol.RETREAT_STEPS
        elif name == 'bipeg':
            from vantage.oracles.bipeg_transfer_gentle import GentleBiPegOracle
            if strict:
                env = sg.make_bipeg(seed, cap, form_dwell=int(os.environ.get('BIPEG_DWELL', '3')))
            else:
                from vantage.tasks.bipeg_transfer_far import BiPegTransferFar
                env = BiPegTransferFar(seed=seed)
            pol = GentleBiPegOracle(); fin = lambda info: pol.phase in ('done', 'abort')
        else:
            from vantage.oracles.pick_and_place_gentle import GentlePickAndPlaceOracle
            if strict:
                env = sg.make_pickplace(seed, cap)
            else:
                from surgical_sim.envs import make
                env = make('PickAndPlaceRL-v0', seed=seed, allow_experimental=True, source='dev')
            pol = GentlePickAndPlaceOracle(); fin = lambda info: pol.phase == 'done'
        env.max_episode_steps = MAX_STEPS[name]      # the environments truncate earlier by default (50 steps), before the oracle has finished
        run = TaskRun(name, env, None, MAX_STEPS[name], fin, seed)
        run.policy = lambda obs: pol(env, obs)
        run.state['oracle'] = pol
        return run
    if name == 'needlepick':
        from vantage.tasks.needle_pick_centre import NeedlePickCentre
        env = NeedlePickCentre(seed=seed)
        return TaskRun(name, env, env.get_oracle_action, MAX_STEPS[name], lambda info: bool(info.get('is_success', False)), seed)
    if name == 'regrasp':
        from surgical_sim.tasks.oracle import oracle_action
        from vantage.tasks.needle_regrasp_blunt_tipup import NeedleRegraspBluntTipUp
        env = NeedleRegraspBluntTipUp(seed=seed)
        return TaskRun(name, env, lambda obs: oracle_action(env, obs), MAX_STEPS[name], lambda info: bool(info.get('is_success', False)), seed)
    if name == 'rings':
        from vantage.tasks.needle_rings_regrasp_v3 import NeedleRingsRegraspV3
        env = NeedleRingsRegraspV3(seed, target_ring=target_ring)
        return TaskRun(name, env, env.get_oracle_action, MAX_STEPS[name],
                       lambda info: bool(info.get('is_success', False)) or env._oracle.phase == 'v3fail', seed)
    from vantage.tasks.grape_peel import GrapePeel
    env = GrapePeel(seed=seed)
    return TaskRun(name, env, env.get_oracle_action, MAX_STEPS[name], lambda info: bool(env.plan_finished()), seed)


def run_task(name, seed=0, *, max_steps=None, **kw):
    """Run the oracle to completion without rendering. Returns a JSON-safe summary dict."""
    run = make_task(name, seed, **kw)
    obs = run.reset()
    first = None; info = {}; steps = 0
    limit = max_steps or run.max_steps
    extra = 0
    for steps in range(1, limit + 1):
        obs, _, done, info = run.env.step(run.policy(obs))
        if info.get('is_success') and first is None:
            first = steps
        if first is not None and name in ('needlepick', 'regrasp'):
            break
        if name == 'rings' and first is not None and steps >= first + 2:
            break
        if run.finished(info) and name not in ('needlepick', 'regrasp'):
            extra += 1
            if extra > (3 if name == 'grape' else 5 if name in RIGID_STRICT else 0):
                break
        if done:
            break
    out = dict(task=name, title=TITLES[name], seed=seed, steps=steps, first_success_step=first, success=bool(info.get('is_success', False)),
               causality=CAUSALITY[name])
    try:
        run.env.close()
    except Exception:
        pass
    return out
