"""Own the optional Isaac application for source goal-task training."""
from contextlib import contextmanager
from pathlib import Path


def _start_isaac():
    import isaacsim
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True, 'width': 256, 'height': 256},
                        experience=str(Path(isaacsim.__file__).parent /
                                       'apps/isaacsim.exp.base.python.kit'))
    try:
        import omni.usd
        from pxr import UsdGeom, UsdLux
        stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        UsdGeom.SetStageUpAxis(stage, 'Z')
        UsdLux.DomeLight.Define(stage, '/TrainingLight').CreateIntensityAttr(1000)
    except BaseException:
        app.close(exit_code=1)
        raise
    return app


@contextmanager
def training_environment(task, *, source=None, experimental=False, seed=0, render=False):
    """Main StaticTrack renders centroids; Dev keeps its source zero-image path.

    ActiveTrack's flat observation and early target-loss termination require a
    different training contract; no goal/HER wrapper is invented for it.
    """
    from surgical_sim.envs import runtime_spec, make
    spec = runtime_spec(task,source)
    if spec is None:
        raise ValueError('Unknown task: ' + task)
    if spec.experimental and not experimental:
        raise ValueError('Use --experimental for ' + task)
    if task == 'ActiveTrack-v0':
        raise ValueError('ActiveTrack does not provide the goal/HER contract required by these agents')
    app = env = None
    exit_code = 0
    try:
        if spec.requires_isaac or render:
            app = _start_isaac()
        revision = {} if source is None else {"source":source}
        env = make(task, allow_experimental=experimental, seed=seed, **revision)
        yield env
    except BaseException:
        exit_code = 1
        raise
    finally:
        try:
            if env is not None:
                env.close()
        except BaseException:
            exit_code = 1
            raise
        finally:
            if app is not None:
                app.close(exit_code=exit_code)
