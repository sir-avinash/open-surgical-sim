"""Surgical simulation with Isaac Sim, Newton and Warp."""
__version__ = '0.1.0'

__all__ = ['make', 'register_gymnasium']


def __getattr__(name):
    # Resolved lazily so that importing the package (for example for surgical_sim.assets or
    # surgical_sim.backends) does not import every task environment.
    if name in __all__:
        from . import envs
        return getattr(envs, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
