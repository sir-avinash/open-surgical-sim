"""Source flat-trainer evaluation aggregation without logging or scheduling."""
from .rollout_storage import RolloutStorage


def evaluate_sampler(sampler,episodes,*,render=False,distributed=False):
    """Return pinned source mean return and final-step success statistics.

    Rendering defaults off for headless Newton tasks; the source trainer requests
    rendering. The sampler's reset policy controls seeds. This function consumes
    environment/RNG state as source evaluation does; it does not reset a trainer.
    All ranks must call with matching episode counts in distributed mode.
    """
    if not isinstance(episodes,int) or episodes<1:raise ValueError('Expected positive episode count')
    storage=RolloutStorage()
    for _ in range(episodes):
        episode,_,_=sampler.sample_episode(is_train=False,render=render)
        storage.append(episode)
    status=storage.rollout_stats()
    if distributed:
        from .mpi import mpi_gather_experience_rollots
        status=mpi_gather_experience_rollots(status)
        for key,value in status.items():status[key]=value.mean()
    return status
