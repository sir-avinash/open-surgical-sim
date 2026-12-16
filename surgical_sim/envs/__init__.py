"""Revision-aware task IDs, explicit runtime status and lazy backend imports."""
from dataclasses import dataclass
from importlib import import_module


@dataclass(frozen=True)
class RuntimeSpec:
    entry_point: str
    experimental: bool=False
    requires_isaac: bool=False
    max_episode_steps: int=50
    nondeterministic: bool=False
    source: str="main"
    candidate: bool=False

    @property
    def implementation(self):
        if self.candidate:return 'experimental-newton-candidate'
        return 'experimental-newton-runtime' if self.experimental else 'newton-runtime'


RUNTIMES={
    'BiPegBoardRL-v0':RuntimeSpec('peg_board:BiPegBoard',experimental=True,max_episode_steps=100,source='dev'),
    'MatchBoardRL-v0':RuntimeSpec('match_board_physical:MatchBoard',experimental=True,max_episode_steps=100,source='dev'),
    'PickAndPlaceRL-v0':RuntimeSpec('pick_and_place:PickAndPlace',experimental=True,max_episode_steps=100,source='dev'),
    'MatchBoardPanelRL-v0':RuntimeSpec('match_board_panel:MatchBoardPanel',experimental=True,max_episode_steps=100,source='dev'),
    'NeedleReach-v0':RuntimeSpec('needle_reach:NeedleReach'),
    'GauzeRetrieve-v0':RuntimeSpec('gauze_retrieve:GauzeRetrieve',experimental=True),
    'NeedlePick-v0':RuntimeSpec('needle_pick:NeedlePick',experimental=True),
    'PegTransfer-v0':RuntimeSpec('peg_transfer:PegTransfer',experimental=True),
    'NeedleRegrasp-v0':RuntimeSpec('needle_regrasp_bimanual:NeedleRegrasp',experimental=True),
    'BiPegTransfer-v0':RuntimeSpec('peg_transfer_bimanual:BiPegTransfer',experimental=True),
    'ECMReach-v0':RuntimeSpec('ecm_reach:ECMReach'),
    'MisOrient-v0':RuntimeSpec('ecm_misorient:MisOrient'),
    'StaticTrack-v0':RuntimeSpec('ecm_static_track:StaticTrack',experimental=True,requires_isaac=True),
    'ActiveTrack-v0':RuntimeSpec('ecm_active_track:ActiveTrack',experimental=True,requires_isaac=True,max_episode_steps=500,nondeterministic=True),
}


# Explicit revision selection prevents the four shared ECM IDs from silently
# resolving to main-source implementations. Existing default IDs stay stable.
DEV_RUNTIMES={key:spec for key,spec in RUNTIMES.items() if spec.source=='dev'}
DEV_RUNTIMES.update({
    'NeedleReachRL-v0':RuntimeSpec('dev_needle_reach:DevNeedleReach',experimental=True,source='dev',candidate=True),
    'GauzeRetrieveRL-v0':RuntimeSpec('dev_gauze_retrieve:DevGauzeRetrieve',experimental=True,source='dev',candidate=True),
    'NeedlePickRL-v0':RuntimeSpec('dev_needle_pick:DevNeedlePick',experimental=True,source='dev',candidate=True),
    'PegTransferRL-v0':RuntimeSpec('dev_peg_transfer:DevPegTransfer',experimental=True,source='dev',candidate=True),
    'NeedleRegraspRL-v0':RuntimeSpec('dev_needle_regrasp:DevNeedleRegrasp',experimental=True,source='dev',candidate=True),
    'BiPegTransferRL-v0':RuntimeSpec('dev_bipeg_transfer:DevBiPegTransfer',experimental=True,source='dev',candidate=True,max_episode_steps=100),
    'ECMReach-v0':RuntimeSpec('dev_ecm_reach:DevECMReach',experimental=True,source='dev',candidate=True),
    'MisOrient-v0':RuntimeSpec('dev_ecm_misorient:DevMisOrient',experimental=True,source='dev',candidate=True),
    'StaticTrack-v0':RuntimeSpec('dev_ecm_static_track:DevStaticTrack',experimental=True,source='dev',candidate=True),
    'ActiveTrack-v0':RuntimeSpec('dev_ecm_active_track:DevActiveTrack',experimental=True,source='dev',candidate=True,max_episode_steps=500,nondeterministic=True),
})


def runtime_spec(task_id,source=None):
    """Resolve one revision, without substituting another for missing source code."""
    if source not in (None,'main','dev'):raise ValueError('Unknown source revision')
    if source=='dev':return DEV_RUNTIMES.get(task_id)
    spec=RUNTIMES.get(task_id)
    return spec if source is None or spec is None or spec.source==source else None


def make(task_id,*,source=None,allow_experimental=False,**kwargs):
    spec=runtime_spec(task_id,source)
    label=f'{source}/{task_id}' if source else task_id
    if spec is None:
        raise NotImplementedError(f'{label}: runtime port not implemented; see docs/tasks.md')
    if spec.experimental and not allow_experimental:
        raise NotImplementedError(f'{label}: experimental runtime; use allow_experimental=True; see docs/tasks.md')
    # Main's calibrated controller must never override a Dev constructor.
    if task_id=='NeedlePick-v0' and spec.source=='main' and 'controller_factory' not in kwargs:
        from surgical_sim.backends.coupled_motor import CoupledContactMotor
        kwargs['controller_factory']=CoupledContactMotor
    module,name=spec.entry_point.split(':')
    env=getattr(import_module('.'+module,__name__),name)(**kwargs)
    env.runtime_spec=spec
    return env


def register_gymnasium():
    """Keep legacy names; add an explicit Dev namespace without replacing IDs."""
    from gymnasium.envs.registration import register,registry
    for namespace,entries,source in (('surgical_sim',RUNTIMES,None),('surgical_sim_dev',DEV_RUNTIMES,'dev')):
        for task_id,spec in entries.items():
            name=namespace+'/'+task_id
            if name in registry:continue
            kwargs={'task_id':task_id}
            if source is not None:kwargs['source']=source
            register(id=name,entry_point='surgical_sim.envs.gymnasium_adapter:SurrolEnv',
                kwargs=kwargs,max_episode_steps=spec.max_episode_steps,nondeterministic=spec.nondeterministic)
