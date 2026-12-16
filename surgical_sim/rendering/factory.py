"""Explicit camera adapters for registered and interactive task implementations."""
from importlib import import_module

# Exact class/module dispatch keeps original, RL and haptic variants distinct.
# Availability here does not register a Gym ID or certify task fidelity.
VIEWS={
    'dev_manual_tissue:DevManualTissue':'dev_manual_tissue:DevManualTissueView',
    'needle_rings:NeedleRings':'needle_rings:NeedleRingsView',
    'needle_rings_full_dof:NeedleRingsFullDof':'needle_rings:NeedleRingsView',
    'needle_rings_haptic:NeedleRingsHaptic':'needle_rings:NeedleRingsView',
    'pick_place_org:PickAndPlace':'pick_place_org:PickPlaceOrgView',
    'pick_place_org:PickAndPlaceHaptic':'pick_place_org:PickPlaceOrgView',
    'pick_place_full:PickAndPlaceFullDof':'pick_place_full:PickPlaceFullView',
    'pick_place_full:PickAndPlaceHaptic':'pick_place_full:PickPlaceFullView',
    'peg_board_org:PegBoard':'peg_board_org:PegBoardOrgView',
    'peg_board_org:PegBoardHaptic':'peg_board_org:PegBoardOrgView',
    'peg_board_full:BiPegBoardFullDof':'peg_board_full:PegBoardFullView',
    'match_board_interactive:MatchBoard':'match_board_interactive:MatchBoardInteractiveView',
    'match_board_interactive:MatchBoardHaptic':'match_board_interactive:MatchBoardInteractiveView',
    'match_board_interactive:MatchBoardFullDof':'match_board_interactive:MatchBoardInteractiveView',
    'match_board_interactive:MatchBoardFullHaptic':'match_board_interactive:MatchBoardInteractiveView',
    'peg_board:BiPegBoard':'dev_bipeg_board:DevBiPegBoardView',
    'pick_and_place:PickAndPlace':'dev_pick_and_place:DevPickAndPlaceView',
    'match_board_physical:MatchBoard':'dev_match_board:DevMatchBoardView',
    'match_board_panel:MatchBoardPanel':'dev_match_board_panel:DevMatchBoardPanelView',
    'ecm_reach:ECMReach':'main_ecm:MainECMReachView',
    'ecm_misorient:MisOrient':'main_ecm:MainECMView',
    'ecm_static_track:StaticTrack':'main_ecm:MainECMView',
    'ecm_active_track:ActiveTrack':'main_ecm:MainECMView',
    'peg_transfer:PegTransfer':'main_psm_external:MainPegTransferView',
    'peg_transfer_bimanual:BiPegTransfer':'main_psm_external:MainPegTransferView',
    'needle_regrasp_bimanual:NeedleRegrasp':'main_psm_external:MainNeedleRegraspView',
    'needle_reach:NeedleReach':'main_psm_external:MainPsmExternalView',
    'needle_pick:NeedlePick':'main_psm_external:MainPsmExternalView',
    'gauze_retrieve:GauzeRetrieve':'main_psm_external:MainPsmExternalView',
    'dev_ecm_static_track:DevStaticTrack':'dev_tracking:DevTrackingView',
    'dev_ecm_active_track:DevActiveTrack':'dev_tracking:DevTrackingView',
    'dev_needle_reach:DevNeedleReach':'dev_needle_reach:DevNeedleReachView',
    'dev_gauze_retrieve:DevGauzeRetrieve':'dev_psm_external:DevPsmExternalView',
    'dev_needle_pick:DevNeedlePick':'dev_psm_external:DevPsmExternalView',
    'dev_peg_transfer:DevPegTransfer':'dev_peg_transfer:DevPegTransferView',
    'dev_bipeg_transfer:DevBiPegTransfer':'dev_bipeg_transfer:DevBiPegTransferView',
    'dev_needle_regrasp:DevNeedleRegrasp':'dev_needle_regrasp:DevNeedleRegraspView',
    'dev_ecm_reach:DevECMReach':'dev_ecm_reach:DevECMReachView',
    'dev_ecm_misorient:DevMisOrient':'dev_misorient:DevMisOrientView',
}


def view_entry(env):
    cls=type(env)
    key=cls.__module__.removeprefix('surgical_sim.envs.')+':'+cls.__name__
    if not cls.__module__.startswith('surgical_sim.envs.') or key not in VIEWS:
        raise NotImplementedError(f'No registered camera adapter for {cls.__module__}.{cls.__name__}')
    return VIEWS[key]


def create_view(env,stage=None,**kwargs):
    """Build an optional view; callers own the active Isaac app and view.close()."""
    module,name=view_entry(env).split(':')
    if stage is None:
        import omni.usd
        stage=omni.usd.get_context().get_stage()
        if stage is None:raise RuntimeError('Rendering requires an active Isaac stage')
    return getattr(import_module('.'+module,'surgical_sim.rendering'),name)(env,stage,**kwargs)
