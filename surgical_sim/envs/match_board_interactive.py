"""Experimental goal runtimes preserving unregistered Match Board semantics.

The source observation target is fixed board 6, link 1, even while contacts
and attachments act on loose pieces. Matrix variants require explicit rotations.
"""
import numpy as np
from .match_board_interactive_scene import MatchBoardInteractiveScene
from .pick_place_full import PickAndPlaceFullDof
from .pick_place_org import PickAndPlace
from surgical_sim.robots.rotations import bullet_euler
from surgical_sim.tasks import match_board_interactive as contracts
from surgical_sim.tasks.pick_place_org_attachment import PickPlaceOrgAttachment
from surgical_sim.tasks.pick_place_full_attachment import PickPlaceFullAttachment


class _MatchBoardRuntime(MatchBoardInteractiveScene):
    __init__=PickAndPlaceFullDof.__init__
    _get_obs=PickAndPlaceFullDof._get_obs
    object_contacts=PickAndPlaceFullDof.object_contacts
    _collision_filter=PickAndPlaceFullDof._collision_filter
    _attach=PickAndPlaceFullDof._attach
    compute_reward=PickAndPlaceFullDof.compute_reward
    get_oracle_action=PickAndPlaceFullDof.get_oracle_action

    def _object_pose(self,name='baseLink',source_id=6):
        return self.robot.state.body_q.numpy()[self.source_bodies[source_id][name]].astype(float)

    def _marker_position(self):
        clone=np.random.RandomState();clone.set_state(self.rng.get_state())
        return contracts.sample_goal(clone,variant=self.VARIANT)

    def reset(self,seed=None):
        self.close()
        if seed is not None:self.rng=np.random.RandomState(seed)
        MatchBoardInteractiveScene.__init__(self,variant=self.VARIANT,rng=self.rng)
        for _ in range(60):self.robot.step()
        self.goal=contracts.sample_goal(self.rng,variant=self.VARIANT)
        self.elapsed_steps=0;self.attachment_history=[]
        attachment=PickPlaceFullAttachment if self.VARIANT.startswith('full-') else PickPlaceOrgAttachment
        self.attachment=attachment(self._attach,self._collision_filter,self.rigid_ids,6)
        point=self._object_pose('waypoint_1');eef=self.robot.link_pose('psm_tool_yaw_link')
        self._waypoints=contracts.waypoints(point[:3],bullet_euler(point[3:])[2],bullet_euler(eef[3:])[2],self.goal)
        return self._get_obs()

    def close(self):
        if self.attachment is not None:self.attachment.close();self.attachment=None
        for weld in getattr(self,'attachment_history',[]):weld.release()
        self.attachment_history=[]
        super().close()


class MatchBoard(_MatchBoardRuntime):
    VARIANT='original'
    _attach=PickAndPlace._attach
    step=PickAndPlace.step

    def __init__(self,seed=None,*,max_episode_steps=100):
        from gymnasium import spaces
        self.action_space=spaces.Box(-1.,1.,(5,),dtype=np.float32)
        super().__init__(seed,max_episode_steps=max_episode_steps)


class MatchBoardFullDof(_MatchBoardRuntime):
    VARIANT='full-dof'
    step_matrix=PickAndPlaceFullDof.step_matrix


class _InjectedReader:
    def __init__(self,reader,seed=None,*,max_episode_steps=100):
        if not callable(reader):raise TypeError('Expected an injected right-hand sample reader')
        self.reader=reader
        super().__init__(seed,max_episode_steps=max_episode_steps)

    def get_oracle_action(self,obs=None):
        sample=np.zeros(5,dtype=np.float32);self.reader(sample)
        return contracts.haptic_action(sample)


class MatchBoardHaptic(_InjectedReader,MatchBoard):
    VARIANT='haptic'


class MatchBoardFullHaptic(_InjectedReader,MatchBoardFullDof):
    VARIANT='full-haptic'
