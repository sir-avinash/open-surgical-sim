"""Experimental original SurRoL PegTransfer on Newton/Warp; MIT source a903fa6."""
import numpy as np
import newton
import warp as wp
from scipy.spatial.transform import Rotation
from .needle_pick import NeedlePick,wrap
from .psm import PsmEnv
from surgical_sim.assets import asset_path
from surgical_sim.robots.kinematics import UrdfKinematics
from surgical_sim.backends.coupled_motor import CoupledContactMotor
from surgical_sim.tasks.contracts import success


def source_block_contacts(robot,row_backend="warp",arm_force_limit=100000.):
    """Original Bullet convex block surfaces have a 1 mm collision margin."""
    import mujoco
    motor=CoupledContactMotor(robot,row_backend=row_backend,arm_force_limit=arm_force_limit)
    m=robot.solver.mj_model
    for i in range(m.ngeom):
        name=m.body(int(m.geom_bodyid[i])).name
        if name.startswith('block') and m.geom_type[i]==mujoco.mjtGeom.mjGEOM_MESH:
            m.geom_margin[i]=.001
            motor.surface_margins[i]=.001


class PegTransfer(NeedlePick):
    NUM_BLOCKS=4
    BOARD_URDF='peg_board/peg_board.urdf'
    BOARD_FLOATING=False
    BLOCK_URDF='block/block.urdf'
    def __init__(self,seed=None,attachment='bounded',controller_factory=source_block_contacts):
        super().__init__(seed=seed,attachment=attachment,controller_factory=controller_factory)

    def _initial_position(self):return PsmEnv._initial_position(self)

    def _scene(self,b):
        self.table_bodies=self._add_asset(b,'table/table.urdf',np.array([.5,0,.001])*self.SCALING)
        base=np.eye(4);base[:3,3]=np.array([.55,0,.6861])*self.SCALING
        path=self.BOARD_URDF
        self.board_bodies=self._add_asset(b,path,base[:3,3],floating=self.BOARD_FLOATING)
        fk=UrdfKinematics(asset_path(path,self.ASSET_SOURCE),scale=self.SCALING,base_pose=base).forward({})
        self.peg_positions=np.array([fk[f'peg_{i+1}'][:3,3] for i in range(12)])
        self._pegs=np.arange(12)
        self.rng.shuffle(self._pegs[:6]);self.rng.shuffle(self._pegs[6:])
        self.block_bodies=[];self.block_spawns=[]
        for index,peg in enumerate(self._pegs[6:6+self.NUM_BLOCKS]):
            yaw=(self.rng.rand()-.5)*np.deg2rad(60)
            pos=self.peg_positions[peg]+[0,0,.03]
            first_body=b.body_count;first_joint=b.joint_count
            bodies=self._add_asset(b,self.BLOCK_URDF,pos,Rotation.from_euler('z',yaw).as_quat(),True)
            # Distinct instance labels prevent native backend name collisions.
            for i in range(first_body,b.body_count):b.body_label[i]=f'block{index}/'+b.body_label[i].split('/')[-1]
            for i in range(first_joint,b.joint_count):b.joint_label[i]=f'block{index}/'+b.joint_label[i].split('/')[-1]
            self.block_bodies.append(bodies);self.block_spawns.append((pos.copy(),yaw))
        self._blocks=np.arange(self.NUM_BLOCKS);self.rng.shuffle(self._blocks)
        self.target_block=int(self._blocks[0])
        self.needle_bodies=self.block_bodies[self.target_block]
        for i,body in enumerate(b.shape_body):
            if body==self.needle_bodies['baseLink'] and b.shape_flags[i]&newton.ShapeFlags.VISIBLE:
                b.shape_color[i]=wp.vec3(1.,69/255,58/255)
        self._configure_scene(b);self._add_ground(b)

    def _sample_goal(self):return self.peg_positions[self._pegs[0]].copy()
    def _get_obs(self):
        obs=super()._get_obs()
        # Source _waypoint_goal=False: the oracle grasps at a waypoint but
        # placement success is measured at the block's center of mass.
        obs['achieved_goal']=obs['observation'][7:10].copy()
        return obs
    def _is_success(self,achieved,desired):return success(achieved,desired,scale=self.SCALING,kind='peg')
    def compute_reward(self,achieved,desired,info=None):return self._is_success(achieved,desired)-1.

    def _sample_goal_callback(self):
        super()._sample_goal_callback()
        obj=self._waypoint_pose();x,y,z=obj[:3];s=self.SCALING
        yaw_obj=Rotation.from_quat(obj[3:]).as_euler('xyz')[2]
        yaw_eef=Rotation.from_quat(self.robot.link_pose('psm_tool_yaw_link')[3:]).as_euler('xyz')[2]
        yaw=yaw_obj if abs(wrap(yaw_obj-yaw_eef))<abs(wrap(yaw_obj+np.pi-yaw_eef)) else wrap(yaw_obj+np.pi)
        peg=self.peg_positions[self._pegs[self.target_block+6]]
        place=self.goal[:2]+obj[:2]-peg[:2]
        self._waypoints=[np.array([x,y,z+.045*s,yaw,.5]),
                         np.array([x,y,z+.0132*s,yaw,.5]),
                         np.array([x,y,z+.0132*s,yaw,-.5]),
                         np.array([x,y,z+.045*s,yaw,-.5]),
                         np.r_[place,z+.045*s,yaw,-.5],
                         np.r_[place,z+.045*s,yaw,.5]]

    def _meet_contact_constraint_requirement(self):
        return self.robot.state.body_q.numpy()[self.needle_bodies['baseLink'],2]>self.goal[2]+.01*self.SCALING

    def get_oracle_action(self,obs):
        action=np.zeros(5)
        for i,waypoint in enumerate(self._waypoints):
            if waypoint is None:continue
            delta=(waypoint[:3]-obs['observation'][:3])/.01/self.SCALING
            yaw=np.clip(waypoint[3]-obs['observation'][5],-.4,.4)
            if np.abs(delta).max()>1:delta/=np.abs(delta).max()
            delta*=.7
            action=np.r_[delta,yaw,waypoint[4]]
            if np.linalg.norm(delta)*.01/.7<.002 and abs(yaw)<np.deg2rad(2):self._waypoints[i]=None
            break
        return action
