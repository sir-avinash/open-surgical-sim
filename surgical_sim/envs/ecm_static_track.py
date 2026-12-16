"""Experimental SurRoL StaticTrack with actual Isaac segmentation and Newton cubes."""
import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp
from .ecm import EcmEnv
from surgical_sim.assets import asset_path
from surgical_sim.backends.urdf_assets import prepared_urdf,apply_contact_materials
from surgical_sim.backends.source_inertia import apply_source_inertias
from surgical_sim.tasks.static_track_scene import sample_cubes
from surgical_sim.tasks.image_observations import mask_centroid
from surgical_sim.tasks.ecm_tracking import tracking_oracle
from surgical_sim.robots.ecm_camera import centroid_projection


class StaticTrack(EcmEnv):
    SCENE_PATH='/StaticTrack'
    CAMERA_PATH='/StaticTrackCamera'
    CUBE_SCALE=1.
    OBSERVATION_SIZE=10
    DISTANCE_THRESHOLD=.01
    WORKSPACE_LIMITS=((-0.5,.5),(-.4,.4),(.05,.05))

    def __init__(self, seed=None, stage=None, controller_factory=None, motor_response=True,camera_factory=None):
        if stage is None:
            import omni.usd
            stage=omni.usd.get_context().get_stage()
        if stage is None:raise RuntimeError('StaticTrack requires an active Isaac Sim application stage')
        if controller_factory is None and motor_response:
            from surgical_sim.backends.source_motor import SourceResponseMotor
            controller_factory=SourceResponseMotor
        self.stage=stage;self.bridge=None;self.camera=None;self.camera_factory=camera_factory
        super().__init__(seed=seed,controller_factory=controller_factory)

    def reset(self, seed=None):
        self._close_rendering()
        return super().reset(seed=seed)

    def _scene(self, builder):
        self.cube_samples=self._cube_samples();self.cube_bodies=[]
        path=asset_path('cube/cube.urdf',self.ASSET_SOURCE)
        for sample in self.cube_samples:
            body=builder.body_count;shape=builder.shape_count
            builder.add_urdf(str(prepared_urdf(path)),floating=True,collapse_fixed_joints=False,scale=self.CUBE_SCALE,
                xform=wp.transform(sample['position'],Rotation.from_euler('xyz',sample['rotation']).as_quat()))
            apply_contact_materials(builder,path,first_body=body)
            apply_source_inertias(builder,path,first_body=body,scale=self.CUBE_SCALE)
            for i in range(shape,builder.shape_count):builder.shape_color[i]=wp.vec3(sample['color'])
            self.cube_bodies.append(body)
        super()._scene(builder)

    def _cube_samples(self):return sample_cubes(self.rng)

    def _setup_robot(self):self.robot.reset_joint(dict(zip(self.active,[0,0,.04,0])))
    def _sample_goal(self):return np.zeros(3)
    def _apply_action(self, action):return self._camera_velocity_action(action)

    def _get_obs(self):
        from surgical_sim.rendering.newton_scene import NewtonUsdScene
        if self.bridge is None:
            self.bridge=NewtonUsdScene(self.stage,self.robot.model,root=self.SCENE_PATH)
            factory=self.camera_factory
            if factory is None:
                from surgical_sim.rendering.isaac_camera import IsaacEcmCamera
                factory=IsaacEcmCamera
            self.camera=factory(self.stage,path=self.CAMERA_PATH)
            for body in self.bridge.body_ops:
                self.bridge.register_body(self.camera,body,self._body_object_id(body))
        self.bridge.sync(self.robot.state)
        self.camera.set_pose(self.robot.link_pose('ecm_end_link'),self.robot.link_pose('ecm_tip_link')[:3])
        self.last_frame=self.camera.capture()
        visible,centroid=mask_centroid(self.last_frame['mask'],2)
        if not visible:
            view,projection=self.camera_matrices()
            centroid=centroid_projection(self.robot.state.body_q.numpy()[self.cube_bodies[0],:3],view,projection)
        obs=super()._get_obs()
        obs['observation']=np.r_[obs['observation'],float(visible),centroid,self.camera_controller.wz]
        obs['achieved_goal']=np.r_[centroid,self.camera_controller.wz]
        return obs

    def _body_object_id(self,body):
        return 2+self.cube_bodies.index(body) if body in self.cube_bodies else 1

    def _is_success(self, achieved, desired):
        achieved,desired=np.asarray(achieved),np.asarray(desired)
        # Preserve the published self-subtraction bug, including NaN behavior.
        return ((np.linalg.norm(achieved[...,:2]-desired[...,:2],axis=-1)<.01)&
                (np.abs(achieved[...,2]-achieved[...,2])<.01)).astype(np.float32)

    def get_oracle_action(self, obs):
        return tracking_oracle(obs['achieved_goal'][:2],self.camera_controller,mode='static')

    def _close_rendering(self):
        if self.camera is not None:
            self.camera.close();self.stage.RemovePrim(self.CAMERA_PATH);self.camera=None
        if self.bridge is not None:self.bridge.close();self.bridge=None

    def close(self):
        self._close_rendering();super().close()
