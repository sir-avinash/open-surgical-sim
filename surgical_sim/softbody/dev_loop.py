"""Manual Dev tissue-frame ordering from PsmEnv.sim_step.

The source automated branch invokes whole Gym episodes steps inside this loop;
this adapter implements only the manual keyboard workflow.
"""
import math

from surgical_sim.input.dev_tissue import apply_tissue_input


class DevTissueLoop:
    def __init__(self, env, coupling, *, reset_needle, reset_tissue,
                 sync_tissue=None, sync_rigid=None):
        if not math.isclose(coupling.mpm.dt, .0005, rel_tol=0., abs_tol=1e-12):
            raise ValueError('Pinned Dev frame timing requires tissue dt=0.0005')
        self.env, self.coupling = env, coupling
        self.reset_needle, self.reset_tissue = reset_needle, reset_tissue
        self.sync_tissue, self.sync_rigid = sync_tissue, sync_rigid
        self.frames = 0
        self._check_model()

    def _check_model(self):
        if self.env.robot.model is not self.coupling.model:
            raise RuntimeError('Rigid model was replaced; rebuild the tissue bindings and loop')

    def step(self, command):
        """Dispatch, advance 25 tissue substeps, then three rigid 1/240 steps.

        Uses the threshold set by keyboard input (.01 or .03), as upstream:
        sim_step's nominal threshold argument is unused in the pinned source.
        Optional render callbacks synchronize geometry, without owning physics.
        Does not increment the Gym episode counter or invoke its step callback.
        """
        self._check_model()
        apply_tissue_input(command,self.env,reset_needle=self.reset_needle,reset_tissue=self.reset_tissue)
        self._check_model()
        self.coupling.step(self.env.robot.state,substeps=25,threshold=self.env.threshold)
        if self.sync_tissue is not None:
            self.sync_tissue()
        for _ in range(3):
            self.env.robot.step(dt=1/240,substeps=1)
        if self.sync_rigid is not None:
            self.sync_rigid()
        self.frames += 1
