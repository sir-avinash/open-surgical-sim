"""BiPegTransfer variant: the target peg is the one farthest from the first (giving) arm, and the jaw command is continuous.

Why a variant (the stock env and oracle are untouched):
  * Stock `_sample_goal` takes `_pegs[0]`, a random one of the six pegs on the receiving arm's side of the board.
    Here the goal is the peg, among those the second (receiving) arm can reach, that is farthest from the first
    (giving) arm's remote centre. With the source layout this is always the peg at (x=.56 m, y=+.043 m) scaled
    by 5, which lies outside the first arm's action workspace (y <= 0 plus a 0.02 sim-unit margin), so the first
    arm alone cannot place on it and the task needs the handover.
  * Stock jaw command is binary (0 or 40 degrees). Here a >= 0 opens the jaws to 40 degrees * min(1, a/.5) (a=.5
    is identical to stock), so an oracle can open only as far as needed to lose block contact. a < 0 is closed
    (as stock). Release/weld semantics (a >= 0 releases the grasp) are unchanged.
First arm = index 1 (psm2, action[5:10]): grasps the block on the -y side. Second arm = index 0 (psm, action[0:5]).
"""
import numpy as np
from surgical_sim.envs.peg_transfer_bimanual import BiPegTransfer
from surgical_sim.robots.psm_pair import PsmPair
from surgical_sim.tasks.contracts import psm_action_target  # noqa: F401  (documented dependency)

FULL_OPEN = np.deg2rad(40.)


class ContinuousJawPair(PsmPair):
    def _action_target(self, pose, action, arm, block_gripper):
        pos, rot, jaw = super()._action_target(pose, action, arm, block_gripper)
        a = float(np.clip(action[4], -1., 1.))
        return pos, rot, (0. if a < 0 or block_gripper else FULL_OPEN * min(1., a / .5))


class BiPegTransferFar(BiPegTransfer):
    FIRST, SECOND = 1, 0        # arm indices: giver (psm2), receiver/placer (psm)

    def _make_pair(self):
        return ContinuousJawPair(scale=self.SCALING, scene_builder=self._scene,
            workspace_limits=[[[.5, .6], [0, .05], [.686, .745]], [[.5, .6], [-.05, 0], [.686, .745]]],
            controller_factory=self.controller_factory)

    def arm_workspace_xy(self, arm, margin=.02):
        """Reachable xy box of the arm's tool via the action interface (workspace clip incl. its 0.02 margin)."""
        w = self.pair.workspace[arm]
        return w[0, 0] - margin, w[0, 1] + margin, w[1, 0] - margin, w[1, 1] + margin

    def in_workspace(self, arm, xy, margin=.02):
        x0, x1, y0, y1 = self.arm_workspace_xy(arm, margin)
        return x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1

    def _sample_goal(self):
        base1 = self.pair.bases[self.FIRST][:2, 3]
        cands = [int(p) for p in self._pegs[:6] if self.in_workspace(self.SECOND, self.peg_positions[p][:2])]
        far = max(cands, key=lambda p: float(np.linalg.norm(self.peg_positions[p][:2] - base1)))
        self.goal_peg = far
        return self.peg_positions[far].copy()
