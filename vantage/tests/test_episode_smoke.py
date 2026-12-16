"""Episode-level smoke tests: run each shipped task's oracle once on seed 0 (CPU physics; GrapePeel needs CUDA).

Slow (seconds to minutes per task) and dependent on the downloaded SurRoL task assets, so they run only when VANTAGE_SLOW=1:
    VANTAGE_SLOW=1 python -m unittest discover -s vantage/tests -p test_episode_smoke.py
"""
import os
import unittest

SLOW = os.environ.get('VANTAGE_SLOW') == '1'


def assets_available():
    try:
        from surgical_sim.assets import asset_path
        asset_path('needle/meshes/needle_40mm.obj')
        return True
    except Exception:
        return False


def cuda_available():
    try:
        import warp as wp
        from surgical_sim.warp_cache import warp_cache_dir
        wp.config.kernel_cache_dir = warp_cache_dir()
        wp.init()
        return wp.is_cuda_available()
    except Exception:
        return False


@unittest.skipUnless(SLOW, 'set VANTAGE_SLOW=1 to run episode-level smoke tests')
@unittest.skipUnless(assets_available(), 'SurRoL task assets are not downloaded (python -m scripts.fetch_surrol_assets)')
class OracleEpisodes(unittest.TestCase):
    def run_task(self, name, **kw):
        from vantage.tasks.registry import run_task
        return run_task(name, 0, **kw)

    def test_peg(self):
        self.assertTrue(self.run_task('peg')['success'])

    def test_bipeg(self):
        self.assertTrue(self.run_task('bipeg')['success'])

    def test_needlepick(self):
        self.assertTrue(self.run_task('needlepick')['success'])

    def test_regrasp(self):
        self.assertTrue(self.run_task('regrasp')['success'])

    def test_pickplace(self):
        self.assertTrue(self.run_task('pickplace')['success'])

    def test_rings_with_a_random_target_ring(self):
        self.assertTrue(self.run_task('rings', target_ring='random')['success'])

    @unittest.skipUnless(cuda_available(), 'GrapePeel steps its soft body on CUDA')
    def test_grape(self):
        self.assertTrue(self.run_task('grape')['success'])


@unittest.skipUnless(SLOW, 'set VANTAGE_SLOW=1 to run episode-level smoke tests')
@unittest.skipUnless(assets_available(), 'SurRoL task assets are not downloaded')
class RuleC(unittest.TestCase):
    def test_strict_peg_and_pickplace_pass_rule_c_without_uncaused_motion(self):
        import tempfile
        from vantage.validation import rigid_strict
        for task in ('peg', 'pickplace'):
            with tempfile.TemporaryDirectory() as scratch:
                rec = rigid_strict.run_episode(task, 0, 'strict', 10., scratch, 'smoke')
            self.assertTrue(rec['success_strict'], task)
            self.assertTrue(rec['meter_pass'], task)
            self.assertFalse(rec['drop'], task)


if __name__ == '__main__':
    unittest.main()
