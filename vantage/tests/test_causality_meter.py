"""Causality classification, windowed speed and weld report on synthetic per-tick records; Rule C helpers; the task registry."""
import json
import unittest

import numpy as np

from vantage.validation import causality_meter as cm, rigid_strict
from vantage.tasks import registry

CFG = dict(speed_thr_mm_s=2.0, settle_ticks=47, window_ticks=24)


def record(T=400, moves=(), contact=(), weld=(), n=1):
    """One body. `moves`: tick ranges where it translates at 20 mm/s real; `contact`: ranges with instrument force; `weld`: ranges with a weld."""
    com = np.zeros((T, n, 3)); v = np.zeros(T)
    step = 0.02 * cm.S / 240.          # 20 mm/s real, in simulator units per tick
    for a, b in moves:
        v[a:b] = step
    com[:, 0, 0] = np.cumsum(v)
    quat = np.tile([0., 0., 0., 1.], (T, n, 1))
    mask = lambda ranges: np.array([any(a <= t < b for a, b in ranges) for t in range(T)])[:, None]
    f = np.where(mask(contact), 1., 0.)
    return dict(names=['block'], T=T, com=com, quat=quat, rb=np.array([.05]), f_tool=f, f_jaw=f.copy(), geo=np.zeros((T, n), bool),
                jawgeo=np.zeros((T, n), bool), gap=np.full((T, n), 8.), adj=np.zeros((T, n, n), bool), weld=mask(weld),
                weld_force=np.where(mask(weld), 3., 0.), weld_anchor_tip_mm=np.where(mask(weld), 1., np.nan),
                jaw_keys=['j1', 'j2'], jaw_open=np.zeros((T, 2)))


class WindowedSpeed(unittest.TestCase):
    def test_constant_translation_gives_its_speed(self):
        rec = record(moves=[(0, 400)])
        sp = cm.windowed_speed(rec, 24)
        self.assertAlmostEqual(float(sp[200, 0]), 20., places=6)
        self.assertEqual(float(sp[10, 0]), 0.)               # before one window has elapsed

    def test_rotation_counts_through_the_bounding_radius(self):
        rec = record(T=100)
        ang = np.linspace(0, .5, 100)
        rec['quat'] = np.stack([np.sin(ang / 2) * 0, np.sin(ang / 2) * 0, np.sin(ang / 2), np.cos(ang / 2)], -1)[:, None, :]
        self.assertGreater(float(cm.windowed_speed(rec, 24)[80, 0]), 0.)

    def test_dilate(self):
        x = np.zeros((10, 1), bool); x[3] = True
        self.assertEqual(cm.dilate(x, 3)[:, 0].tolist(), [False] * 3 + [True] * 3 + [False] * 4)


class Classification(unittest.TestCase):
    def counts(self, rec):
        return cm.summarize(rec, CFG)['counts']

    def test_motion_under_instrument_contact_is_grip_caused(self):
        c = self.counts(record(moves=[(100, 140)], contact=[(90, 150)]))
        self.assertGreater(c['GRIP_CAUSED'], 0)
        self.assertEqual((c['UNCAUSED'], c['WELD_ONLY']), (0, 0))

    def test_motion_with_contact_and_weld_is_weld_caused(self):
        c = self.counts(record(moves=[(100, 140)], contact=[(90, 150)], weld=[(90, 150)]))
        self.assertGreater(c['GRIP_CAUSED_weld'], 0)
        self.assertEqual(c['UNCAUSED'], 0)

    def test_weld_without_contact_is_counted_against_the_task(self):
        s = cm.summarize(record(moves=[(100, 140)], weld=[(90, 150)]), CFG)
        self.assertGreater(s['counts']['WELD_ONLY'], 0)
        self.assertGreater(s['pct']['UNCAUSED_incl_WELD_ONLY'], 0.)

    def test_motion_with_no_cause_is_uncaused_and_reports_the_run(self):
        s = cm.summarize(record(moves=[(100, 140)]), CFG)
        self.assertGreater(s['counts']['UNCAUSED'], 0)
        self.assertGreater(s['longest_uncaused_run_ticks'], 20)
        self.assertEqual(list(s['per_body']), ['block'])

    def test_settling_after_a_release_is_chained_not_uncaused(self):
        # contact ends at tick 100; the block keeps sliding until tick 115 (the 24-tick speed window then lags to 139, inside the 47-tick settle window)
        s = cm.summarize(record(moves=[(80, 115)], contact=[(60, 100)]), CFG)
        self.assertEqual(s['counts']['UNCAUSED'], 0)
        self.assertGreater(s['counts']['CHAINED'], 0)

    def test_sliding_long_after_release_is_uncaused(self):
        s = cm.summarize(record(moves=[(100, 130), (300, 340)], contact=[(60, 100)]), CFG)
        self.assertGreater(s['counts']['UNCAUSED'], 0)

    def test_a_resting_body_has_no_moving_ticks(self):
        s = cm.summarize(record(), CFG)
        self.assertEqual(s['moving_object_ticks'], 0)

    def test_weld_report_lists_stand_off_and_force(self):
        rep = cm.weld_report(record(moves=[(100, 140)], contact=[(90, 150)], weld=[(90, 150)]), CFG)
        self.assertEqual(len(rep), 1)
        self.assertEqual((rep[0]['first_tick'], rep[0]['weld_ticks']), (90, 60))
        self.assertEqual(rep[0]['weld_ticks_without_contact'], 0)
        self.assertAlmostEqual(rep[0]['weld_force_mean'], 3.)

    def test_thresholds_cover_the_six_meter_tasks_and_are_json_safe(self):
        self.assertEqual(set(cm.THRESHOLDS['speed_thr_mm_s_per_task']), {'peg', 'bipeg', 'pickplace', 'needlepick', 'regrasp', 'rings'})
        json.dumps(cm.jl({'a': np.float32(1.5), 'b': np.arange(3)}))


class RuleCDriver(unittest.TestCase):
    def test_parse_and_limits(self):
        self.assertEqual(rigid_strict.parse('0-2,5'), [0, 1, 2, 5])
        self.assertEqual(rigid_strict.JUDGE, 4)
        self.assertEqual(set(rigid_strict.MAX_STEPS), {'peg', 'bipeg', 'pickplace'})

    def test_unknown_task_is_rejected(self):
        with self.assertRaises(ValueError):
            rigid_strict.build('matchboard', 0, 'strict', 10.)


class Registry(unittest.TestCase):
    def test_names_titles_causality_and_limits_are_consistent(self):
        names = set(registry.TASK_NAMES)
        self.assertEqual(len(names), 7)
        for table in (registry.TITLES, registry.CAUSALITY, registry.MAX_STEPS):
            self.assertEqual(set(table), names)
        self.assertEqual(set(registry.RIGID_STRICT), {'peg', 'bipeg', 'pickplace'})

    def test_only_the_grape_is_rated_a_proxy(self):
        proxies = [n for n, text in registry.CAUSALITY.items() if 'proxy' in text]
        self.assertEqual(proxies, ['grape'])
        self.assertTrue(all('weld-assisted' in registry.CAUSALITY[n] for n in registry.TASK_NAMES if n != 'grape'))

    def test_unknown_task_name(self):
        with self.assertRaises(ValueError):
            registry.make_task('gauze')

    def test_importing_the_registry_loads_no_task_module(self):
        import subprocess, sys
        code = "import sys, vantage.tasks.registry; print([m for m in sys.modules if m.startswith('vantage.tasks.') and m != 'vantage.tasks.registry'])"
        out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True).stdout.strip()
        self.assertEqual(out, '[]')


class CommandLines(unittest.TestCase):
    def test_every_command_prints_help(self):
        import subprocess, sys
        from vantage import __main__ as entry
        for name in entry.available():
            out = subprocess.run([sys.executable, '-m', 'vantage', name, '--help'], capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, f'{name}: {out.stderr[-300:]}')
            self.assertIn('usage', out.stdout.lower(), name)

    def test_unknown_command_fails(self):
        import subprocess, sys
        self.assertEqual(subprocess.run([sys.executable, '-m', 'vantage', 'nope'], capture_output=True).returncode, 2)

    def test_parse_seeds(self):
        from vantage.scripts._common import parse_seeds
        self.assertEqual(parse_seeds('0-3,7'), [0, 1, 2, 3, 7])


if __name__ == '__main__':
    unittest.main()
