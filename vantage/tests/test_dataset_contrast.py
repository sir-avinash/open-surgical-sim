"""Pixel contrast rule (check V2 and the generation-time probe): colour maths, neighbour ring, and the cases the albedo rule missed."""
import unittest

import numpy as np

from vantage.dataset import contrast as CT, config as C


def scene(table, obj, other=None, size=64):
    """Image with a table background, a 10x10 object (id 5) and optionally a neighbouring 10x10 block (id 6) touching it on the right."""
    rgb = np.zeros((size, size, 3), np.uint8); seg = np.full((size, size), 0, np.int16)
    rgb[:] = (np.array(table) * 255).astype(np.uint8)
    rgb[20:30, 20:30] = (np.array(obj) * 255).astype(np.uint8); seg[20:30, 20:30] = 5
    if other is not None:
        rgb[20:30, 32:42] = (np.array(other) * 255).astype(np.uint8); seg[20:30, 32:42] = 6
    return rgb, seg


class Colour(unittest.TestCase):
    def test_lab_reference_values(self):
        self.assertTrue(np.allclose(CT.rgb_to_lab(np.array([1., 1., 1.])), [100, 0, 0], atol=0.05))
        self.assertTrue(np.allclose(CT.rgb_to_lab(np.array([0., 0., 0.])), [0, 0, 0], atol=1e-6))
        self.assertAlmostEqual(float(CT.rgb_to_lab(np.array([1., 0., 0.]))[0]), 53.24, delta=0.1)      # sRGB red, D65

    def test_pair_rule_uses_delta_e_or_luminance_ratio(self):
        self.assertFalse(CT.pair_ok([.2, .2, .2], [.21, .2, .2])[0])
        self.assertTrue(CT.pair_ok([.1, .1, .1], [.9, .9, .9])[0])
        self.assertTrue(CT.pair_ok([.5, .1, .1], [.1, .5, .1])[0])          # equal-ish luminance, very different hue: delta E carries it


class Neighbours(unittest.TestCase):
    def test_object_on_a_matching_table_fails_and_on_a_contrasting_one_passes(self):
        rgb, seg = scene([.3, .3, .3], [.31, .3, .3])
        self.assertFalse(CT.object_contrast(rgb, seg, 5)['ok'])
        rgb, seg = scene([.1, .1, .1], [.8, .8, .8])
        self.assertTrue(CT.object_contrast(rgb, seg, 5)['ok'])

    def test_a_recoloured_neighbour_that_matches_fails_although_the_table_contrasts(self):
        """The albedo rule compared an object with the table only; here the table contrasts but the touching neighbour does not."""
        rgb, seg = scene([.05, .05, .05], [.8, .1, .1], other=[.8, .12, .1])
        res = CT.object_contrast(rgb, seg, 5)
        self.assertFalse(res['ok']); self.assertFalse(res['groups'][6][2]); self.assertTrue(res['groups'][0][2])

    def test_fixed_colour_siblings_are_not_neighbours_when_the_neighbour_set_is_restricted(self):
        """Six identical rings side by side cannot contrast with each other and the appearance draw cannot change them: objects are judged against surfaces and recoloured roles."""
        rgb, seg = scene([.05, .05, .05], [.8, .1, .1], other=[.8, .12, .1])
        self.assertFalse(CT.object_contrast(rgb, seg, 5)['ok'])                                  # everything counts: the matching block fails the object
        res = CT.object_contrast(rgb, seg, 5, neighbour_ids=[0, 2, -1])                          # only the table and surfaces count
        self.assertTrue(res['ok']); self.assertEqual(list(res['groups']), [0])

    def test_neighbour_set_drops_the_ids_that_share_the_objects_recoloured_role(self):
        roles = {2: 'tray', 6: 'tray', 7: 'piece'}
        self.assertEqual(CT.neighbour_set(6, roles), [-1, 0, 7])                    # the tray is judged against the ground and the piece, not against the table bodies coloured like it
        self.assertEqual(CT.neighbour_set(9, roles), [-1, 0, 2, 6, 7])              # a fixed-colour ring is judged against all of them
        self.assertEqual(CT.neighbour_set(5, {}), [-1, 0, 2])

    def test_tool_pixels_are_not_neighbours_and_small_objects_are_not_measured(self):
        rgb, seg = scene([.1, .1, .1], [.8, .8, .8], other=[.8, .8, .79])
        seg[seg == 6] = 1                                            # the touching block is a tool
        self.assertTrue(CT.object_contrast(rgb, seg, 5)['ok'])
        rgb, seg = scene([.1, .1, .1], [.8, .8, .8]); seg[seg == 5] = 0; seg[20:22, 20:22] = 5
        self.assertIsNone(CT.object_contrast(rgb, seg, 5))

    def test_critical_ids_and_summary(self):
        self.assertEqual(CT.critical_ids([0, 1, 2, 3, 3, 7, -1]), [3, 7])
        self.assertEqual(CT.critical_ids([0, 1, 2, 3, 4, 5, 7], instruments=(1, 4, 5)), [3, 7])       # second arm and scope arm are instruments, not objects
        s = CT.contrast_summary([None, dict(ok=True), dict(ok=False), dict(ok=True)])
        self.assertEqual((s['visible'], s['total']), (3, 4)); self.assertAlmostEqual(s['ok_frac'], 2 / 3)
        self.assertIsNone(CT.contrast_summary([None])['ok_frac'])

    def test_registered_thresholds(self):
        self.assertEqual((C.PIX_DELTA_E, C.PIX_LUM_RATIO, C.PIX_MIN_OBJ_PX, C.PIX_PROBE_PASS), (15., 1.5, 20, .95))


class ThinObjects(unittest.TestCase):
    def test_a_blended_wire_is_judged_by_its_core_pixels(self):
        """A needle 1 to 2 px wide has no interior: its anti-aliased mask averages with the background, so the mean understates its contrast."""
        rgb = np.zeros((64, 64, 3), np.uint8); seg = np.zeros((64, 64), np.int16)
        rgb[:] = (np.array([.3, .3, .3]) * 255).astype(np.uint8)
        rgb[10:50, 30] = (np.array([.9, .9, .9]) * 255).astype(np.uint8); rgb[10:50, 31] = (np.array([.35, .35, .35]) * 255).astype(np.uint8)     # one core column, one blended column
        seg[10:50, 30:32] = 5
        res = CT.object_contrast(rgb, seg, 5)
        self.assertTrue(res['ok'])                                                       # the core column (0.9 against 0.3) passes; the mean of both columns (0.62) would give ratio < 1.5
        thick = rgb.copy(); thick[10:50, 30:36] = (np.array([.35, .35, .35]) * 255).astype(np.uint8); seg2 = np.zeros_like(seg); seg2[10:50, 30:36] = 5
        self.assertFalse(CT.object_contrast(thick, seg2, 5)['ok'])                        # a thick object keeps the plain mean: a low-contrast bar still fails


class EnforceBall(unittest.TestCase):
    def test_replaces_the_cameras_that_lost_the_ball_and_stops_after_the_rounds(self):
        from types import SimpleNamespace
        from vantage.dataset import render as RD
        h = RD.Hub.__new__(RD.Hub); calls = []
        c = SimpleNamespace(cams=[dict(i=i) for i in range(4)])
        state = {'bad': {1: 3, 3: 1}}              # camera -> number of probes it still fails
        def probe(c_, nframes=3):
            fr = []
            for k in range(4):
                n = state['bad'].get(k, 0)
                fr.append(0.0 if n > 0 else 1.0)
                if n > 0 and any(x[0] == k for x in calls): state['bad'][k] -= 1
            return np.array(fr)
        h.ball_probe = probe; h.set_camera = lambda c_, k, cam: (calls.append((k, cam['round'])), c_.cams.__setitem__(k, cam))
        rec = h.enforce_ball(c, lambda k, rnd: dict(round=rnd, i=k), log=lambda m: None, rounds=6)
        self.assertEqual(rec[0]['bad'], [1, 3]); self.assertEqual([x[0] for x in calls][:2], [1, 3])
        self.assertEqual(rec[len(rec) - 1]['bad'], [])
        state['bad'] = {2: 99}; calls.clear()
        rec = h.enforce_ball(c, lambda k, rnd: None, log=lambda m: None, rounds=2)
        self.assertEqual(len(rec), 3); self.assertEqual(rec[2]['bad'], [2]); self.assertEqual(calls, [])         # bounded; no replacement found -> nothing changed


class EnforceLoop(unittest.TestCase):
    """Hub.enforce_contrast without a renderer: the probe is stubbed, the loop must be bounded, deterministic and stop at the first accepted attempt."""

    def hub(self, outcomes):
        from vantage.dataset import render as RD
        h = RD.Hub.__new__(RD.Hub); calls = []
        def probe(clones, frames=None):
            calls.append([c.idx for c in clones])
            out = {}
            for c in clones:
                ok = outcomes[c.n_built]
                out[c.idx] = {3: [dict(ok=ok)] * 8, 5: [dict(ok=True)] * 8}
            return out
        h.contrast_probe = probe
        return h, calls

    def clone(self, idx):
        from types import SimpleNamespace
        return SimpleNamespace(idx=idx, task='rings', n_built=0, appearance={'surface_kind': 'black'}, attempts=[{}])

    def test_redraws_until_accepted_and_reports_every_attempt(self):
        h, calls = self.hub([False, False, True])
        built = []
        def rebuild(c, attempt, hist):
            built.append(attempt); n = self.clone(c.idx); n.n_built = attempt; return n
        clones, rec = h.enforce_contrast([self.clone(0)], rebuild, log=lambda m: None)
        self.assertEqual(built, [1, 2]); self.assertTrue(rec[0]['accepted']); self.assertEqual(len(rec[0]['attempts']), 3)
        self.assertEqual(rec[0]['attempts'][0]['failing'], {3: 0.0}); self.assertEqual(rec[0]['attempts'][2]['failing'], {})

    def test_a_smaller_bound_is_honoured_and_recorded(self):
        h, calls = self.hub([False] * 10)
        built = []
        def rebuild(c, attempt, hist):
            built.append(attempt); n = self.clone(c.idx); n.n_built = attempt; return n
        clones, rec = h.enforce_contrast([self.clone(0)], rebuild, log=lambda m: None, max_tries=3)
        self.assertEqual(built, [1, 2, 3]); self.assertEqual(rec[0]['max_tries'], 3); self.assertFalse(rec[0]['accepted'])

    def test_gives_up_after_the_registered_number_of_redraws(self):
        h, calls = self.hub([False] * (C.CONTRAST_MAX_TRIES + 1))
        built = []
        def rebuild(c, attempt, hist):
            built.append(attempt); n = self.clone(c.idx); n.n_built = attempt; return n
        clones, rec = h.enforce_contrast([self.clone(0)], rebuild, log=lambda m: None)
        self.assertEqual(built, list(range(1, C.CONTRAST_MAX_TRIES + 1))); self.assertFalse(rec[0]['accepted'])
        self.assertEqual(len(rec[0]['attempts']), C.CONTRAST_MAX_TRIES + 1)


if __name__ == '__main__':
    unittest.main()
