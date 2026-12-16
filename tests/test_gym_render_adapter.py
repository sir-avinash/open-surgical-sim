"""Gym rendering dispatch/lifecycle without starting Isaac or Newton."""
import unittest
from importlib import import_module
from unittest.mock import Mock,patch
import numpy as np
from surgical_sim.envs.gymnasium_adapter import SurrolEnv
from surgical_sim.rendering.factory import view_entry,create_view,VIEWS


class RenderAdapterTests(unittest.TestCase):
    def legacy(self):
        cls=type('DevNeedlePick',(),{'__module__':'surgical_sim.envs.dev_needle_pick'})
        env=cls();env.action_space=object();env.observation_space=object()
        env.close=Mock();env.reset=Mock(return_value={})
        return env

    def test_exact_revision_dispatch(self):
        for key,value in VIEWS.items():
            module,name=key.split(':')
            cls=getattr(import_module('surgical_sim.envs.'+module),name)
            self.assertEqual(view_entry(object.__new__(cls)),value)
            view_module,view_name=value.split(':')
            self.assertTrue(callable(getattr(import_module('surgical_sim.rendering.'+view_module),view_name)))
        for module in ('unrelated.dev_needle_pick','surgical_sim.envs.needle_pick'):
            obj=type('DevNeedlePick',(),{'__module__':module})()
            with self.assertRaises(NotImplementedError):view_entry(obj)

    def test_interactive_revision_collisions_and_scene_rejection(self):
        from surgical_sim.envs.pick_place_org import PickAndPlaceHaptic as Original
        from surgical_sim.envs.pick_place_full import PickAndPlaceHaptic as Full
        from surgical_sim.envs.match_board_interactive import MatchBoard as Interactive
        from surgical_sim.envs.match_board_physical import MatchBoard as RL
        from surgical_sim.envs.needle_rings_scene import NeedleRingsScene
        for cls, expected in ((Original, 'pick_place_org:PickPlaceOrgView'),
                              (Full, 'pick_place_full:PickPlaceFullView'),
                              (Interactive, 'match_board_interactive:MatchBoardInteractiveView'),
                              (RL, 'dev_match_board:DevMatchBoardView')):
            self.assertEqual(view_entry(object.__new__(cls)), expected)
        with self.assertRaises(NotImplementedError):
            view_entry(object.__new__(NeedleRingsScene))

    def test_lazy_capture_reset_and_close(self):
        env=self.legacy();frame=np.zeros((4,5,3),np.uint8);view=Mock()
        view.capture.return_value={'rgb':frame};stage=object()
        with patch('surgical_sim.envs.gymnasium_adapter.make',return_value=env) as make,patch('surgical_sim.rendering.factory.create_view',return_value=view) as factory:
            wrapped=SurrolEnv('NeedlePickRL-v0',source='dev',allow_experimental=True,render_mode='rgb_array',render_stage=stage)
            make.assert_called_once_with('NeedlePickRL-v0',source='dev',allow_experimental=True)
            factory.assert_not_called();self.assertIs(wrapped.render(),frame)
            wrapped.reset(seed=7);self.assertIs(wrapped.render(),frame)
            factory.assert_called_once_with(env,stage)
            wrapped.close();view.close.assert_called_once();env.close.assert_called_once()

    def test_unsupported_closes_environment(self):
        env=Mock()
        with patch('surgical_sim.envs.gymnasium_adapter.make',return_value=env):
            with self.assertRaises(NotImplementedError):SurrolEnv(render_mode='rgb_array')
            env.close.assert_called_once()

    def test_default_does_not_render(self):
        with patch('surgical_sim.envs.gymnasium_adapter.make',return_value=self.legacy()):
            env=SurrolEnv();self.assertIsNone(env.render());env.close()
        with self.assertRaises(ValueError):SurrolEnv(render_mode='human')

    def test_factory_forwards_explicit_stage(self):
        env=self.legacy();stage=object();module=Mock()
        with patch('surgical_sim.rendering.factory.import_module',return_value=module):
            create_view(env,stage,width=320)
            module.DevPsmExternalView.assert_called_once_with(env,stage,width=320)


if __name__=='__main__':unittest.main()
