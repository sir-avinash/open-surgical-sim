"""CPU integration checks: real MP4 encoder with a simulated camera/app boundary."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
import numpy as np
from surgical_sim.cli import main


class RolloutVideoCliTests(unittest.TestCase):
    def run_video(self,directory,*,capture_error=False,task_success=True):
        path=Path(directory)/'rollout.mp4'
        obs={'observation':np.zeros(1)}
        env=SimpleNamespace(max_episode_steps=2,action_space=SimpleNamespace(shape=(3,)),
            _get_obs=lambda:obs,reset=Mock(return_value=obs),close=Mock(),
            step=Mock(side_effect=[(obs,-1,False,{'is_success':False}),(obs,0 if task_success else -1,True,{'is_success':task_success})]),
            get_oracle_action=lambda obs:np.zeros(3))
        frame={'rgb':np.zeros((16,24,3),np.uint8)}
        view=Mock();view.capture.side_effect=[frame,RuntimeError('capture failed')] if capture_error else [frame]*3
        app=Mock();output=io.StringIO();errors=io.StringIO()
        with patch('sys.argv',['surgical-sim','rollout','ECMReach-v0','--video',str(path)]), \
             patch('surgical_sim.cli._start_rollout_app',return_value=app), \
             patch('surgical_sim.envs.make',return_value=env), \
             patch('surgical_sim.rendering.factory.create_view',return_value=view), \
             contextlib.redirect_stdout(output),contextlib.redirect_stderr(errors):
            if capture_error:
                with self.assertRaisesRegex(RuntimeError,'capture failed'):main()
            elif not task_success:
                with self.assertRaises(SystemExit) as caught:main()
                self.assertEqual(caught.exception.code,1)
                self.assertEqual(errors.getvalue(),'')
            else:main()
        env.close.assert_called_once();view.close.assert_called_once()
        app.close.assert_called_once_with(exit_code=int(capture_error or not task_success))
        return path,output.getvalue()

    def test_records_initial_and_action_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            path,output=self.run_video(directory)
            report=json.loads(output)
            self.assertTrue(path.is_file());self.assertTrue(report['success'])
            self.assertEqual(report['video_frames'],3);self.assertEqual(report['video_fps'],10)
            self.assertEqual(report['video'],str(path))

    def test_capture_failure_discards_partial_movie_and_closes_resources(self):
        with tempfile.TemporaryDirectory() as directory:
            path,output=self.run_video(directory,capture_error=True)
            self.assertFalse(path.exists());self.assertEqual(output,'')
            self.assertEqual(list(Path(directory).iterdir()),[])

    def test_task_failure_keeps_movie_without_crash_traceback(self):
        with tempfile.TemporaryDirectory() as directory:
            path,output=self.run_video(directory,task_success=False)
            report=json.loads(output)
            self.assertTrue(path.is_file());self.assertFalse(report['success'])
            self.assertTrue(report['horizon_completed'])
            self.assertIsNone(report['first_success_step'])
            self.assertEqual(report['video_frames'],3)


if __name__=='__main__':unittest.main()
