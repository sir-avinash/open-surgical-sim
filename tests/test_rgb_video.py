import json
from pathlib import Path
import subprocess
import tempfile
import unittest
import numpy as np
from surgical_sim.rendering.video import RgbVideo


class VideoTests(unittest.TestCase):
    def test_encoded_frames_and_atomic_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'clip.mp4';video=RgbVideo(path,fps=5)
            video.write(np.full((16,24,3),40,np.uint8));video.write(np.full((16,24,3),200,np.uint8))
            self.assertFalse(path.exists());video.close();video.close()
            stream=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(path)]))['streams'][0]
            self.assertEqual((stream['width'],stream['height'],stream['nb_frames']),(24,16,'2'))
            self.assertEqual(stream['avg_frame_rate'],'5/1')
            with self.assertRaises(FileExistsError):RgbVideo(path,fps=5)
            with self.assertRaises(RuntimeError):video.write(np.zeros((16,24,3),np.uint8))

    def test_abort_and_invalid_frames_never_publish(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'clip.mp4';video=RgbVideo(path,fps=5)
            with self.assertRaises(ValueError):video.write(np.zeros((16,24,3)))
            video.write(np.zeros((16,24,3),np.uint8))
            with self.assertRaises(ValueError):video.write(np.zeros((18,24,3),np.uint8))
            video.close(commit=False);self.assertEqual(list(Path(directory).iterdir()),[])
            empty=RgbVideo(path,fps=5)
            with self.assertRaises(ValueError):empty.close()
            self.assertFalse(path.exists())

    def test_publication_race_preserves_existing_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'clip.mp4';video=RgbVideo(path,fps=5)
            video.write(np.zeros((16,24,3),np.uint8))
            path.write_bytes(b'another writer')
            with self.assertRaises(FileExistsError):video.close()
            self.assertEqual(path.read_bytes(),b'another writer')
            self.assertEqual(list(Path(directory).iterdir()),[path])


if __name__=='__main__':unittest.main()
