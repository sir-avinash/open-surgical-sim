"""Stream RGB frames to an atomic MP4 artifact without retaining a frame list."""
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import numpy as np


class RgbVideo:
    def __init__(self,path,*,fps):
        self.path=Path(path)
        if self.path.suffix.lower()!='.mp4':raise ValueError('Video output must end in .mp4')
        if not math.isfinite(float(fps)) or float(fps)<=0:raise ValueError('Expected a positive frame rate')
        if self.path.exists():raise FileExistsError(self.path)
        if shutil.which('ffmpeg') is None:raise RuntimeError('ffmpeg is required for MP4 output')
        self.fps=fps;self.process=None;self.temporary=None;self.shape=None;self.frames=0;self.closed=False

    def write(self,rgb):
        if self.closed:raise RuntimeError('Video writer is closed')
        rgb=np.asarray(rgb)
        if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:raise ValueError('Expected uint8 RGB image')
        h,w,_=rgb.shape
        if min(h,w)<2 or h%2 or w%2:raise ValueError('H.264 output requires positive even image dimensions')
        if self.shape is not None and rgb.shape!=self.shape:raise ValueError('Video frame dimensions changed')
        if self.process is None:
            self.path.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=self.path.parent,suffix='.mp4',delete=False) as f:self.temporary=Path(f.name)
            self.process=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}',
                '-r',str(self.fps),'-i','pipe:0','-an','-c:v','libx264','-pix_fmt','yuv420p',str(self.temporary)],stdin=subprocess.PIPE)
            self.shape=rgb.shape
        self.process.stdin.write(np.ascontiguousarray(rgb).tobytes());self.frames+=1

    def close(self,*,commit=True):
        if self.closed:return
        self.closed=True
        try:
            if self.process is None:
                if commit:raise ValueError('Cannot publish a video with no frames')
                return
            try:self.process.stdin.close()
            finally:status=self.process.wait()
            if commit:
                if status:raise RuntimeError(f'Video encoder exited with status {status}')
                # Hard-link publication refuses to replace an existing destination.
                self.path.hardlink_to(self.temporary)
        finally:
            if self.temporary is not None:self.temporary.unlink(missing_ok=True)
