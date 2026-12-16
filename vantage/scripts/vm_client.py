"""Parent side of the controller process."""
import os
import subprocess
import sys

from vantage.scripts.vm_controller_worker import send, receive

HERE = os.path.dirname(os.path.realpath(__file__))


class ControllerProcess:
    def __init__(self, cameras, *, inject_pick_offset=0., stderr=None):
        env = {'PATH': '/usr/bin:/bin', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
        self.p = subprocess.Popen([sys.executable, '-I', os.path.join(HERE, 'vm_controller_worker.py')], env=env, cwd='/',
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr)
        send(self.p.stdin, {'cameras': [(c.eye, c.R, c.f, c.width, c.height) for c in cameras], 'inject_pick_offset': inject_pick_offset})
        self._get()

    def _get(self):
        reply = receive(self.p.stdout)
        if reply is None:
            raise RuntimeError('controller process died (see its stderr)')
        return reply

    def step(self, eef, jaw, images):
        send(self.p.stdin, {'eef': eef, 'jaw': jaw, 'images': images})
        return self._get()

    def finish(self):
        send(self.p.stdin, {'finish': True})
        reply = self._get()
        self.p.wait(timeout=30)
        return reply
