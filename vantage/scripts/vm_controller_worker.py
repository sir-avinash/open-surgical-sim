"""The controller's own process. Reads observations on stdin, writes commands on stdout (pickle frames).

Isolation: started with `python -I` and a minimal environment; the package is imported as top-level `visuomotor`
(never `surgical_sim` or `vantage`); an audit hook refuses simulator imports, file access outside the Python installation and
the package itself, sockets and subprocesses. The parent sends only the fields of the input contract.
"""
import os
import pickle
import struct
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
PACKAGE_PARENT = os.path.realpath(os.path.join(HERE, '..'))     # the `vantage` directory: `visuomotor` is imported as a top-level package from it
FORBIDDEN_MODULES = ('surgical_sim', 'vantage', 'newton', 'warp', 'pxr', 'omni', 'isaacsim', 'carb', 'mujoco', 'mujoco_warp', 'torch', 'pybullet')
ALLOWED_READ = tuple(os.path.realpath(p) for p in (sys.prefix, sys.base_prefix, os.path.join(PACKAGE_PARENT, 'visuomotor'),
                                                   '/proc', '/sys', '/dev', '/usr/lib', '/usr/share', '/etc'))


def send(stream, obj):
    data = pickle.dumps(obj, protocol=4)
    stream.write(struct.pack('<Q', len(data)) + data)
    stream.flush()


def receive(stream):
    head = stream.read(8)
    if len(head) < 8:
        return None
    return pickle.loads(stream.read(struct.unpack('<Q', head)[0]))


def guard(violations):
    def hook(event, args):
        bad = None
        if event == 'import' and args[0].split('.')[0] in FORBIDDEN_MODULES:
            bad = f'import {args[0]}'
        elif event == 'open' and isinstance(args[0], (str, bytes)):
            path = os.path.realpath(os.fsdecode(args[0]))
            mode, flags = args[1], args[2]
            writing = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or bool(flags & (os.O_WRONLY | os.O_RDWR))
            if writing and not path.startswith('/dev'):
                bad = f'write {path}'
            elif not any(path == a or path.startswith(a + os.sep) for a in ALLOWED_READ):
                bad = f'read {path}'
        elif event in ('socket.connect', 'socket.bind', 'subprocess.Popen', 'os.system', 'os.exec', 'os.posix_spawn'):
            bad = event
        if bad:
            violations.append(bad)
            raise PermissionError(f'controller sandbox: {bad}')
    sys.addaudithook(hook)


def main():
    out = os.fdopen(os.dup(1), 'wb')
    os.dup2(2, 1)                      # anything printed goes to stderr, never into the protocol
    inp = sys.stdin.buffer
    sys.dont_write_bytecode = True
    sys.path.insert(0, PACKAGE_PARENT)
    violations = []
    guard(violations)
    from visuomotor.controller import Controller
    from visuomotor.rig import Camera
    init = receive(inp)
    controller = Controller([Camera(*c) for c in init['cameras']], inject_pick_offset=init.get('inject_pick_offset', 0.))
    send(out, {'ready': True})
    while True:
        msg = receive(inp)
        if msg is None:
            return
        if msg.get('finish'):
            send(out, {'log': controller.log, 'timing': controller.timing, 'violations': violations,
                       'forbidden_loaded': sorted(m for m in sys.modules if m.split('.')[0] in FORBIDDEN_MODULES)})
            return
        send(out, controller.step({'eef': msg['eef'], 'jaw': msg['jaw'], 'images': msg['images']}))


if __name__ == '__main__':
    main()
