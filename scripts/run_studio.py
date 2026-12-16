"""Serve the teleoperation studio (Gradio + three.js viewer) on localhost.

    bash scripts/run_studio.sh                 # http://127.0.0.1:7860
    bash scripts/run_studio.sh --port 7861 --host 0.0.0.0   # reachable from other devices on the network
"""
import argparse
import threading
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--host', default='127.0.0.1', help='Bind address. 0.0.0.0 exposes teleoperation to the network.')
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--device', default='cuda:0', help='Warp device for the deformable (MPM) solver')
    parser.add_argument('--no-initial-scene', action='store_true', help='Do not build the default scene at startup')
    args = parser.parse_args()
    import uvicorn
    from surgical_sim.studio.server import default_spec, mount
    from surgical_sim.studio.session import StudioSession
    session = StudioSession(device=args.device)
    app = mount(session)

    def initial():
        time.sleep(1.0)
        try:
            session.build(default_spec())
        except Exception as error:               # the UI shows the message; keep serving
            print('Initial scene failed:', error, flush=True)
    if not args.no_initial_scene:
        threading.Thread(target=initial, daemon=True, name='initial-build').start()
    print(f'Studio: http://{"localhost" if args.host in ("127.0.0.1", "0.0.0.0") else args.host}:{args.port}', flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level='warning')


if __name__ == '__main__':
    main()
