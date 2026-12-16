"""Gradio control panel + FastAPI streaming endpoints for the teleoperation studio.

Routes (all same-origin so the embedded viewer needs no CORS):
  /                    Gradio app: scene builder, options, live readouts, embedded viewer
  /studio/viewer       three.js viewer page (embedded as an iframe by the Gradio page)
  /studio/scene        binary scene geometry for the current generation
  /studio/frame        long-poll binary frame stream (body poses, deformable meshes, contacts, forces)
  /studio/input        POST teleoperation messages
  /studio/status       JSON build/run status
"""
import asyncio
import threading
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .catalog import (ASSETS, DEFAULT_SCENE, INSTRUMENTS, MATERIALS, SCENES, SCOPES, SLOTS)
from .rig import PlacedAsset, SceneSpec
from .session import StudioSession

STATIC = Path(__file__).parent / 'static'
NONE = 'none'
CSS = """
.gradio-container { max-width: 100% !important; padding: 8px 14px !important; overflow: visible !important; }
#studio-row { align-items: flex-start !important; }
#viewer-col { position: sticky; top: 6px; max-height: calc(100vh - 12px); overflow-y: auto; }
#viewer-frame iframe { width: 100%; height: 76vh; min-height: 480px; border: 1px solid #263140; border-radius: 10px; background: #0b0f15; }
.slot-row { gap: 6px !important; align-items: end; }
.slot-group { margin-bottom: 4px; }
.small-note { color: #8b97a7; font-size: 12px; }
"""
# Gradio selects its dark palette from the __theme query parameter; apply it once, then keep the URL clean.
HEAD = ("<style>body{background:#0b0f15}</style>"
        "<script>if(!new URLSearchParams(location.search).has('__theme')){const u=new URL(location.href);"
        "u.searchParams.set('__theme','dark');location.replace(u.toString());}</script>")
DARK_JS = None


def create_app(session):
    app = FastAPI(title='Surgical teleop studio')

    @app.get('/studio/viewer')
    def viewer():
        return FileResponse(STATIC / 'viewer.html', headers={'Cache-Control': 'no-store'})

    @app.get('/studio/scene')
    def scene():
        if not session.scene_blob:
            return Response(status_code=404)
        return Response(session.scene_blob, media_type='application/octet-stream', headers={'Cache-Control': 'no-store'})

    @app.get('/studio/frame')
    async def frame(since: int = 0):
        frame_id, blob = await asyncio.to_thread(session.wait_frame, since, 1.0)
        if frame_id <= since or not blob:
            return Response(status_code=204)
        return Response(blob, media_type='application/octet-stream', headers={'X-Frame-Id': str(frame_id), 'Cache-Control': 'no-store'})

    @app.post('/studio/input')
    async def send_input(request: Request):
        try:
            message = await request.json()
        except ValueError:
            return JSONResponse({'ok': False, 'error': 'body must be JSON'}, status_code=400)
        if not isinstance(message, dict):
            return JSONResponse({'ok': False, 'error': 'body must be a JSON object'}, status_code=400)
        try:
            session.submit(message)
        except (TypeError, ValueError) as error:
            return JSONResponse({'ok': False, 'error': str(error)}, status_code=400)
        return JSONResponse({'ok': True})

    @app.get('/studio/status')
    def status():
        return JSONResponse(session.status_dict())

    app.mount('/studio/static', StaticFiles(directory=STATIC), name='studio-static')
    return app


def asset_dropdown_choices():
    return [('(empty)', NONE)] + [(a.label, a.key) for a in ASSETS.values()]


def material_dropdown_choices(asset_key):
    asset = ASSETS.get(asset_key)
    if asset is None or not asset.deformable:
        return [(MATERIALS['rigid'].label, 'rigid')]
    return [(m.label, m.key) for m in MATERIALS.values()]


def preset_slots(name):
    """Slot values for a preset: [asset, material, x, y, pin] * SLOTS."""
    entries = SCENES.get(name, [])
    values = []
    for n in range(SLOTS):
        if n < len(entries):
            key, material, x, y, *rest = entries[n]
            values += [key, material, x, y, rest[0] if rest else 'none']
        else:
            values += [NONE, 'rigid', 0., 0., 'none']
    return values


def default_spec():
    entries = SCENES[DEFAULT_SCENE]
    return SceneSpec(instrument='needle_driver', arms=2, scope='ecm_0',
                     assets=[PlacedAsset(key, material, x, y, pin=(rest[0] if rest else 'none')) for key, material, x, y, *rest in entries])


def build_ui(session):
    import gradio as gr
    material_notes = '\n'.join(f'- **{m.label}** - {m.description}' for m in MATERIALS.values())
    scope_notes = '\n'.join(f'- **{s.label}** - {s.description or "Fixed view."}' for s in SCOPES.values())
    with gr.Blocks(title='Surgical teleop studio') as demo:
        gr.Markdown('## Surgical teleoperation studio\nBuild a scene, then teleoperate it in the viewer. '
                    'Click the viewer, then press **H** for the controls. Forces are in simulation newtons '
                    '(the scene is the repository\'s 5x scaled world).')
        with gr.Row(elem_id='studio-row'):
            with gr.Column(scale=2, min_width=420):
                with gr.Tabs():
                    with gr.Tab('Scene'):
                        preset = gr.Dropdown(list(SCENES), value=DEFAULT_SCENE, label='Preset scene')
                        instrument = gr.Dropdown([(i.label, i.key) for i in INSTRUMENTS.values()], value='needle_driver', label='Instrument')
                        arms = gr.Radio([1, 2], value=2, label='Instrument arms')
                        scope = gr.Dropdown([(s.label, s.key) for s in SCOPES.values()], value='ecm_0', label='Scope')
                        build = gr.Button('Build / apply scene', variant='primary')
                        status = gr.Textbox(label='Build status', interactive=False, value=session.message)
                        gr.Markdown('**Assets on the table** (positions are metres from the work-area centre; the deformable area is 0.56 m wide)')
                        slots, rows = [], []
                        initial = preset_slots(DEFAULT_SCENE)
                        for n in range(SLOTS):
                            with gr.Group(elem_classes='slot-group'):
                                with gr.Row(elem_classes='slot-row'):
                                    a = gr.Dropdown(asset_dropdown_choices(), value=initial[5 * n], label=f'Asset {n + 1}', scale=3)
                                    m = gr.Dropdown(material_dropdown_choices(initial[5 * n]), value=initial[5 * n + 1], label='Material', scale=3)
                                with gr.Row(elem_classes='slot-row'):
                                    x = gr.Number(value=initial[5 * n + 2], label='x (m)', scale=1, min_width=70, minimum=-.3, maximum=.3, step=.01)
                                    y = gr.Number(value=initial[5 * n + 3], label='y (m)', scale=1, min_width=70, minimum=-.3, maximum=.3, step=.01)
                                    pin = gr.Dropdown([('free', 'none'), ('pin left', 'left'), ('pin right', 'right'), ('pin both', 'both')],
                                                      value=initial[5 * n + 4], label='Anchor', scale=2, min_width=110)
                            a.change(lambda key: gr.update(choices=material_dropdown_choices(key),
                                                           value=(ASSETS[key].default_material if key in ASSETS else 'rigid')), a, m)
                            slots += [a, m, x, y, pin]
                        preset.change(preset_slots, preset, slots)
                    with gr.Tab('Teleop options'):
                        speed = gr.Slider(.2, 3., value=1., step=.1, label='Instrument speed')
                        time_scale = gr.Slider(.1, 1.5, value=1., step=.05, label='Simulation time scale (1 = real time)')
                        compliance = gr.Slider(0., 1.5, value=.2, step=.05, label='Tool compliance (cm of yield per newton of tissue push-back; 0 = rigid)')
                        jaw = gr.Slider(.02, 2., value=.25, step=.01, label='Jaw grip torque limit (N*m; the source value is 2, which crushes soft tissue)')
                        two_way = gr.Checkbox(value=True, label='Two-way tissue coupling (tissue pushes back on the instrument and rigid assets)')
                        with gr.Row():
                            pause = gr.Button('Pause / resume')
                            reset_tissue = gr.Button('Reset tissue')
                            reset_arms = gr.Button('Reset arms')
                        gr.Markdown('Reset tissue restores every deformable particle to its rest state (undoes plastic flow and tears).')
                    with gr.Tab('About the models'):
                        gr.Markdown('### Materials\n' + material_notes + '\n\n### Scopes\n' + scope_notes +
                                    '\n\n### Limits\n- Tearing is a continuum-damage model on a background grid, not a fracture simulation: '
                                    'a tear is a band of failed material about one grid cell (6.7 mm) wide.\n'
                                    '- Deformables do not collide with the table edges or each other beyond sharing the grid.\n'
                                    '- A browser has no haptic device: force is shown as arrows and meters, and as gamepad rumble or phone vibration '
                                    '(press N in the viewer).')
            with gr.Column(scale=5, elem_id='viewer-col'):
                gr.HTML('<iframe id="studio-viewer" src="/studio/viewer" allow="gamepad"></iframe>', elem_id='viewer-frame', padding=False)
                with gr.Row():
                    tools_df = gr.Dataframe(headers=['arm', 'tip x', 'tip y', 'tip z', 'lag cm', 'jaw open %', 'jaw torque N*m', 'rigid N', 'tissue net N', 'squeeze N'],
                                            label='Instruments', interactive=False, wrap=True)
                    assets_df = gr.Dataframe(headers=['deformable asset', 'particles', 'max stretch', 'mean stretch', 'torn %'],
                                             label='Deformable state', interactive=False, wrap=True)
                with gr.Row():
                    contacts_df = gr.Dataframe(headers=['body A', 'body B', 'normal N', 'tangential N', 'x', 'y', 'z'],
                                               label='Rigid contacts (detected, averaged over the last frame)', interactive=False, wrap=True)
                    tissue_df = gr.Dataframe(headers=['collider', 'force N', 'contact nodes', 'x', 'y', 'z'],
                                             label='Tissue contact forces on instrument and asset colliders', interactive=False, wrap=True)
        timer = gr.Timer(.4)

        def on_build(instrument_key, arm_count, scope_key, jaw_limit, *flat):
            placed = []
            for n in range(SLOTS):
                key, material, x, y, pin = flat[5 * n: 5 * n + 5]
                if not key or key == NONE:
                    continue
                placed.append(PlacedAsset(key, material or 'rigid', float(x or 0.), float(y or 0.), pin=pin or 'none'))
            spec = SceneSpec(instrument=instrument_key, arms=int(arm_count), scope=scope_key, assets=placed,
                             jaw_torque_limit=float(jaw_limit))
            try:
                session.build(spec)
                return 'Ready: ' + session.message
            except Exception as error:
                return f'Build failed - {type(error).__name__}: {error}'

        build.click(on_build, [instrument, arms, scope, jaw] + slots, status, concurrency_limit=1)
        speed.change(lambda v: session.set_option(speed=float(v)), speed, None)
        time_scale.change(lambda v: session.set_option(time_scale=float(v)), time_scale, None)
        two_way.change(lambda v: session.set_option(two_way=bool(v)), two_way, None)
        compliance.release(lambda v: session.set_option(compliance=float(v) / 100.), compliance, None)
        jaw.release(lambda v: session.set_option(jaw_torque=float(v)), jaw, None)
        pause.click(lambda: session.submit({'actions': ['toggle_pause']}), None, None)
        reset_tissue.click(lambda: session.submit({'actions': ['reset_tissue']}), None, None)
        reset_arms.click(lambda: session.submit({'actions': ['reset_arms']}), None, None)

        def refresh():
            h = session.last_header
            status_text = session.message if session.status != 'running' else gr.skip()
            if not h:
                return [gr.skip(), gr.skip(), gr.skip(), gr.skip(), status_text]
            tools = [[f'Arm {t["index"] + 1}', *(round(v, 3) for v in t['tip']), round(t['lag'] * 100, 1), round(t['open'] * 100),
                      round(abs(t['jaw_torque']), 2), round(t['rigid_force'], 2), round(t['tissue_force'], 2), round(t['pinch'], 2)] for t in h['tools']]
            assets = [[a['name'], a['particles'], round(a['max_stretch'], 2), round(a['mean_stretch'], 3), round(100 * a['damaged'], 2)]
                      for a in h['assets']]
            contacts = [[c['a'], c['b'], round(c['normal'], 3), round(c['tangential'], 3), *(round(v, 3) for v in c['point'])]
                        for c in h['contacts'] if c['normal'] > 0.01][:12]
            tissue = [[t['collider'], round(t['magnitude'], 3), t['nodes'], *(round(v, 3) for v in t['point'])] for t in h['tissue']][:12]
            return [tools, assets, contacts, tissue, status_text]

        timer.tick(refresh, None, [tools_df, assets_df, contacts_df, tissue_df, status], show_progress='hidden')
    return demo


def mount(session):
    import gradio as gr
    app = create_app(session)
    demo = build_ui(session)
    return gr.mount_gradio_app(app, demo, path='/', theme=gr.themes.Base(primary_hue='sky', neutral_hue='slate'),
                               css=CSS, head=HEAD, js=DARK_JS, ssr_mode=False)
