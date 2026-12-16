import * as THREE from 'three';
import { OrbitControls } from '/studio/static/vendor/OrbitControls.js';

const $ = (id) => document.getElementById(id);
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const MATERIAL_COLORS = { tissue: 0xd9777a, gel: 0x6ec6c1, rubber: 0x4a525b, dough: 0xe8d3a2, membrane: 0xe39a9a, rigid: 0xc9c9c9 };
const ARM_COLORS = [0x38bdf8, 0xfb923c];

// ---------------------------------------------------------------- decoding
function decode(buffer) {
  const view = new DataView(buffer);
  if (view.getUint32(0, true) !== 0x31524653) throw new Error('bad packet');
  const n = view.getUint32(4, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, n)));
  const base = 8 + n;
  const types = { float32: Float32Array, uint32: Uint32Array, int32: Int32Array, float64: Float64Array };
  const arrays = header.arrays.map((a) => new types[a.dtype](buffer, base + a.offset, a.shape.reduce((x, y) => x * y, 1)));
  return { header, arrays };
}

// ---------------------------------------------------------------- three setup
const canvas = $('gl');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b0f15);
THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
const camera = new THREE.PerspectiveCamera(42, 1, 0.05, 80);
camera.up.set(0, 0, 1);
camera.position.set(4.0, -2.1, 4.55);
const controls = new OrbitControls(camera, canvas);
controls.target.set(2.7, 0, 3.4);
controls.mouseButtons = { LEFT: -1, MIDDLE: THREE.MOUSE.PAN, RIGHT: THREE.MOUSE.ROTATE };
controls.touches = { ONE: -1, TWO: THREE.TOUCH.DOLLY_ROTATE };
controls.enableDamping = true;
controls.dampingFactor = 0.12;
controls.update();
const scopeCamera = new THREE.PerspectiveCamera(60, 4 / 3, 0.02, 60);
scopeCamera.up.set(0, 0, 1);

scene.add(new THREE.HemisphereLight(0xdfe9ff, 0x303a48, 0.85));
const sun = new THREE.DirectionalLight(0xffffff, 1.5);
sun.position.set(4.8, -3.2, 9);
sun.target.position.set(2.7, 0, 3.4);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -2.6, right: 2.6, top: 2.6, bottom: -2.6, near: 1, far: 20 });
sun.shadow.bias = -0.0004;
scene.add(sun, sun.target);
const fill = new THREE.DirectionalLight(0x9fc2ff, 0.45);
fill.position.set(-2, 4, 5);
scene.add(fill);
const floor = new THREE.Mesh(new THREE.PlaneGeometry(40, 40), new THREE.MeshStandardMaterial({ color: 0x10151d, roughness: 1 }));
floor.position.z = -0.002;
floor.receiveShadow = true;
scene.add(floor);
const grid = new THREE.GridHelper(20, 40, 0x1f2a38, 0x172030);
grid.rotation.x = Math.PI / 2;
grid.position.set(2.75, 0, 0);
scene.add(grid);

// ---------------------------------------------------------------- state
const S = {
  gen: -1, info: null, bodies: [], frameId: 0, frame: null, deform: new Map(), arrows: [], tools: [],
  sel: 0, grip: [], latched: [], keys: new Set(), drag: null, strain: true, arrows_on: true, swap: false,
  haptics: false, lastSent: '', lastSentAt: 0, zNudge: 0, hudAt: 0, buildMessage: '', pointer: new THREE.Vector2(),
};
window.__studio = S;
const materialCache = new Map();
const rootGroup = new THREE.Group();
scene.add(rootGroup);

function steel(color, body) {
  const key = color + body;
  if (!materialCache.has(key)) {
    const arm = /^psm2?\//.test(body) || /^ecm\//.test(body);
    materialCache.set(key, new THREE.MeshStandardMaterial({ color, roughness: arm ? 0.38 : 0.62, metalness: arm ? 0.55 : 0.05 }));
  }
  return materialCache.get(key);
}

function disposeScene() {
  rootGroup.traverse((o) => { if (o.geometry && !o.userData.shared) o.geometry.dispose(); });
  rootGroup.clear();
  for (const d of S.deform.values()) { d.mesh.geometry.dispose(); d.mesh.material.dispose(); }
  S.deform.clear();
  S.bodies = [];
  S.arrows.forEach((a) => scene.remove(a));
  S.arrows = [];
  S.tools.forEach((t) => { scene.remove(t.ghost); scene.remove(t.tip); scene.remove(t.line); });
  S.tools = [];
}

// ---------------------------------------------------------------- scene load
async function loadScene() {
  const response = await fetch('/studio/scene', { cache: 'no-store' });
  if (!response.ok) throw new Error('no scene');
  const { header, arrays } = decode(await response.arrayBuffer());
  disposeScene();
  S.info = header;
  S.gen = header.generation;
  S.bodies = header.bodies.map(() => { const g = new THREE.Group(); rootGroup.add(g); return g; });
  const meshGeoms = [];
  for (let i = 0; i < header.meshes; i++) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(arrays[2 * i], 3));
    geometry.setIndex(new THREE.BufferAttribute(arrays[2 * i + 1], 1));
    geometry.computeVertexNormals();
    geometry.userData.shared = true;
    meshGeoms.push(geometry);
  }
  const owner = new Map();
  for (const shape of header.shapes) {
    const name = shape.body >= 0 ? header.bodies[shape.body] : 'world';
    const material = steel(new THREE.Color(...shape.color).getHex(), name);
    let object = null;
    if (shape.type === 'box') object = new THREE.Mesh(new THREE.BoxGeometry(...shape.size), material);
    else if (shape.type === 'sphere') object = new THREE.Mesh(new THREE.SphereGeometry(shape.radius, 24, 16), material);
    else if (shape.type === 'capsule' || shape.type === 'cylinder') {
      const geometry = shape.type === 'capsule' ? new THREE.CapsuleGeometry(shape.radius, shape.half * 2, 8, 16)
        : new THREE.CylinderGeometry(shape.radius, shape.radius, shape.half * 2, 24);
      geometry.rotateX(Math.PI / 2);
      object = new THREE.Mesh(geometry, material);
    } else if (shape.type === 'mesh') {
      object = new THREE.Mesh(meshGeoms[shape.mesh], material);
      object.scale.set(...shape.scale);
    }
    if (!object) continue;
    object.position.set(...shape.pos);
    object.quaternion.set(...shape.quat);
    object.castShadow = object.receiveShadow = true;
    (shape.body >= 0 ? S.bodies[shape.body] : rootGroup).add(object);
  }
  // Deformable surfaces: preallocated, grown on demand.
  const info = header.deformable_info || [];
  for (const d of info) {
    const geometry = new THREE.BufferGeometry();
    const material = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.55, metalness: 0.02, side: THREE.DoubleSide,
      transparent: d.material === 'gel', opacity: d.material === 'gel' ? 0.82 : 1 });
    const mesh = new THREE.Mesh(geometry, material);
    mesh.castShadow = mesh.receiveShadow = true;
    mesh.frustumCulled = false;
    mesh.visible = false;
    scene.add(mesh);
    S.deform.set(d.name, { mesh, material: d.material, base: new THREE.Color(MATERIAL_COLORS[d.material] || 0xcccccc), cap: 0, icap: 0 });
  }
  for (let i = 0; i < header.arms; i++) {
    const color = ARM_COLORS[i % 2];
    const ghost = new THREE.Mesh(new THREE.SphereGeometry(0.035, 16, 12), new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.35, depthTest: false }));
    const tip = new THREE.Mesh(new THREE.RingGeometry(0.05, 0.065, 32), new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide, depthTest: false, transparent: true, opacity: 0.9 }));
    const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]), new THREE.LineBasicMaterial({ color, depthTest: false }));
    ghost.renderOrder = tip.renderOrder = line.renderOrder = 10;
    scene.add(ghost, tip, line);
    S.tools.push({ ghost, tip, line });
  }
  for (let i = 0; i < 28; i++) {
    const arrow = new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(), 0.2, 0xffaa33, 0.07, 0.05);
    arrow.visible = false;
    arrow.line.material.depthTest = arrow.cone.material.depthTest = false;
    arrow.renderOrder = 11;
    scene.add(arrow);
    S.arrows.push(arrow);
  }
  S.grip = new Array(header.arms).fill(true);
  S.latched = new Array(header.arms).fill(false);
  S.sel = Math.min(S.sel, header.arms - 1);
  $('inset-label').textContent = `Endoscope - ${header.scope_label || header.scope}`;
  $('inset-frame').style.display = 'block';
}

// ---------------------------------------------------------------- frame apply
const heat = (t) => {
  t = clamp(t, 0, 1);
  const stops = [[0.18, 0.36, 0.92], [0.2, 0.8, 0.55], [0.98, 0.86, 0.25], [0.95, 0.25, 0.2]];
  const x = t * 3, i = Math.min(2, Math.floor(x)), f = x - i;
  return stops[i].map((a, k) => a + (stops[i + 1][k] - a) * f);
};

function updateDeform(name, verts, faces, normals, strain, torn, fixed, nv, nf) {
  const d = S.deform.get(name);
  if (!d) return;
  const g = d.mesh.geometry;
  if (nv > d.cap) {
    d.cap = Math.ceil(nv * 1.4);
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(d.cap * 3), 3).setUsage(THREE.DynamicDrawUsage));
    g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(d.cap * 3), 3).setUsage(THREE.DynamicDrawUsage));
    g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(d.cap * 3), 3).setUsage(THREE.DynamicDrawUsage));
  }
  if (nf * 3 > d.icap) {
    d.icap = Math.ceil(nf * 3 * 1.4);
    g.setIndex(new THREE.BufferAttribute(new Uint32Array(d.icap), 1).setUsage(THREE.DynamicDrawUsage));
  }
  g.attributes.position.array.set(verts);
  g.attributes.normal.array.set(normals);
  g.index.array.set(faces);
  const color = g.attributes.color.array;
  d.last = { strain: strain.slice(), torn: torn.slice(), fixed: fixed.slice(), nv };
  paintDeform(d, color);
  g.setDrawRange(0, nf * 3);
  g.index.needsUpdate = g.attributes.position.needsUpdate = g.attributes.normal.needsUpdate = g.attributes.color.needsUpdate = true;
  d.mesh.visible = nv > 0;
}

function paintDeform(d, color) {
  const { strain, torn, fixed, nv } = d.last;
  const base = d.base;
  for (let i = 0; i < nv; i++) {
    let r = base.r, g = base.g, b = base.b;
    if (S.strain) {
      const h = heat(strain[i] / 0.55);
      const w = clamp(strain[i] / 0.08, 0, 1) * 0.85;
      r += (h[0] - r) * w; g += (h[1] - g) * w; b += (h[2] - b) * w;
    }
    const t = clamp(torn[i] * 1.6, 0, 1);
    if (t > 0) { r += (0.28 - r) * t; g += (0.02 - g) * t; b += (0.03 - b) * t; }
    const f = clamp(fixed[i] * 1.5, 0, 1);
    if (f > 0) { r += (0.42 - r) * f; g += (0.48 - g) * f; b += (0.58 - b) * f; }
    color[3 * i] = r; color[3 * i + 1] = g; color[3 * i + 2] = b;
  }
}

function applyFrame({ header, arrays }) {
  S.frame = header;
  const poses = arrays[0];
  for (let i = 0; i < S.bodies.length; i++) {
    const o = 7 * i, g = S.bodies[i];
    g.position.set(poses[o], poses[o + 1], poses[o + 2]);
    g.quaternion.set(poses[o + 3], poses[o + 4], poses[o + 5], poses[o + 6]);
  }
  if (header.meshes) {
    let cursor = 1;
    for (const m of header.meshes) {
      if (!m.vertices) { const d = S.deform.get(m.name); if (d) d.mesh.visible = false; continue; }
      updateDeform(m.name, arrays[cursor], arrays[cursor + 1], arrays[cursor + 2], arrays[cursor + 3], arrays[cursor + 4], arrays[cursor + 5], m.vertices, m.faces);
      cursor += 6;
    }
  }
  const sc = header.scope;
  scopeCamera.position.set(...sc.eye);
  scopeCamera.up.set(...sc.up);
  scopeCamera.lookAt(...sc.target);
  scopeCamera.fov = sc.fov;
  scopeCamera.updateProjectionMatrix();
  header.tools.forEach((t, i) => {
    const v = S.tools[i];
    if (!v) return;
    v.ghost.position.set(...t.target);
    v.tip.position.set(...t.tip);
    v.tip.lookAt(camera.position);
    const pos = v.line.geometry.attributes.position;
    pos.setXYZ(0, ...t.tip); pos.setXYZ(1, ...t.target); pos.needsUpdate = true;
    v.ghost.visible = v.line.visible = t.lag > 0.004 || S.drag !== null;
    v.tip.material.opacity = i === S.sel ? 0.95 : 0.4;
  });
  updateArrows(header);
  haptics(header);
}

function forceColor(f) { const c = new THREE.Color(); c.setHSL(clamp(0.12 - f * 0.012, 0, 0.12), 1, 0.55); return c; }

function updateArrows(header) {
  let n = 0;
  const place = (point, dir, force, color) => {
    if (n >= S.arrows.length) return;
    const a = S.arrows[n++];
    const d = new THREE.Vector3(...dir);
    if (d.lengthSq() < 1e-9) return;
    a.visible = S.arrows_on;
    a.position.set(...point);
    a.setDirection(d.normalize());
    a.setLength(0.08 + 0.12 * Math.log1p(force), 0.07, 0.05);
    a.setColor(color);
  };
  const interesting = (c) => !(c.a.startsWith('table') && c.b === 'world') && c.normal > 0.05;
  for (const c of header.contacts.filter(interesting).slice(0, 12)) place(c.point, c.direction, c.normal, forceColor(c.normal));
  for (const t of header.tissue.slice(0, 10)) place(t.point, t.force, t.magnitude, forceColor(t.magnitude * 2).offsetHSL(0.5, 0, 0));
  for (let i = n; i < S.arrows.length; i++) S.arrows[i].visible = false;
}

// ---------------------------------------------------------------- HUD
function friendly(name) {
  if (name === 'world') return 'ground';
  let m;
  if ((m = name.match(/^(psm2?)\/psm2?_tool_gripper(\d)_link/))) return `Arm${m[1] === 'psm' ? 1 : 2} jaw ${m[2] === '1' ? 'A' : 'B'}`;
  if ((m = name.match(/^(psm2?)\/psm2?_tool_pitch_link/))) return `Arm${m[1] === 'psm' ? 1 : 2} wrist`;
  if ((m = name.match(/^(psm2?)\//))) return `Arm${m[1] === 'psm' ? 1 : 2} body`;
  if ((m = name.match(/^asset\d+_([^/]+)/))) return m[1].replace(/_/g, ' ');
  if (name.startsWith('table')) return 'table';
  if (name.startsWith('ecm')) return 'scope arm';
  return name.split('/')[0];
}
const forceBar = (f, full) => `<div class="bar ${f > full * 0.7 ? 'max' : f > full * 0.35 ? 'hot' : ''}"><i style="width:${clamp(Math.sqrt(f / full), 0, 1) * 100}%"></i></div>`;

function updateHud(now) {
  if (!S.frame || now - S.hudAt < 90) return;
  S.hudAt = now;
  const f = S.frame;
  $('hud-tools').innerHTML = '<h4>Instruments</h4>' + f.tools.map((t, i) => {
    const total = t.rigid_force + t.tissue_force;
    return `<div class="tool ${i === S.sel ? 'sel' : ''}"><div class="name">Arm ${i + 1} ${i === S.sel ? '&#9654; controlling' : ''}${t.reachable ? '' : ' <span class="bad">out of reach</span>'}</div>
      <div class="row"><span class="k">tip x y z</span><span>${t.tip.map((v) => v.toFixed(2)).join('  ')}</span></div>
      <div class="row"><span class="k">yield (target to tip)</span><span>${(t.lag * 100).toFixed(1)} cm</span></div>
      <div class="row"><span class="k">jaw ${S.info.instrument === 'probe' ? '(locked)' : 'open'}</span><span>${(t.open * 100).toFixed(0)}%  &middot; torque ${Math.abs(t.jaw_torque).toFixed(2)} N&middot;m</span></div>
      <div class="row"><span class="k">net contact force</span><span><b>${total.toFixed(2)} N</b> <span class="dim">(rigid ${t.rigid_force.toFixed(1)} / tissue ${t.tissue_force.toFixed(1)})</span></span></div>${forceBar(total, 40)}
      <div class="row"><span class="k">jaw squeeze on tissue</span><span>${t.pinch.toFixed(2)} N</span></div></div>`;
  }).join('');
  const rows = f.contacts.filter((c) => !(c.a.startsWith('table') && c.b === 'world') && c.normal > 0.02).slice(0, 7).map((c) =>
    `<div class="contact"><span>${friendly(c.a)} &harr; ${friendly(c.b)}</span><span>${c.normal.toFixed(2)} N</span>${forceBar(c.normal, 30)}</div>`);
  const tissue = f.tissue.slice(0, 5).map((t) =>
    `<div class="contact"><span>${friendly(t.collider.replace(/#\d+$/, ''))} &harr; tissue</span><span>${t.magnitude.toFixed(2)} N</span>${forceBar(t.magnitude, 30)}</div>`);
  $('hud-contacts').innerHTML = '<h4>Contacts &amp; force</h4>' + ((rows.length + tissue.length) ? rows.concat(tissue).join('') : '<span class="dim">no contact</span>');
  $('hud-assets').innerHTML = f.assets.length ? '<h4>Deformable assets</h4>' + f.assets.map((a) =>
    `<div class="row"><span>${friendly(a.name)}</span><span>stretch ${a.max_stretch.toFixed(2)}&times; &middot; torn ${(a.damaged * 100).toFixed(1)}%</span></div>`).join('') : '';
  $('hud-assets').style.display = f.assets.length ? '' : 'none';
  const t = f.timing;
  $('hud-status').innerHTML = `<span>${f.paused ? '<b class="bad">PAUSED</b>' : 'running'}</span><span>t ${f.time.toFixed(1)} s</span><span>RT ${t.rt.toFixed(2)}&times;</span>` +
    `<span class="dim">physics ${t.physics_ms.toFixed(1)} ms &middot; MPM ${t.mpm_ms.toFixed(1)} ms &middot; mesh ${t.mesh_ms.toFixed(1)} ms</span><span class="dim">haptics ${S.haptics ? 'on' : 'off'}</span>`;
}

// ---------------------------------------------------------------- haptics (best effort: gamepad rumble / phone vibration)
let lastRumble = 0;
function haptics(header) {
  if (!S.haptics) return;
  const t = header.tools[S.sel];
  if (!t) return;
  const force = t.rigid_force + t.tissue_force;
  const now = performance.now();
  if (force < 0.25 || now - lastRumble < 90) return;
  lastRumble = now;
  const strength = clamp(Math.sqrt(force / 25), 0.05, 1);
  const pad = [...(navigator.getGamepads?.() || [])].find((p) => p && p.vibrationActuator);
  if (pad) pad.vibrationActuator.playEffect('dual-rumble', { duration: 100, strongMagnitude: strength, weakMagnitude: strength * 0.6 });
  else if (navigator.vibrate) navigator.vibrate(Math.round(20 + strength * 80));
}

// ---------------------------------------------------------------- input
const post = (body) => fetch('/studio/input', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), keepalive: true }).catch(() => {});
const DEAD = 0.18;

function cameraBasis() {
  const f = new THREE.Vector3().subVectors(controls.target, camera.position);
  f.z = 0;
  if (f.lengthSq() < 1e-8) f.set(1, 0, 0);
  f.normalize();
  return { f, r: new THREE.Vector3(f.y, -f.x, 0) };
}

function gamepadState() {
  const pad = [...(navigator.getGamepads?.() || [])].find((p) => p && p.connected);
  if (!pad) return null;
  const dz = (v) => (Math.abs(v) < DEAD ? 0 : v);
  return { lx: dz(pad.axes[0] || 0), ly: dz(pad.axes[1] || 0), rx: dz(pad.axes[2] || 0), ry: dz(pad.axes[3] || 0),
    grip: Math.max(pad.buttons[7]?.value || 0, pad.buttons[6]?.value || 0), pad };
}
let padButtons = [false, false];

function inputTick() {
  if (!S.info) return;
  const k = S.keys;
  const { f, r } = cameraBasis();
  const speed = (k.has('ShiftLeft') || k.has('ShiftRight') ? 2.2 : 1) * (k.has('ControlLeft') || k.has('ControlRight') ? 0.3 : 1);
  let fwd = (k.has('KeyW') ? 1 : 0) - (k.has('KeyS') ? 1 : 0), rgt = (k.has('KeyD') ? 1 : 0) - (k.has('KeyA') ? 1 : 0);
  let up = (k.has('KeyR') ? 1 : 0) - (k.has('KeyF') ? 1 : 0), yaw = (k.has('KeyX') ? 1 : 0) - (k.has('KeyZ') ? 1 : 0);
  const pad = gamepadState();
  let padGrip = 0;
  if (pad) {
    fwd += -pad.ly; rgt += pad.lx; up += -pad.ry; yaw += pad.rx; padGrip = pad.grip;
    const a = pad.pad.buttons[0]?.pressed, b = pad.pad.buttons[1]?.pressed;
    if (a && !padButtons[0]) S.latched[S.sel] = !S.latched[S.sel];
    if (b && !padButtons[1]) selectArm((S.sel + 1) % S.info.arms);
    padButtons = [a, b];
  }
  const vel = [(f.x * fwd + r.x * rgt) * speed, (f.y * fwd + r.y * rgt) * speed, up * speed, yaw * speed];
  const scope = [(k.has('ArrowLeft') ? 1 : 0) - (k.has('ArrowRight') ? 1 : 0), (k.has('ArrowDown') ? 1 : 0) - (k.has('ArrowUp') ? 1 : 0),
    (k.has('BracketRight') ? 1 : 0) - (k.has('BracketLeft') ? 1 : 0), (k.has('Period') ? 1 : 0) - (k.has('Comma') ? 1 : 0)];
  const spaceHeld = k.has('Space') || padGrip > 0.3;
  const arms = [];
  for (let i = 0; i < S.info.arms; i++) {
    const slot = { vel: i === S.sel ? vel : [0, 0, 0, 0] };
    if (S.info.instrument !== 'probe') slot.open = (S.latched[i] || (i === S.sel && spaceHeld)) ? 0 : 1;
    if (i === S.sel) {
      if (S.drag) slot.set = S.drag.target;
      else if (S.zNudge) { const t = S.frame?.tools[i]; if (t) slot.set = [t.target[0], t.target[1], t.target[2] + S.zNudge]; S.zNudge = 0; }
    }
    arms.push(slot);
  }
  const body = { arms, scope: S.info.scope.startsWith('ecm') ? scope : [0, 0, 0, 0] };
  const key = JSON.stringify(body);
  const now = performance.now();
  const active = vel.some((v) => v) || scope.some((v) => v) || S.drag;
  if (key !== S.lastSent || (active && now - S.lastSentAt > 200)) { S.lastSent = key; S.lastSentAt = now; post(body); }
}
setInterval(inputTick, 40);

function selectArm(i) { if (S.info && i < S.info.arms) { S.sel = i; S.lastSent = ''; } }

window.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
  const handled = ['KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyR', 'KeyF', 'KeyZ', 'KeyX', 'Space', 'ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'BracketLeft', 'BracketRight', 'Comma', 'Period', 'Tab'];
  if (handled.includes(e.code)) e.preventDefault();
  if (e.repeat) { S.keys.add(e.code); return; }
  S.keys.add(e.code);
  switch (e.code) {
    case 'Tab': if (S.info) selectArm((S.sel + 1) % S.info.arms); break;
    case 'Digit1': selectArm(0); break;
    case 'Digit2': selectArm(1); break;
    case 'KeyG': if (S.info) S.latched[S.sel] = !S.latched[S.sel]; break;
    case 'KeyP': post({ actions: ['toggle_pause'] }); break;
    case 'Backspace': e.preventDefault(); post({ actions: ['reset_tissue'] }); break;
    case 'Home': post({ actions: ['reset_arms'] }); break;
    case 'KeyH': $('help').classList.toggle('show'); break;
    case 'KeyT': S.strain = !S.strain; for (const d of S.deform.values()) if (d.last) { paintDeform(d, d.mesh.geometry.attributes.color.array); d.mesh.geometry.attributes.color.needsUpdate = true; } break;
    case 'KeyB': S.arrows_on = !S.arrows_on; break;
    case 'KeyV': S.swap = !S.swap; break;
    case 'KeyN': S.haptics = !S.haptics; break;
  }
});
window.addEventListener('keyup', (e) => S.keys.delete(e.code));
window.addEventListener('blur', () => { S.keys.clear(); S.lastSent = ''; });

const raycaster = new THREE.Raycaster();
function groundPoint(event, z) {
  const rect = canvas.getBoundingClientRect();
  S.pointer.set(((event.clientX - rect.left) / rect.width) * 2 - 1, -((event.clientY - rect.top) / rect.height) * 2 + 1);
  raycaster.setFromCamera(S.pointer, camera);
  const point = new THREE.Vector3();
  return raycaster.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 0, 1), -z), point) ? point : null;
}
canvas.addEventListener('pointerdown', (e) => {
  canvas.focus();
  if (e.button !== 0 || !S.frame || !S.info) return;
  const tool = S.frame.tools[S.sel];
  const hit = tool && groundPoint(e, tool.target[2]);
  if (!hit) return;
  canvas.setPointerCapture(e.pointerId);
  canvas.classList.add('dragging');
  S.drag = { offset: [tool.target[0] - hit.x, tool.target[1] - hit.y], z: tool.target[2], target: tool.target.slice() };
});
canvas.addEventListener('pointermove', (e) => {
  if (!S.drag) return;
  const hit = groundPoint(e, S.drag.z);
  if (hit) S.drag.target = [hit.x + S.drag.offset[0], hit.y + S.drag.offset[1], S.drag.z];
});
const endDrag = () => { if (S.drag) { S.drag = null; canvas.classList.remove('dragging'); post({ arms: S.info.arms === 2 ? [{ set: null }, { set: null }] : [{ set: null }] }); } };
canvas.addEventListener('pointerup', endDrag);
canvas.addEventListener('pointercancel', endDrag);
canvas.addEventListener('wheel', (e) => {
  if (!(e.altKey || e.ctrlKey)) return;
  e.preventDefault(); e.stopPropagation();
  S.zNudge += -Math.sign(e.deltaY) * 0.04;
  if (S.drag) S.drag.z += -Math.sign(e.deltaY) * 0.04;
}, { capture: true, passive: false });
canvas.addEventListener('contextmenu', (e) => e.preventDefault());

// ---------------------------------------------------------------- render loop
function resize() {
  const w = window.innerWidth, h = window.innerHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener('resize', resize);
resize();

function frame(now) {
  requestAnimationFrame(frame);
  controls.update();
  const w = window.innerWidth, h = window.innerHeight, ratio = renderer.getPixelRatio();
  const iw = Math.round(Math.min(400, w * 0.34)), ih = Math.round(iw * 0.75);
  const full = S.swap ? scopeCamera : camera, inset = S.swap ? camera : scopeCamera;
  full.aspect = w / h; full.updateProjectionMatrix();
  renderer.setScissorTest(false);
  renderer.setViewport(0, 0, w, h);
  renderer.render(scene, full);
  if (S.info) {
    inset.aspect = iw / ih; inset.updateProjectionMatrix();
    renderer.setScissorTest(true);
    renderer.setViewport(w - 10 - iw, 10, iw, ih);
    renderer.setScissor(w - 10 - iw, 10, iw, ih);
    renderer.clearDepth();
    renderer.render(scene, inset);
    renderer.setScissorTest(false);
    Object.assign($('inset-frame').style, { width: iw + 'px', height: ih + 'px' });
    $('hud-tools').style.opacity = 1;
  }
  updateHud(now);
}
requestAnimationFrame(frame);

// ---------------------------------------------------------------- network
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
function banner(text) { const b = $('banner'); b.textContent = text || ''; b.classList.toggle('show', !!text); }

async function statusLoop() {
  for (;;) {
    try {
      const s = await (await fetch('/studio/status', { cache: 'no-store' })).json();
      if (s.status === 'building') banner(s.message || 'Building scene...');
      else if (s.status === 'error') banner(s.message);
      else if (s.status === 'idle') banner('Choose a scene in the control panel and press Build.');
      else banner('');
      window.__studioStatus = s;
    } catch { banner('Connecting to the simulation server...'); }
    await sleep(700);
  }
}

async function pump() {
  for (;;) {
    try {
      const response = await fetch(`/studio/frame?since=${S.frameId}`, { cache: 'no-store' });
      if (response.status === 204) continue;
      const id = Number(response.headers.get('X-Frame-Id'));
      const decoded = decode(await response.arrayBuffer());
      if (decoded.header.generation !== S.gen) await loadScene();
      if (decoded.header.generation === S.gen) applyFrame(decoded);
      S.frameId = id;
    } catch (error) {
      await sleep(400);
    }
  }
}
statusLoop();
pump();
if (window.innerWidth > 900) $('help').classList.add('show');
window.__studioReady = true;
