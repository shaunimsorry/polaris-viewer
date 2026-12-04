// Copyright 2026 Shaun Ansari
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Walk and Drive start where you look (src/ui/walkentry.js): entering either from Orbit or Free puts the eye on the spot under the
// middle of the picture, with the yaw kept and the pitch level. The ground-following cases run on the GPU, with the real picker and
// the real ground probe, on a scene written by our own GLB writer; the cases about where a fallback goes, and about the routes, run
// on a stand-in frame whose picker casts the real pick rays at planes.

import { makeFrame, openBytes } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh, boxData } from './lib/synth.js';
import { Camera } from '../src/core/camera.js';
import { FlyCam, EYE_HEIGHT } from '../src/core/flycam.js';
import { PickView, createPicker } from '../src/core/pick.js';
import { createHooks, createPanelContext } from '../src/ui/panelcontext.js';
import { createKeys, wireCameraKeys } from '../src/ui/keys.js';
import { wireInput } from '../src/platform/input.js';
import { wireCameraList } from '../src/ui/cameralist.js';
import { registerWalkEntry, WALL_STEP } from '../src/ui/walkentry.js';

const tick = (ms = 0) => new Promise((r) => setTimeout(r, ms));
const gap2 = (a, b) => Math.hypot(a[0] - b[0], a[2] - b[2]);

// ------------------------------------------------------------------ a scene with ground, a building and a wall

const material = (w, rgb) => w.material({ pbrMetallicRoughness: { baseColorFactor: [...rgb, 1], metallicFactor: 0 } });

function quadData(half, y) {
  return {
    positions: new Float32Array([-half, y, -half, half, y, -half, half, y, half, -half, y, half]),
    indices: new Uint16Array([0, 3, 2, 0, 2, 1]),
    min: [-half, y, -half],
    max: [half, y, half],
  };
}

/**
 * A ground of 300 m by 300 m at height 0, a building (20 m by 10 m by 20 m, its roof at height 10) centred at x = 30, and a wall
 * (1 m thick, 12 m high, 60 m long, its faces at x = -40.5 and x = -39.5) at x = -40, and a tower (20 m square, 200 m high) whose
 * face towards +z is at z = -70. An annex (5 m by 10 m, 6 m high) stands 12 m east of the wall's east face, x from -30 to -25.
 */
function town() {
  const w = new GlbWriter();
  const ground = addMesh(w, quadData(150, 0), { material: material(w, [0.4, 0.45, 0.4]) });
  const box = addMesh(w, boxData(), { material: material(w, [0.7, 0.7, 0.75]) });
  w.scene([
    w.node({ name: 'ground', mesh: ground }),
    w.node({ name: 'building', mesh: box, translation: [30, 5, 0], scale: [20, 10, 20] }),
    w.node({ name: 'wall', mesh: box, translation: [-40, 6, 0], scale: [1, 12, 60] }),
    w.node({ name: 'tower', mesh: box, translation: [100, 100, -80], scale: [20, 200, 20] }),
    w.node({ name: 'annex', mesh: box, translation: [-27.5, 3, 0], scale: [5, 6, 10] }),
  ]);
  return w.build();
}

/** The frame, the picker, the hooks and the walk entry, wired as the page wires them. The picture is odd in both sizes, so its middle is one pixel. */
async function setup(ctx, bytes) {
  const env = await makeFrame(ctx, { width: 161, height: 121 });
  await openBytes(env.frame, bytes);
  env.picker = await createPicker(env.frame);
  env.hooks = createHooks(env.frame);
  env.context = createPanelContext({ frame: env.frame, keys: createKeys(), input: {}, modeBar: {}, panels: {}, hooks: env.hooks });
  env.context.picker = env.picker;
  env.off = registerWalkEntry(env.context);
  env.clock = 10000;
  const done = env.done;
  env.done = () => { env.off(); env.hooks.dispose(); env.picker.dispose(); done(); };
  return env;
}

/** Back to Orbit, then a view from `eye` with this yaw and pitch and `pivot` as the orbit pivot (a place the walk must not go to). */
async function orbitFrom(env, eye, yaw, pitch, pivot = [100, 0, 100]) {
  await env.hooks.setMode('orbit');
  env.frame.camera.setPose({ eye, yaw, pitch });
  env.frame.flycam.pivot = pivot.slice();
}

/** Let the eye settle: probes asked by the fly camera's own rules, each answer waited for. */
async function settle(env, seconds = 3) {
  const f = env.frame;
  await f.ensureProbe();
  for (let i = 0; i < seconds * 30; i++) {
    f.flycam.update(1 / 30);
    env.clock += 1000 / 30;
    const p = f.askProbe(env.clock);
    if (p) await p;
  }
}

/** Where the view ray of the camera meets the plane `axis` = `value`, `back` metres short of it along the ray. */
function onPlane(camera, axis, value, back = 0) {
  const f = camera.forward;
  const t = (value - camera.eye[axis]) / f[axis] - back;
  return [0, 1, 2].map((k) => camera.eye[k] + f[k] * t);
}

/** The point (x and z are the point of interest) that is `back` metres from where the view ray meets the plane `axis` = `value`, along the horizontal part of the ray, towards the eye. */
function behind(camera, axis, value, back) {
  const hit = onPlane(camera, axis, value);
  const f = camera.forward;
  const flat = Math.hypot(f[0], f[2]);
  return [hit[0] - (f[0] / flat) * back, hit[1], hit[2] - (f[2] / flat) * back]; // the height is the wall's, not the eye's
}

// ------------------------------------------------------------------ a stand-in frame with planes

/** A frame with a real camera and fly camera, no GPU: the picture size, and the one `setMode` the hooks need. */
function fakeFrame({ eye, yaw, pitch, pivot = [55, 3, -40] }) {
  const camera = new Camera();
  camera.setPose({ eye, yaw, pitch });
  const flycam = new FlyCam(camera);
  flycam.pivot = pivot.slice();
  const frame = { camera, flycam, size: { width: 161, height: 121 }, onFrame: null, setMode: (m) => flycam.setMode(m) };
  return frame;
}

/**
 * A picker that casts the pixel's real pick ray (the pick view's own) at infinite planes and answers as the real one does:
 * `{ hit, key, position, eye, direction, distance }`. `planes`: `{ name, axis, value }`. `delay`: a promise to wait for first.
 */
function planePicker(frame, planes, { delay = null } = {}) {
  const picker = {
    requests: 0,
    async request({ x, y }) {
      picker.requests++;
      if (delay) await delay;
      const view = new PickView(frame.camera, frame.size, x, y);
      const ray = view.ray();
      const eye = frame.camera.eye.slice();
      let best = null;
      for (const p of planes) {
        const t = (p.value - eye[p.axis]) / ray[p.axis];
        if (t > 0 && (!best || t < best.t)) best = { t, name: p.name };
      }
      if (!best) return { hit: false, stale: false };
      const length = Math.hypot(ray[0], ray[1], ray[2]);
      return {
        hit: true, stale: false, key: best.name, name: best.name, eye,
        position: [0, 1, 2].map((k) => eye[k] + ray[k] * best.t), direction: ray.map((c) => c / length), distance: best.t * length,
      };
    },
  };
  return picker;
}

const GROUND = { name: 'ground', axis: 1, value: 0 };
const WALL = { name: 'wall', axis: 2, value: -30 };

/** The hooks and the walk entry on a stand-in frame. */
function wire(frame, picker, options) {
  const hooks = createHooks(frame);
  const context = createPanelContext({ frame, keys: createKeys(), input: {}, modeBar: {}, panels: {}, hooks });
  context.picker = picker;
  const off = registerWalkEntry(context, options);
  return { hooks, context, done: () => { off(); hooks.dispose(); } };
}

export const tests = [
  {
    name: 'walk entry: from a start view outside the scene, Walk lands on the ground under the middle of the picture, Drive likewise, and a view of a roof lands on the roof; the yaw is kept, the pitch level, then the eye eases to the mode\'s height above the ground',
    break: 'walk-entry-keeps-xz',
    rule: async (ctx) => {
      const env = await setup(ctx, town());
      try {
        const f = env.frame;
        const cases = [
          // 130 m from the ground it looks at, far outside the 300 m ground's middle: the pivot is somewhere else
          { what: 'ground', mode: 'walk', eye: [-10, 50, 120], yaw: 0, pitch: -Math.atan(50 / 120), at: [-10, 0, 0], ground: 0 },
          { what: 'ground, Drive', mode: 'drive', eye: [-10, 50, 120], yaw: 0, pitch: -Math.atan(50 / 120), at: [-10, 0, 0], ground: 0 },
          { what: 'a turned view of the ground', mode: 'walk', eye: [60, 40, 90], yaw: 0.5, pitch: -0.5, ground: 0 },
          { what: 'a roof', mode: 'walk', eye: [30, 40, 40], yaw: 0, pitch: -Math.atan(30 / 40), at: [30, 10, 0], ground: 10 },
        ];
        for (const c of cases) {
          await orbitFrom(env, c.eye, c.yaw, c.pitch);
          const at = c.at || onPlane(f.camera, 1, 0);
          const yaw = f.camera.yaw;
          ctx.eq(await env.hooks.setMode(c.mode), true, `${c.what}: the mode was set`);
          ctx.eq(f.flycam.mode, c.mode, `${c.what}: the mode is ${c.mode}`);
          const e = f.camera.eye;
          ctx.assert(gap2(e, at) < 1, `${c.what}: the eye is ${gap2(e, at).toFixed(2)} m (x, z) from the ground point under the middle of the picture`);
          ctx.eq(f.camera.yaw, yaw, `${c.what}: the yaw is kept`);
          ctx.eq(f.camera.pitch, 0, `${c.what}: the pitch is level`);
          await settle(env);
          ctx.near(f.flycam.ground, c.ground, 2e-3, `${c.what}: the ground found under the eye`);
          ctx.near(f.camera.eye[1], c.ground + EYE_HEIGHT[c.mode], 2e-3, `${c.what}: the eye eased to ${EYE_HEIGHT[c.mode]} m above the ground`);
          ctx.assert(gap2(f.camera.eye, at) < 1, `${c.what}: and is still within a metre of the point`);
        }
      } finally { env.done(); }
    },
  },
  {
    name: 'walk entry: a wall under the middle of the picture puts the eye 12 m (Walk) or 25 m (Drive) back along the view ray from the wall, never behind where the eye was and at most half as far where that is on a roof, on the ground in front of it',
    break: 'walk-entry-on-wall',
    rule: async (ctx) => {
      const env = await setup(ctx, town());
      try {
        const f = env.frame;
        // `back`: the metres from the wall along the horizontal part of the view ray that the eye goes to
        const cases = [
          { what: 'Walk straight at the wall', mode: 'walk', face: -40.5, eye: [-80, 14, 0], yaw: -Math.PI / 2, pitch: -0.2, back: WALL_STEP.walk },
          { what: 'Walk obliquely', mode: 'walk', face: -40.5, eye: [-70, 10, 40], yaw: -0.6317, pitch: -0.12, back: WALL_STEP.walk },
          { what: 'Drive straight at the wall', mode: 'drive', face: -40.5, eye: [-80, 14, 0], yaw: -Math.PI / 2, pitch: -0.2, back: WALL_STEP.drive },
          // the eye is 9.5 m from the wall: no further back than where it was
          { what: 'Walk from 9.5 m away', mode: 'walk', face: -40.5, eye: [-50, 8, 0], yaw: -Math.PI / 2, pitch: -0.1, back: 9.5 },
          // 12 m back is on the annex's roof (6 m above the ground at the wall's foot): the step is halved to 6 m
          { what: 'Walk at the wall seen over the annex', mode: 'walk', face: -39.5, eye: [-10, 14, 0], yaw: Math.PI / 2, pitch: -0.2, back: WALL_STEP.walk / 2 },
        ];
        for (const c of cases) {
          await orbitFrom(env, c.eye, c.yaw, c.pitch);
          const face = onPlane(f.camera, 0, c.face); // where the wall is hit
          ctx.assert(face[1] > 1 && face[1] < 11 && Math.abs(face[2]) < 25, `${c.what}: the test view does hit the wall (at ${face.map((v) => v.toFixed(1)).join(', ')})`);
          const want = behind(f.camera, 0, c.face, c.back);
          await env.hooks.setMode(c.mode);
          const e = f.camera.eye;
          ctx.assert(Math.hypot(e[0] - want[0], e[2] - want[2]) < 0.1, `${c.what}: the eye is at x, z = ${e[0].toFixed(2)}, ${e[2].toFixed(2)}, ${c.back} m back along the ray from the wall: ${want[0].toFixed(2)}, ${want[2].toFixed(2)}`);
          ctx.near(e[1], EYE_HEIGHT[c.mode], 2e-3, `${c.what}: and already at the height of the mode above the ground in front of the wall`);
          await settle(env);
          ctx.near(f.flycam.ground, 0, 2e-3, `${c.what}: the ground found in front of the wall`);
          ctx.near(f.camera.eye[1], EYE_HEIGHT[c.mode], 2e-3, `${c.what}: the eye stays at the height of the mode`);
          ctx.assert(Math.hypot(f.camera.eye[0] - want[0], f.camera.eye[2] - want[2]) < 0.1, `${c.what}: and stayed where it was put`);
        }
      } finally { env.done(); }
    },
  },
  {
    name: 'walk entry: the first frame after Walk is already on the ground when the wall that was hit is 150 m high, and when there is no pick and the start view is 150 m up: the ground is found first, the eye does not glide down',
    break: 'walk-entry-no-ground-lookup',
    rule: async (ctx) => {
      const env = await setup(ctx, town());
      try {
        const f = env.frame;
        // looking level at the face of the tower at 150 m: the step-back point is 150 m above the ground
        await orbitFrom(env, [100, 150, -20], 0, 0, [100, 5, 40]);
        await env.hooks.setMode('walk');
        let e = f.camera.eye;
        ctx.assert(Math.abs(e[0] - 100) < 0.1 && Math.abs(e[2] - -58) < 0.1, `the tower: the eye is 12 m in front of the face (x, z = ${e[0].toFixed(2)}, ${e[2].toFixed(2)})`);
        ctx.near(e[1], EYE_HEIGHT.walk, 2e-3, `the tower: the first frame has the eye ${e[1].toFixed(2)} m up, at the walking height above the ground`);
        // no picker: the pivot's x and z, from the height of the start view
        env.context.picker = null;
        await orbitFrom(env, [100, 150, -20], 0, -0.3, [100, 5, 40]);
        await env.hooks.setMode('drive');
        e = f.camera.eye;
        ctx.assert(Math.abs(e[0] - 100) < 1e-6 && Math.abs(e[2] - 40) < 1e-6, `the pivot: the eye is at the pivot's x and z (${e[0].toFixed(2)}, ${e[2].toFixed(2)})`);
        ctx.near(e[1], EYE_HEIGHT.drive, 2e-3, `the pivot: the first frame has the eye ${e[1].toFixed(2)} m up, at the driving height above the ground`);
        await settle(env, 1);
        ctx.near(f.camera.eye[1], EYE_HEIGHT.drive, 2e-3, 'and it stays there when the ground following takes over');
      } finally { env.done(); }
    },
  },
  {
    name: 'walk entry: with the middle of the picture on the sky, Walk goes to the pivot\'s x and z keeping the eye\'s height from Orbit, and to the eye\'s own x and z from Free',
    break: 'walk-entry-sky-no-fallback',
    rule: async (ctx) => {
      const frame = fakeFrame({ eye: [7, 20, 9], yaw: 0.9, pitch: 0.3, pivot: [55, 3, -40] }); // looking up: nothing is hit
      const picker = planePicker(frame, [GROUND]);
      const w = wire(frame, picker);
      try {
        ctx.eq((await picker.request({ x: 80, y: 60 })).hit, false, 'the view is on the sky');
        picker.requests = 0;
        ctx.eq(await w.hooks.setMode('walk'), true, 'the mode was set');
        ctx.eq(picker.requests, 3, 'the middle of the picture was picked (with the two pixels for the normal)');
        const e = frame.camera.eye;
        ctx.near(e[0], 55, 1e-9, 'from Orbit: the pivot\'s x');
        ctx.near(e[2], -40, 1e-9, 'and its z');
        ctx.near(e[1], 20, 1e-9, 'the eye keeps its height for the ground following to take down');
        ctx.eq(frame.camera.yaw, 0.9, 'the yaw is kept');
        ctx.eq(frame.camera.pitch, 0, 'the pitch is level');
        // from Free: the pivot is where Orbit last was, which says nothing about here
        await w.hooks.setMode('orbit');
        frame.camera.setPose({ eye: [7, 20, 9], yaw: 0.9, pitch: 0.3 });
        await w.hooks.setMode('free');
        frame.flycam.pivot = [55, 3, -40];
        await w.hooks.setMode('walk');
        ctx.near(frame.camera.eye[0], 7, 1e-9, 'from Free: the eye\'s own x');
        ctx.near(frame.camera.eye[2], 9, 1e-9, 'and z');
        ctx.eq(frame.camera.pitch, 0, 'level');
      } finally { w.done(); }
    },
  },
  {
    name: 'walk entry: with no picker yet, a picker that gives only dropped answers, or one that never answers, Walk goes to the pivot\'s x and z',
    break: 'walk-entry-no-picker-no-fallback',
    rule: async (ctx) => {
      const pose = { eye: [20, 25, 40], yaw: 0, pitch: -0.5, pivot: [55, 3, -40] };
      const cases = [
        ['no picker yet', () => null],
        ['dropped answers', () => ({ request: async () => ({ hit: false, stale: true, dropped: true }) })],
        ['no answer in time', () => ({ request: () => new Promise(() => {}) })],
      ];
      for (const [what, make] of cases) {
        const frame = fakeFrame(pose);
        const w = wire(frame, make(frame), { timeoutMs: 20 });
        try {
          ctx.eq(await w.hooks.setMode('walk'), true, `${what}: the mode was set`);
          ctx.near(frame.camera.eye[0], 55, 1e-9, `${what}: the pivot's x`);
          ctx.near(frame.camera.eye[2], -40, 1e-9, `${what}: the pivot's z`);
          ctx.eq(frame.camera.yaw, 0, `${what}: the yaw is kept`);
          ctx.eq(frame.camera.pitch, 0, `${what}: the pitch is level`);
        } finally { w.done(); }
      }
    },
  },
  {
    name: 'walk entry: Walk to Drive and Drive to Walk do not move the eye, and ask for no pick',
    break: 'walk-drive-jumps',
    rule: async (ctx) => {
      // a wall 24 m ahead of the walker: an entry from Walk would go to the wall
      const frame = fakeFrame({ eye: [20, 25, 40], yaw: 0, pitch: -0.5 });
      const picker = planePicker(frame, [GROUND, WALL]);
      const w = wire(frame, picker);
      try {
        await w.hooks.setMode('walk');
        const at = frame.camera.eye.slice();
        ctx.near(at[2], 40 - 25 / Math.tan(0.5), 1e-6, 'the walk entered at the ground under the middle');
        ctx.eq(picker.requests, 3, 'one entry, three picks');
        const wall = frame.camera.eye[2] - WALL.value;
        ctx.assert(wall > 20, `the wall is ${wall.toFixed(1)} m ahead`);
        for (const mode of ['drive', 'walk', 'drive']) {
          ctx.eq(await w.hooks.setMode(mode), true, `to ${mode}`);
          ctx.eq(frame.flycam.mode, mode, `the mode is ${mode}`);
          ctx.eq(frame.camera.eye.join(), at.join(), `to ${mode}: the eye has not moved`);
        }
        ctx.eq(picker.requests, 3, 'no pick was asked for by any of them');
        ctx.eq(frame.camera.pitch, 0, 'the view stays level');
      } finally { w.done(); }
    },
  },
  {
    name: 'walk entry: the key 2, the Walk button and the Drive key all pass the entry, a cut to a camera of the file does not, and the key 1 back to Orbit asks for nothing',
    break: 'walk-entry-not-registered',
    rule: async (ctx) => {
      const pose = { eye: [20, 25, 40], yaw: 0.3, pitch: -0.5, pivot: [100, 0, 100] };
      const frame = fakeFrame(pose);
      const picker = planePicker(frame, [GROUND]);
      const w = wire(frame, picker);
      // the page's wiring: the key table, the input, the mode buttons, the list of cameras
      const root = document.createElement('div');
      const el = document.createElement('div');
      const doc = new EventTarget();
      doc.pointerLockElement = null;
      doc.visibilityState = 'visible';
      const keys = createKeys();
      const input = wireInput(el, { mode: () => frame.flycam.mode, flycam: { wheel() {} }, keys, keyTarget: root, doc, onMode: (m) => w.hooks.setMode(m), onHome() {}, onChange() {} });
      const buttons = ['orbit', 'walk', 'drive', 'free'].map((m) => { const b = document.createElement('button'); b.dataset.mode = m; return b; });
      const offKeys = wireCameraKeys(keys, input, buttons);
      const record = { eye: [0, 3, 0], forward: [1, 0, 0], up: [0, 1, 0], yfov: 0.8, znear: 0.1 };
      const select = document.createElement('select');
      const list = wireCameraList(select, () => { frame.flycam.jump(record); });
      list.fill(['a camera of the file']);
      const press = (code) => root.dispatchEvent(new KeyboardEvent('keydown', { code, bubbles: true, cancelable: true }));
      const backToOrbit = async () => {
        press('Digit1');
        await tick(10);
        frame.camera.setPose({ eye: pose.eye, yaw: pose.yaw, pitch: pose.pitch });
        frame.flycam.pivot = pose.pivot.slice();
      };
      const expectEntered = (what, mode, height) => {
        const at = onPlaneOf(pose);
        ctx.eq(frame.flycam.mode, mode, `${what}: the mode is ${mode}`);
        ctx.assert(gap2(frame.camera.eye, at) < 1e-6, `${what}: the eye is at the ground under the middle of the picture, not at the pivot (${frame.camera.eye.map((v) => v.toFixed(2)).join(', ')})`);
        ctx.near(frame.camera.eye[1], height, 1e-9, `${what}: at the height of the mode above the hit`);
        ctx.eq(frame.camera.yaw, pose.yaw, `${what}: the yaw is kept`);
        ctx.eq(frame.camera.pitch, 0, `${what}: the pitch is level`);
      };
      const onPlaneOf = (p) => { const c = new Camera(); c.setPose(p); return onPlane(c, 1, 0); };
      try {
        press('Digit2'); // the key
        await tick(10);
        expectEntered('the key 2', 'walk', EYE_HEIGHT.walk);
        ctx.eq(picker.requests, 3, 'the key: the middle was picked');

        await backToOrbit();
        ctx.eq(frame.flycam.mode, 'orbit', 'the key 1: back to Orbit');
        ctx.eq(picker.requests, 3, 'and it asked for no pick');
        buttons[1].click(); // the Walk button
        await tick(10);
        expectEntered('the Walk button', 'walk', EYE_HEIGHT.walk);
        ctx.eq(picker.requests, 6, 'the button: the middle was picked');

        await backToOrbit();
        press('Digit3'); // the key 3: Drive, entered from Orbit
        await tick(10);
        expectEntered('the key 3', 'drive', EYE_HEIGHT.drive);
        ctx.eq(picker.requests, 9, 'the Drive key: the middle was picked');

        // a cut to a camera of the file keeps the mode and is no entry
        select.value = '0';
        select.dispatchEvent(new Event('change'));
        await tick(10);
        ctx.eq(frame.flycam.mode, 'drive', 'the cut keeps the mode');
        ctx.near(frame.camera.eye[0], 0, 1e-9, 'and the eye went to the camera of the file');
        ctx.eq(picker.requests, 9, 'the cut asked for no pick');
        await backToOrbit();
        select.value = '0';
        select.dispatchEvent(new Event('change'));
        await tick(10);
        ctx.eq(frame.flycam.mode, 'orbit', 'a cut in Orbit keeps Orbit');
        ctx.eq(picker.requests, 9, 'and asks for no pick either');
      } finally { offKeys(); input.dispose(); w.done(); }
    },
  },
  {
    name: 'walk entry: a choice that a newer one overtook while the picks ran moves nothing, and a view that was dragged meanwhile is left as it is',
    break: 'walk-entry-overtaken-moves',
    rule: async (ctx) => {
      // overtaken: Walk is asked for, the picks are slow, Orbit is chosen again (already shown, so it is done at once and takes over)
      {
        const frame = fakeFrame({ eye: [20, 25, 40], yaw: 0, pitch: -0.5 });
        let release;
        const picker = planePicker(frame, [GROUND], { delay: new Promise((r) => { release = r; }) });
        const w = wire(frame, picker);
        try {
          const before = frame.camera.eye.join();
          const walk = w.hooks.setMode('walk');
          await tick(5);
          ctx.eq(picker.requests, 3, 'the picks are out');
          w.hooks.setMode('orbit');
          release();
          ctx.eq(await walk, false, 'the older choice was dropped');
          ctx.eq(frame.flycam.mode, 'orbit', 'the mode is Orbit');
          ctx.eq(frame.camera.eye.join(), before, 'the orbit view did not jump to the ground');
          ctx.eq(frame.camera.pitch, -0.5, 'and was not levelled');
        } finally { w.done(); }
      }
      // dragged: the picks are for a view that is gone
      {
        const frame = fakeFrame({ eye: [20, 25, 40], yaw: 0, pitch: -0.5 });
        let release;
        const picker = planePicker(frame, [GROUND], { delay: new Promise((r) => { release = r; }) });
        const w = wire(frame, picker);
        try {
          const walk = w.hooks.setMode('walk');
          await tick(5);
          frame.camera.setPose({ eye: [25, 24, 41], yaw: 0.1 }); // the view turned meanwhile
          release();
          ctx.eq(await walk, true, 'the mode was set');
          ctx.eq(frame.camera.eye.join(), '25,24,41', 'the eye stayed where the drag left it');
          ctx.eq(frame.camera.pitch, -0.5, 'and the pitch');
        } finally { w.done(); }
      }
    },
  },
  {
    name: 'walk entry: Drive pressed while a ground probe of the orbit drag is still in flight waits for it and starts on the ground, not in the air',
    break: 'walk-entry-probe-busy',
    rule: async (ctx) => {
      const env = await setup(ctx, town());
      try {
        const f = env.frame;
        await f.ensureProbe();
        env.context.picker = null; // no picks: the eye goes to the pivot's x and z, and the ground there is asked of the probe
        await orbitFrom(env, [100, 150, -20], 0, -0.3, [100, 5, 40]);
        f.askProbe(env.clock); // a look of the loop at the view before the drag: nothing is asked
        f.flycam.orbit(0.01, 0); // the last move of a drag: the frame asks for a probe, and it is not answered yet
        env.clock += 1000;
        const pending = f.askProbe(env.clock);
        ctx.assert(pending && f.probe.busy, 'the orbit drag has a probe in flight');
        await env.hooks.setMode('drive');
        const e = f.camera.eye;
        ctx.assert(Math.abs(e[0] - 100) < 1e-6 && Math.abs(e[2] - 40) < 1e-6, `the eye is at the pivot's x and z (${e[0].toFixed(2)}, ${e[2].toFixed(2)})`);
        ctx.near(e[1], EYE_HEIGHT.drive, 2e-3, `the first frame has the eye ${e[1].toFixed(2)} m up, at the driving height above the ground`);
        await pending;
        ctx.eq(f.probe.busy, false, 'and no probe is left in flight');
      } finally { env.done(); }
    },
  },
];
