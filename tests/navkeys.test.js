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

// The view keys and the drags that move the view (src/ui/navkeys.js and the numpad rows of src/ui/keys.js): wired as the page wires them (the real
// input, the registry, the hooks of the panel context, the mode buttons), on the real fly camera; and F on a real frame with a file open.

import { makeFrame, openBytes } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh, boxData } from './lib/synth.js';
import { Camera } from '../src/core/camera.js';
import { FlyCam, ORBIT_STEP } from '../src/core/flycam.js';
import { createSelection } from '../src/core/selection.js';
import { visibilityOf } from '../src/core/visibility.js';
import { createAxisSettings } from '../src/core/axes.js';
import { wireInput } from '../src/platform/input.js';
import { BINDINGS, createKeys, wireCameraKeys } from '../src/ui/keys.js';
import { createHooks } from '../src/ui/panelcontext.js';
import { registerNavKeys } from '../src/ui/navkeys.js';

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/**
 * The page's wiring on stand-ins for the window, the canvas and the document: the real input, key registry, hooks and camera mode buttons, the real fly
 * camera (orbit round the origin from 20 m), a frame that is only what the view code asks of it, and the navigation keys registered.
 */
function rig({ mode = 'orbit', slowSwitch = false, timerSwitch = false, selected = false } = {}) {
  const root = document.createElement('div'); // key events bubble to it: it is the window
  const el = document.createElement('div'); // the canvas
  const doc = new EventTarget();
  doc.pointerLockElement = null;
  doc.visibilityState = 'visible';
  const calls = { exits: 0, wakes: 0, cameras: [] };
  doc.exitPointerLock = () => { calls.exits++; doc.pointerLockElement = null; doc.dispatchEvent(new Event('pointerlockchange')); };
  const camera = new Camera();
  const flycam = new FlyCam(camera);
  camera.setView({ target: [0, 0, 0], distance: 20, azimuth: 0.6, elevation: 0.4 });
  flycam.pivot = [0, 0, 0];
  flycam.orbitDistance = 20;
  if (mode !== 'orbit') flycam.setMode(mode);
  const frame = {
    camera, flycam, size: { width: 800, height: 600 }, aspect: 4 / 3,
    scene: { info: { box: { min: [-5, 0, -2], max: [5, 3, 2] }, cameras: [{ name: 'cam' }] } },
    wake() { calls.wakes++; }, invalidate() {}, setMode(m) { flycam.setMode(m); },
    onFrame: null, on: () => () => {},
    useCameraAt(i) { calls.cameras.push(i); return true; },
  };
  const hooks = createHooks(frame);
  if (slowSwitch) hooks.beforeMode(async () => { await Promise.resolve(); await Promise.resolve(); await Promise.resolve(); }); // a step before a mode change that takes a few turns (the walk entry's is one)
  if (timerSwitch) hooks.beforeMode(async () => { await sleep(20); }); // a step that waits for a timer (a GPU read-back, a fetch): a macrotask, not a few turns
  const buttons = ['orbit', 'walk', 'drive', 'free'].map((m) => { const b = document.createElement('button'); b.dataset.mode = m; return b; });
  const sync = () => { for (const b of buttons) b.setAttribute('aria-pressed', String(b.dataset.mode === flycam.mode)); };
  const keys = createKeys();
  const input = wireInput(el, {
    mode: () => flycam.mode, flycam, keys, keyTarget: root, doc,
    onMode: (m) => hooks.setMode(m, sync), onHome: () => {}, onChange() {},
  });
  wireCameraKeys(keys, input, buttons);
  sync();
  const settings = createAxisSettings({ storage: null });
  const canvas = { getBoundingClientRect: () => ({ left: 0, top: 0, width: 800, height: 600 }) };
  const selection = selected ? { keys: () => ['a'], size: 1 } : null; // something is selected (the stand-in frame has no objects: what is framed is not the point here)
  const nav = registerNavKeys(keys, { frame, keys, input, canvas, selection, axisSettings: settings, onFrame: hooks.onFrame, beforeMode: hooks.beforeMode });
  const press = (code, init = {}) => root.dispatchEvent(new KeyboardEvent('keydown', { code, bubbles: true, cancelable: true, ...init }));
  const pointer = (type, init = {}) => el.dispatchEvent(new PointerEvent(type, { pointerId: 3, bubbles: true, cancelable: true, ...init }));
  /** A drag of a button from (100, 100) to (100 + dx, 100 + dy) in two moves, as the browser reports a mouse with that button down. */
  const drag = (button, dx, dy, mods = {}) => {
    const bit = button === 1 ? 4 : button === 2 ? 2 : 1;
    pointer('pointerdown', { button, buttons: bit, clientX: 100, clientY: 100, ...mods });
    pointer('pointermove', { buttons: bit, clientX: 100 + dx / 2, clientY: 100 + dy / 2, ...mods });
    pointer('pointermove', { buttons: bit, clientX: 100 + dx, clientY: 100 + dy, ...mods });
    pointer('pointerup', { button, buttons: 0, clientX: 100 + dx, clientY: 100 + dy, ...mods });
  };
  return {
    camera, flycam, frame, keys, input, hooks, buttons, settings, calls, doc, el, press, drag, pointer, root,
    pressed: () => buttons.filter((b) => b.getAttribute('aria-pressed') === 'true').map((b) => b.dataset.mode).join(),
    done() { nav.dispose(); input.dispose(); hooks.dispose(); },
  };
}

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const near3 = (ctx, got, want, eps, msg) => { for (let i = 0; i < 3; i++) ctx.near(got[i], want[i], eps, `${msg} [${i}]`); };
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

// ------------------------------------------------------------------------------- the file for F

/** Two boxes in a row, 'a' and 'b', and 'c' a long way off to the right: everything is much wider than the selection. */
function scene() {
  const w = new GlbWriter();
  const mat = w.material({ name: 'm', pbrMetallicRoughness: { baseColorFactor: [0.6, 0.6, 0.6, 1], metallicFactor: 0 } });
  const mesh = addMesh(w, boxData(), { material: mat });
  const a = w.node({ name: 'a', mesh, translation: [-1.5, 0, 0] });
  const b = w.node({ name: 'b', mesh, translation: [1.5, 0, 0] });
  const c = w.node({ name: 'c', mesh, translation: [40, 6, -3] });
  w.scene([a, b, c]);
  return w.build();
}

/** How far out the farthest corner of the box is in the picture: 1 is the edge of it (both directions). */
function fill(frame, box) {
  const cam = frame.camera;
  const m = cam.projection(frame.size.width / frame.size.height);
  let worst = 0;
  for (let k = 0; k < 8; k++) {
    const p = [k & 1 ? box.max[0] : box.min[0], k & 2 ? box.max[1] : box.min[1], k & 4 ? box.max[2] : box.min[2]];
    const v = [p[0] - cam.eye[0], p[1] - cam.eye[1], p[2] - cam.eye[2], 1];
    const row = (r) => v.reduce((s, x, c) => s + m[c * 4 + r] * x, 0);
    const w = row(3);
    worst = Math.max(worst, Math.abs(row(0) / w), Math.abs(row(1) / w));
  }
  return worst;
}

export const tests = [
  {
    name: "navkeys: Numpad 1, 3, 7 look at the pivot from the front, right and top (Blender's views), Ctrl takes the opposite side, and 4 6 8 2 turn by 15 degrees",
    break: 'numpad-ctrl-ignored',
    rule: async (ctx) => {
      const r = rig();
      try {
        const d = r.flycam._pivotDistance();
        // the views: where the camera looks along, in glTF's axes; Top is exactly straight down
        const want = [
          ['Numpad1', false, [0, 0, -1], 'front'], ['Numpad1', true, [0, 0, 1], 'back'],
          ['Numpad3', false, [-1, 0, 0], 'right'], ['Numpad3', true, [1, 0, 0], 'left'],
          ['Numpad7', false, [0, -1, 0], 'top'], ['Numpad7', true, [0, 1, 0], 'bottom'],
        ];
        for (const [code, ctrlKey, f, name] of want) {
          r.press(code, { ctrlKey });
          near3(ctx, r.camera.forward, f, 1e-12, `${ctrlKey ? 'Ctrl+' : ''}${code} is the ${name} view: it looks along`);
          near3(ctx, r.flycam.pivot, [0, 0, 0], 1e-12, `${name}: the pivot stays`);
          ctx.near(dist(r.camera.eye, r.flycam.pivot), d, 1e-9, `${name}: the distance to the pivot stays`);
        }
        ctx.eq(r.camera.pitch, Math.PI / 2, 'Ctrl+Numpad 7, the Bottom view, is exactly straight up');
        r.press('Numpad7');
        ctx.eq(r.camera.pitch, -Math.PI / 2, 'Numpad 7, the Top view, is exactly straight down (not the 89 degrees of the mouse)');
        ctx.assert(r.calls.wakes >= 7, 'every view key asks for a picture');
        // 4 6 8 2: one step of 15 degrees, the eye moving in that direction round the pivot
        r.camera.setView({ target: [0, 0, 0], distance: 20, azimuth: 0.6, elevation: 0.4 });
        r.flycam.pivot = [0, 0, 0];
        const step = (code) => {
          const e0 = r.camera.eye.slice();
          const right = r.camera.right;
          const y0 = r.camera.yaw;
          const p0 = r.camera.pitch;
          r.press(code);
          return { move: [0, 1, 2].map((i) => r.camera.eye[i] - e0[i]), right, dyaw: r.camera.yaw - y0, dpitch: r.camera.pitch - p0 };
        };
        let s = step('Numpad6');
        ctx.assert(dot(s.move, s.right) > 0 && Math.abs(Math.abs(s.dyaw) - ORBIT_STEP) < 1e-12, 'Numpad 6: the eye moves right by 15 degrees');
        s = step('Numpad4');
        ctx.assert(dot(s.move, s.right) < 0 && Math.abs(Math.abs(s.dyaw) - ORBIT_STEP) < 1e-12, 'Numpad 4: the eye moves left by 15 degrees');
        s = step('Numpad8');
        ctx.assert(s.move[1] > 0 && Math.abs(s.dpitch + ORBIT_STEP) < 1e-12, 'Numpad 8: the eye moves up by 15 degrees');
        s = step('Numpad2');
        ctx.assert(s.move[1] < 0 && Math.abs(s.dpitch - ORBIT_STEP) < 1e-12, 'Numpad 2: the eye moves down by 15 degrees');
        ctx.near(dist(r.camera.eye, [0, 0, 0]), 20, 1e-9, 'the steps keep the distance');
      } finally { r.done(); }
    },
  },
  {
    name: 'navkeys: the numpad rows of the table are views and steps (no camera mode), the top row keeps the camera modes, and Numpad 5 waits for the orthographic job',
    break: 'numpad-still-modes',
    rule: async (ctx) => {
      const rows = (code, ctrl) => BINDINGS.filter((x) => x.code === code && !!x.ctrl === ctrl).map((x) => x.action).join();
      const table = [['Numpad1', 'view.front', 'view.back'], ['Numpad3', 'view.right', 'view.left'], ['Numpad7', 'view.top', 'view.bottom']];
      for (const [code, plain, ctrl] of table) {
        ctx.eq(rows(code, false), plain, `${code} is ${plain}`);
        ctx.eq(rows(code, true), ctrl, `Ctrl+${code} is ${ctrl}`);
      }
      ctx.eq(['Numpad9', 'Numpad2', 'Numpad4', 'Numpad6', 'Numpad8', 'Numpad5', 'Numpad0', 'NumpadDecimal', 'NumpadAdd', 'NumpadSubtract'].map((c) => rows(c, false)).join(' '), 'view.flip view.orbitDown view.orbitLeft view.orbitRight view.orbitUp view.ortho view.camera view.frameSelected view.zoomIn view.zoomOut', 'the other numpad rows of the owner\'s answer');
      ctx.eq(['Digit1', 'Digit2', 'Digit3', 'Digit4'].map((c) => rows(c, false)).join(), 'camera.orbit,camera.walk,camera.drive,camera.free', 'the top row keeps the camera modes');
      // the keys as the registry the page makes takes them: a key reaches the action of its row, and no camera mode
      const keys = createKeys();
      const heard = [];
      for (const a of new Set(BINDINGS.filter((x) => x.code && x.code.startsWith('Numpad')).map((x) => x.action))) keys.on(a, () => heard.push(a));
      for (const m of ['orbit', 'walk', 'drive', 'free']) keys.on(`camera.${m}`, () => heard.push(`camera.${m}`));
      const press = (code, ctrlKey = false) => keys.key({ code, shiftKey: false, ctrlKey, altKey: false, metaKey: false, repeat: false });
      for (const c of ['Numpad1', 'Numpad2', 'Numpad3', 'Numpad4']) press(c);
      ctx.eq(heard.join(), 'view.front,view.orbitDown,view.right,view.orbitLeft', 'Numpad 1 to 4 are the front view and the steps, not camera modes');
      heard.length = 0;
      press('Numpad1', true);
      press('Numpad5');
      ctx.eq(heard.join(), 'view.back,view.ortho', 'Ctrl+Numpad 1 is the back view');
      // a camera mode is chosen by the key of the top row, on the real wiring, and the numpad leaves the mode alone
      const r = rig();
      try {
        for (const c of ['Numpad1', 'Numpad2', 'Numpad3', 'Numpad4', 'Numpad6', 'Numpad8', 'Numpad9', 'Numpad7']) r.press(c);
        await sleep(5);
        ctx.eq(r.flycam.mode, 'orbit', 'the numpad keys did not leave Orbit');
        r.press('Digit2');
        await sleep(5);
        ctx.eq(r.flycam.mode, 'walk', 'the top row 2 is Walk');
        // Numpad 5 has no handler yet, and the Help says so; the rest is not marked
        const help = document.createElement('div');
        r.keys.renderHelp(help);
        const line = (a) => help.querySelector(`tr[data-action="${a}"]`);
        ctx.assert(/not yet/.test(line('view.ortho').textContent), 'Numpad 5: "(not yet)" on the Help');
        for (const a of ['view.front', 'view.back', 'view.flip', 'view.orbitUp', 'view.camera', 'view.frameSelected', 'view.frame', 'view.zoomIn', 'view.zoomOut']) ctx.assert(!/not yet/.test(line(a).textContent), `${a} is done: no "(not yet)"`);
        ctx.assert(line('view.front').textContent.includes('Numpad 1') && line('view.back').textContent.includes('Ctrl+Numpad 1') && line('view.frameSelected').textContent.includes('Numpad .'), 'the Help names the keys');
        ctx.assert(line('view.front').textContent.includes("Front view (Blender's)") && line('view.top').textContent.includes("Blender's"), "the Help says the views are Blender's: the keys do not follow the axis preset");
      } finally { r.done(); }
    },
  },
  {
    name: 'navkeys: a view key, F, Numpad 0, Numpad . and a middle or right drag from Walk go to Orbit through the page\'s mode switch (the Walk button un-presses, the mouse is given back)',
    break: 'view-key-bypasses-mode-switch',
    rule: async (ctx) => {
      const keysToTry = [
        ['Numpad7', {}, (r) => { ctx.eq(r.camera.pitch, -Math.PI / 2, 'Numpad 7: Top'); }],
        ['Numpad3', { ctrlKey: true }, (r) => { near3(ctx, r.camera.forward, [1, 0, 0], 1e-12, 'Ctrl+Numpad 3: Left'); }],
        ['Numpad9', {}, null],
        ['Numpad6', {}, null],
        ['Numpad0', {}, (r) => { ctx.eq(r.calls.cameras.join(), '0', 'Numpad 0: the first camera'); }],
        ['KeyF', {}, (r) => { ctx.assert(fill(r.frame, r.frame.scene.info.box) > 0.8, 'F: the file fills the picture'); }],
        ['NumpadDecimal', {}, null],
      ];
      for (const slowSwitch of [false, true]) {
        for (const [code, init, check] of keysToTry) {
          const r = rig({ mode: 'walk', slowSwitch, selected: code === 'NumpadDecimal' });
          try {
            r.doc.pointerLockElement = r.el; // the mouse is captured, as in Walk
            ctx.eq(r.pressed(), 'walk', `${code}: the page is in Walk`);
            r.press(code, init);
            await sleep(5);
            const what = `${code}${slowSwitch ? ' (with a slow step before the mode change)' : ''}`;
            ctx.eq(r.flycam.mode, 'orbit', `${what}: the view is in Orbit`);
            ctx.eq(r.pressed(), 'orbit', `${what}: the Orbit button is pressed and the Walk button is not`);
            ctx.eq(r.doc.pointerLockElement, null, `${what}: the mouse is given back`);
            ctx.eq(r.calls.exits, 1, `${what}: the browser was asked once`);
            if (check) check(r);
          } finally { r.done(); }
        }
        // the drags: the middle button orbits, Shift+middle and the right button pan, Ctrl+middle zooms; from Walk each goes to Orbit first
        for (const [name, button, mods] of [['middle drag', 1, {}], ['Shift+middle drag', 1, { shiftKey: true }], ['Ctrl+middle drag', 1, { ctrlKey: true }], ['right drag', 2, {}]]) {
          const r = rig({ mode: 'walk', slowSwitch });
          try {
            const eye = r.camera.eye.slice();
            r.drag(button, 30, 10, mods);
            await sleep(5);
            ctx.eq(r.pressed(), 'orbit', `${name} from Walk: the Orbit button is pressed, not Walk`);
            ctx.assert(dist(r.camera.eye, eye) > 1e-6, `${name} from Walk moved the view`);
          } finally { r.done(); }
        }
      }
      // Home: the page's own, kept (its mode change is the page's goHome; here only that it is still one action of the table)
      ctx.eq(BINDINGS.filter((x) => x.code === 'Home').map((x) => x.action).join(), 'view.home', 'Home is the view.home action');
    },
  },
  {
    name: 'navkeys: a middle drag orbits, Shift+middle and the right button pan (eye and pivot together), Ctrl+middle moves in and out, and the left button still orbits',
    break: 'middle-drag-unrouted',
    rule: async (ctx) => {
      const base = () => { const r = rig(); r.flycam.pivot = [1, 2, 3]; r.camera.setView({ target: [1, 2, 3], distance: 20, azimuth: 0.6, elevation: 0.4 }); r.flycam.orbitDistance = 20; return r; };
      {
        const r = base();
        try {
          const yaw = r.camera.yaw;
          const pitch = r.camera.pitch;
          r.drag(1, 40, 20);
          ctx.near(r.camera.yaw - yaw, -40 * 0.005, 1e-12, 'a middle drag to the right turns the view by 0.005 radian a pixel (the picture follows the pointer)');
          ctx.near(r.camera.pitch - pitch, -20 * 0.005, 1e-12, 'a middle drag down raises the eye');
          near3(ctx, r.flycam.pivot, [1, 2, 3], 1e-12, 'the pivot stays');
          ctx.near(dist(r.camera.eye, r.flycam.pivot), 20, 1e-9, 'and so does the distance to it');
        } finally { r.done(); }
      }
      {
        const r = base();
        try {
          const yaw = r.camera.yaw;
          r.drag(0, 40, 0);
          ctx.near(r.camera.yaw - yaw, -40 * 0.005, 1e-12, 'a left drag orbits, as it did');
          ctx.eq(r.flycam.mode, 'orbit', 'in Orbit');
        } finally { r.done(); }
      }
      for (const [name, button, mods] of [['Shift+middle drag', 1, { shiftKey: true }], ['right drag', 2, {}]]) {
        const r = base();
        try {
          const eye = r.camera.eye.slice();
          const pivot = r.flycam.pivot.slice();
          const right = r.camera.right;
          const up = r.camera.up;
          const yaw = r.camera.yaw;
          const pitch = r.camera.pitch;
          r.drag(button, 60, -30, mods);
          const moved = [0, 1, 2].map((i) => r.camera.eye[i] - eye[i]);
          const pivotMoved = [0, 1, 2].map((i) => r.flycam.pivot[i] - pivot[i]);
          near3(ctx, pivotMoved, moved, 1e-9, `${name}: the pivot moves with the eye`);
          ctx.eq(r.camera.yaw, yaw, `${name}: the view direction (yaw) is the same`);
          ctx.eq(r.camera.pitch, pitch, `${name}: and the pitch`);
          // the picture follows the pointer: 60 px to the right of a 600 px high picture, 30 up; the picture at the pivot is 2 d tan(fov / 2) high
          const h = 2 * 20 * Math.tan(r.camera.fovY / 2);
          ctx.near(dot(moved, right), -60 / 600 * h, 1e-6, `${name}: the camera goes left by the share of the picture height the pointer moved`);
          ctx.near(dot(moved, up), -30 / 600 * h, 1e-6, `${name}: and down when the pointer went up`);
        } finally { r.done(); }
      }
      {
        const r = base();
        try {
          const pivot = r.flycam.pivot.slice();
          r.drag(1, 0, 50, { ctrlKey: true });
          ctx.assert(dist(r.camera.eye, pivot) > 20.5, `Ctrl+middle drag down moves away: ${dist(r.camera.eye, pivot)}`);
          near3(ctx, r.flycam.pivot, pivot, 1e-12, 'the pivot stays');
          const far = dist(r.camera.eye, pivot);
          r.drag(1, 0, -50, { ctrlKey: true });
          ctx.assert(dist(r.camera.eye, pivot) < far, 'and up comes closer');
        } finally { r.done(); }
      }
    },
  },
  {
    name: "navkeys: the numpad keys go to Blender's views whatever the axis preset is (the preset changes labels only)",
    break: 'view-keys-follow-preset',
    rule: async (ctx) => {
      const r = rig();
      try {
        for (const preset of ['blender', 'maya', 'zup-xfwd-lh', 'gltf']) {
          r.settings.set(preset);
          const want = [
            ['Numpad1', false, [0, 0, -1], 'Front'], ['Numpad1', true, [0, 0, 1], 'Back'],
            ['Numpad3', false, [-1, 0, 0], 'Right'], ['Numpad3', true, [1, 0, 0], 'Left'],
            ['Numpad7', false, [0, -1, 0], 'Top'], ['Numpad7', true, [0, 1, 0], 'Bottom'],
          ];
          for (const [code, ctrlKey, f, name] of want) {
            r.press(code, { ctrlKey });
            near3(ctx, r.camera.forward, f, 1e-12, `${preset}: ${ctrlKey ? 'Ctrl+' : ''}${code} is Blender's ${name} view (it looks along ${f})`);
          }
        }
        // That preset's own Front looks along +X, which is glTF's +z: the key does not go there
        r.settings.set('zup-xfwd-lh');
        r.press('Numpad1');
        near3(ctx, r.camera.forward, [0, 0, -1], 1e-12, "Z-up X-forward chosen: Numpad 1 still looks along Blender's +Y (glTF -z), not along the preset's +X");
      } finally { r.done(); }
    },
  },
  {
    name: 'navkeys: Numpad 9 turns half way round the vertical and keeps the elevation; a view along an axis goes to its opposite',
    break: 'flip-mirrors-pitch',
    rule: async (ctx) => {
      const r = rig();
      try {
        for (const elevation of [0.4, 35 * Math.PI / 180]) {
          r.camera.setView({ target: [0, 0, 0], distance: 20, azimuth: 0.6, elevation });
          r.flycam.pivot = [0, 0, 0];
          const eye = r.camera.eye.slice();
          const yaw = r.camera.yaw;
          const pitch = r.camera.pitch;
          ctx.assert(pitch < 0, 'the start looks down at the pivot');
          r.press('Numpad9');
          near3(ctx, r.camera.eye, [-eye[0], eye[1], -eye[2]], 1e-9, `Numpad 9 looking down ${(elevation * 180 / Math.PI).toFixed(0)} degrees: the eye goes to the other side of the pivot at the same height`);
          ctx.near(r.camera.pitch, pitch, 1e-12, 'and still looks down by the same angle (the eye does not go under the ground)');
          ctx.near(Math.abs(Math.sin((r.camera.yaw - yaw - Math.PI) / 2)), 0, 1e-12, 'turned half way round');
          r.press('Numpad9');
          near3(ctx, r.camera.eye, eye, 1e-9, 'a second Numpad 9 is back where it was');
        }
        r.press('Numpad1');
        r.press('Numpad9');
        near3(ctx, r.camera.forward, [0, 0, 1], 1e-12, 'Numpad 9 from the Front view is the Back view');
        r.press('Numpad3');
        r.press('Numpad9');
        near3(ctx, r.camera.forward, [1, 0, 0], 1e-12, 'Numpad 9 from the Right view is the Left view');
        r.press('Numpad7');
        r.press('Numpad9');
        ctx.eq(r.camera.pitch, Math.PI / 2, 'Numpad 9 from the Top view is exactly the Bottom view');
      } finally { r.done(); }
    },
  },
  {
    name: 'navkeys: Numpad + zooms in and Numpad - zooms out by a notch of the wheel, also from Walk (through Orbit)',
    break: 'zoom-key-wrong-way',
    rule: async (ctx) => {
      const r = rig();
      try {
        const pivot = r.flycam.pivot.slice();
        r.press('NumpadAdd');
        ctx.near(dist(r.camera.eye, pivot), 20 * Math.exp(-0.1), 1e-9, 'Numpad +: closer to the pivot by a notch of the wheel');
        r.press('NumpadSubtract');
        r.press('NumpadSubtract');
        ctx.near(dist(r.camera.eye, pivot), 20 * Math.exp(0.1), 1e-9, 'Numpad - twice: one notch farther than the start');
        near3(ctx, r.flycam.pivot, pivot, 1e-12, 'the pivot stays');
        ctx.assert(r.calls.wakes >= 3, 'each asks for a picture');
        ctx.assert(r.keys.helpRows().some((x) => x.action === 'view.zoomIn' && x.label === 'Numpad +') && r.keys.helpRows().some((x) => x.action === 'view.zoomOut' && x.label === 'Numpad -'), 'the Help lists them');
      } finally { r.done(); }
      const w = rig({ mode: 'walk' });
      try {
        w.doc.pointerLockElement = w.el;
        const eye = w.camera.eye.slice();
        w.press('NumpadAdd');
        await sleep(10);
        ctx.eq(w.pressed(), 'orbit', 'Numpad + from Walk goes to Orbit through the page: the Orbit button is pressed');
        ctx.eq(w.doc.pointerLockElement, null, 'and the mouse is given back');
        ctx.assert(dist(w.camera.eye, eye) > 1e-6, 'and the view moved');
      } finally { w.done(); }
    },
  },
  {
    name: 'navkeys: a held Numpad 2, 4, 6, 8, + or - repeats, and every other numpad key acts once however long it is held',
    break: 'numpad-repeat-dropped',
    rule: async (ctx) => {
      const r = rig();
      try {
        const yaw = r.camera.yaw;
        r.press('Numpad6');
        r.press('Numpad6', { repeat: true });
        r.press('Numpad6', { repeat: true });
        ctx.near(Math.abs(r.camera.yaw - yaw), 3 * ORBIT_STEP, 1e-9, 'Numpad 6 held: three steps of 15 degrees (the press and two repeats)');
        const pitch = r.camera.pitch;
        r.press('Numpad8');
        r.press('Numpad8', { repeat: true });
        ctx.near(Math.abs(r.camera.pitch - pitch), 2 * ORBIT_STEP, 1e-9, 'Numpad 8 held: two steps up');
        for (const code of ['Numpad4', 'Numpad2']) {
          const e0 = r.camera.eye.slice();
          r.press(code, { repeat: true });
          ctx.assert(dist(r.camera.eye, e0) > 1e-6, `${code}: a repeat alone is a step`);
        }
        const d = dist(r.camera.eye, r.flycam.pivot);
        r.press('NumpadAdd');
        r.press('NumpadAdd', { repeat: true });
        r.press('NumpadSubtract', { repeat: true });
        r.press('NumpadSubtract', { repeat: true });
        ctx.near(dist(r.camera.eye, r.flycam.pivot), d * Math.exp(-0.2) * Math.exp(0.2), 1e-9, 'Numpad + and - held: they zoom at each repeat');
        r.camera.setView({ target: [0, 0, 0], distance: 20, azimuth: 0.6, elevation: 0.4 });
        r.flycam.pivot = [0, 0, 0];
        const eye = r.camera.eye.slice();
        r.press('Numpad9');
        r.press('Numpad9', { repeat: true });
        near3(ctx, r.camera.eye, [-eye[0], eye[1], -eye[2]], 1e-9, 'Numpad 9 held: it flipped once (a repeat would flip it back)');
        r.press('Numpad0');
        r.press('Numpad0', { repeat: true });
        ctx.eq(r.calls.cameras.length, 1, 'Numpad 0 held: it cuts to the camera once');
      } finally { r.done(); }
    },
  },
  {
    name: 'navkeys: a view key waits for the mode itself: a step before the mode change that takes a timer (not a few turns) still ends in Orbit and then in the view',
    break: 'in-orbit-gives-up-early',
    rule: async (ctx) => {
      {
        const r = rig({ mode: 'walk', timerSwitch: true });
        try {
          r.doc.pointerLockElement = r.el;
          r.press('Numpad7');
          ctx.eq(r.flycam.mode, 'walk', 'the step is still waiting: the mode has not changed yet');
          await sleep(80);
          ctx.eq(r.flycam.mode, 'orbit', 'Numpad 7 from Walk with a 20 ms step: the mode is Orbit');
          ctx.eq(r.pressed(), 'orbit', 'the Orbit button is pressed, not Walk');
          ctx.eq(r.camera.pitch, -Math.PI / 2, 'and the view moved to the Top view');
          ctx.eq(r.calls.exits, 1, 'the mouse was given back once');
        } finally { r.done(); }
      }
      {
        const r = rig({ mode: 'walk', timerSwitch: true });
        try {
          const eye = r.camera.eye.slice();
          r.drag(1, 30, 10);
          await sleep(80);
          ctx.eq(r.pressed(), 'orbit', 'a middle drag from Walk with the slow step: the Orbit button is pressed');
          ctx.assert(dist(r.camera.eye, eye) > 1e-6, 'and the drag turned the view');
        } finally { r.done(); }
      }
      {
        // a switch that never ends: the view is left alone (the view action waits for a second at most, and `dispose` stops its timer)
        const r = rig({ mode: 'walk' });
        r.hooks.beforeMode(() => new Promise(() => {})); // never finishes
        try {
          const eye = r.camera.eye.slice();
          r.press('Numpad7');
          await sleep(30);
          ctx.eq(r.flycam.mode, 'walk', 'the switch never ended: the mode is Walk');
          ctx.eq(dist(r.camera.eye, eye), 0, 'and the view did not move');
        } finally { r.done(); }
      }
    },
  },
  {
    name: 'navkeys: a view key overtakes a choice of Walk that is still pending (the walk entry\'s pick): the mode ends in Orbit and in the view',
    break: 'view-key-ignores-pending-mode',
    rule: async (ctx) => {
      const r = rig({ timerSwitch: true });
      try {
        r.press('Digit2'); // Walk is chosen; its first step waits for a timer, so the mode still reads Orbit
        ctx.eq(r.flycam.mode, 'orbit', 'Walk is pending: the mode reads Orbit');
        r.press('Numpad1');
        near3(ctx, r.camera.forward, [0, 0, -1], 1e-12, 'Numpad 1 shows the Front view at once');
        await sleep(100);
        ctx.eq(r.flycam.mode, 'orbit', 'the choice of Walk was overtaken: the mode stays Orbit');
        ctx.eq(r.pressed(), 'orbit', 'and the Orbit button is the pressed one');
        near3(ctx, r.camera.forward, [0, 0, -1], 1e-12, 'the view is still the Front view');
      } finally { r.done(); }
    },
  },
  {
    name: 'navkeys: Numpad 0 with no camera in the file does nothing (the mode and the mouse are left alone)',
    break: 'camera-key-leaves-mode',
    rule: async (ctx) => {
      const r = rig({ mode: 'walk' });
      try {
        r.frame.scene.info.cameras = [];
        r.doc.pointerLockElement = r.el;
        const eye = r.camera.eye.slice();
        r.press('Numpad0');
        await sleep(10);
        ctx.eq(r.flycam.mode, 'walk', 'the mode is still Walk');
        ctx.eq(r.pressed(), 'walk', 'the Walk button is still pressed');
        ctx.eq(r.doc.pointerLockElement, r.el, 'the mouse is still captured');
        ctx.eq(r.calls.exits, 0, 'the browser was not asked to give it back');
        ctx.eq(dist(r.camera.eye, eye), 0, 'and the view did not move');
        r.frame.scene.info.cameras = [{ name: 'cam' }];
        r.press('Numpad0');
        await sleep(10);
        ctx.eq(r.calls.cameras.join(), '0', 'with a camera in the file Numpad 0 cuts to it');
        ctx.eq(r.flycam.mode, 'orbit', 'through Orbit');
      } finally { r.done(); }
    },
  },
  {
    name: 'navkeys: Numpad . with nothing selected, and F with nothing shown, do nothing (the mode and the mouse are left alone)',
    break: 'frame-key-leaves-mode',
    rule: async (ctx) => {
      const r = rig({ mode: 'walk' });
      try {
        r.doc.pointerLockElement = r.el;
        const eye = r.camera.eye.slice();
        r.press('NumpadDecimal');
        await sleep(10);
        ctx.eq(r.flycam.mode, 'walk', 'Numpad . with nothing selected: the mode is still Walk');
        ctx.eq(r.doc.pointerLockElement, r.el, 'the mouse is still captured');
        r.frame.scene.info.box = null; // nothing in the file to show
        r.press('KeyF');
        await sleep(10);
        ctx.eq(r.flycam.mode, 'walk', 'F with nothing shown: the mode is still Walk');
        ctx.eq(r.calls.exits, 0, 'the browser was not asked to give the mouse back');
        ctx.eq(dist(r.camera.eye, eye), 0, 'and the view did not move');
      } finally { r.done(); }
    },
  },
  {
    name: 'navkeys: F frames the selection (what is selected fills the picture) and, with nothing selected, everything; Numpad . frames the selection only',
    break: 'frame-empty-selection',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, { width: 256, height: 192 });
      const { frame } = env;
      const selection = createSelection(frame);
      const keys = createKeys();
      const canvas = { getBoundingClientRect: () => ({ left: 0, top: 0, width: 256, height: 192 }) };
      const nav = registerNavKeys(keys, { frame, keys, selection, canvas, axisSettings: createAxisSettings({ storage: null }) });
      try {
        const info = (await openBytes(frame, scene())).info;
        const press = (code) => keys.key({ code, shiftKey: false, ctrlKey: false, altKey: false, metaKey: false, repeat: false });
        frame.camera.setLookFrom([0, 0, 6], [0, 0, -1]);
        frame.flycam.pivot = [0, 0, 0];
        ctx.assert(fill(frame, info.box) > 1, 'the start: the whole file does not fit the picture');
        press('KeyF');
        ctx.eq(selection.size, 0, 'nothing is selected');
        const all = fill(frame, info.box);
        ctx.assert(all > 0.8 && all <= 1, `F with nothing selected frames everything: the file fills ${all.toFixed(2)} of the picture`);
        near3(ctx, frame.flycam.pivot, [0, 1, 2].map((i) => (info.box.min[i] + info.box.max[i]) / 2), 1e-9, 'round the middle of the file');
        // Numpad . with nothing selected does nothing
        frame.camera.setLookFrom([0, 0, 6], [0, 0, -1]);
        const eye = frame.camera.eye.slice();
        press('NumpadDecimal');
        near3(ctx, frame.camera.eye, eye, 0, 'Numpad . with nothing selected does not move the view');
        // a selection: F and Numpad . frame it
        selection.set(['a']);
        press('KeyF');
        const f1 = fill(frame, { min: [-2, -0.5, -0.5], max: [-1, 0.5, 0.5] });
        ctx.assert(f1 > 0.8 && f1 <= 1, `F with a selected object: it fills ${f1.toFixed(2)} of the picture`);
        near3(ctx, frame.flycam.pivot, [-1.5, 0, 0], 1e-9, 'round the object');
        selection.set(['b']);
        frame.camera.setLookFrom([0, 0, 6], [0, 0, -1]);
        press('NumpadDecimal');
        const f2 = fill(frame, { min: [1, -0.5, -0.5], max: [2, 0.5, 0.5] });
        ctx.assert(f2 > 0.8 && f2 <= 1, `Numpad . with a selected object: it fills ${f2.toFixed(2)} of the picture`);
        near3(ctx, frame.flycam.pivot, [1.5, 0, 0], 1e-9, 'round the object');
        selection.clear();
        press('KeyF');
        ctx.assert(fill(frame, info.box) > 0.8, 'with the selection cleared F frames everything again');
      } finally {
        nav.dispose();
        selection.dispose();
        env.done();
      }
    },
  },
  {
    name: 'navkeys: F with nothing selected frames what is shown: after an isolate the hidden objects are left out',
    break: 'frame-all-includes-hidden',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, { width: 256, height: 192 });
      const { frame } = env;
      const selection = createSelection(frame);
      const vis = visibilityOf(frame);
      const keys = createKeys();
      const canvas = { getBoundingClientRect: () => ({ left: 0, top: 0, width: 256, height: 192 }) };
      const nav = registerNavKeys(keys, { frame, keys, selection, canvas, axisSettings: createAxisSettings({ storage: null }) });
      try {
        const info = (await openBytes(frame, scene())).info;
        const press = (code) => keys.key({ code, shiftKey: false, ctrlKey: false, altKey: false, metaKey: false, repeat: false });
        vis.isolate(['a']);
        selection.clear();
        frame.camera.setLookFrom([0, 0, 6], [0, 0, -1]);
        press('KeyF');
        const f = fill(frame, { min: [-2, -0.5, -0.5], max: [-1, 0.5, 0.5] });
        ctx.assert(f > 0.8 && f <= 1, `after an isolate of a, F fills the picture with a: ${f.toFixed(2)}`);
        near3(ctx, frame.flycam.pivot, [-1.5, 0, 0], 1e-9, 'round the object that is shown, not the middle of the whole file');
        vis.showAll();
        press('KeyF');
        near3(ctx, frame.flycam.pivot, [0, 1, 2].map((i) => (info.box.min[i] + info.box.max[i]) / 2), 1e-9, 'with everything shown again F frames the whole file');
        vis.hideAll();
        frame.camera.setLookFrom([0, 0, 6], [0, 0, -1]);
        const eye = frame.camera.eye.slice();
        press('KeyF');
        near3(ctx, frame.camera.eye, eye, 0, 'with everything hidden F does nothing');
      } finally {
        nav.dispose();
        selection.dispose();
        env.done();
      }
    },
  },
];
