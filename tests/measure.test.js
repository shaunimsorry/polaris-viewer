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

// The measure readout and the line over the picture (src/ui/measure.js): the clicks go through the key registry as the page's input sends them,
// the picks are the real picker's, the key presses are the real keys' (M, Esc), and the readout and the overlay are read as they are in the page.

import { makeFrame, openBytes } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh, boxData } from './lib/synth.js';
import { Camera } from '../src/core/camera.js';
import { loadGlb } from '../src/core/gltf.js';
import { createPicker } from '../src/core/pick.js';
import { createSelection } from '../src/core/selection.js';
import { createAxisSettings } from '../src/core/axes.js';
import { createKeys } from '../src/ui/keys.js';
import { createHooks, createPanelContext } from '../src/ui/panelcontext.js';
import { wireSelect } from '../src/ui/select.js';
import { mountMeasure, projectSegment } from '../src/ui/measure.js';

const FAR = [20000, 18000, -20000];
const BOX = FAR.map((v) => v + 0.00097); // the far box's middle: not a number f32 holds (the spacing up there is 1.95 mm), so the GPU's own copy of the box is 0.97 mm out on each axis
const MM = 1e-3;
const W = 161; // odd, so that the middle pixel's centre is the middle of the picture
const H = 91;
const RECT = { left: 10, top: 20, width: 2 * W, height: 2 * H }; // where the canvas is on the page: not at the corner, and twice the size of the picture
const SIZE = { width: W, height: H };

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function until(cond, what, ms = 3000) {
  const t0 = performance.now();
  while (!cond()) {
    if (performance.now() - t0 > ms) throw new Error(`waited ${ms} ms for ${what}`);
    await sleep(2);
  }
}

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
/** An eye coordinate that f32 rounds 0.97 mm away (half the spacing of f32 numbers between 16384 and 32768 is 0.977 mm). */
const badEye = (v, sign = 1) => Math.fround(v) + sign * 0.00097;

function cameraAt(eye, yaw, pitch) {
  const c = new Camera();
  c.setPose({ eye, yaw, pitch });
  return c;
}

// ------------------------------------------------------------------ the view, worked out here in f64 (not from the code under test)

function basis(cam) {
  const c = Math.cos(cam.pitch);
  const f = [-Math.sin(cam.yaw) * c, Math.sin(cam.pitch), -Math.cos(cam.yaw) * c];
  const r = [Math.cos(cam.yaw), 0, -Math.sin(cam.yaw)];
  const u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
  return { f, r, u };
}

/** The direction through the point (fx, fy) of the picture, in pixels from its top left corner. */
function through(cam, fx, fy) {
  const { f, r, u } = basis(cam);
  const ty = Math.tan(cam.fovY / 2);
  const tx = ty * (W / H);
  const nx = (fx / W) * 2 - 1;
  const ny = 1 - (fy / H) * 2;
  return [0, 1, 2].map((k) => f[k] + nx * tx * r[k] + ny * ty * u[k]);
}

/** Where the ray from the eye along `dir` meets the horizontal plane at height `y`. */
function onPlane(eye, dir, y) {
  const t = (y - eye[1]) / dir[1];
  return [0, 1, 2].map((k) => eye[k] + dir[k] * t);
}

/** Where, on the page, world point `p` is seen from `cam` (null behind the eye). */
function pageOf(cam, p) {
  const { f, r, u } = basis(cam);
  const rel = [0, 1, 2].map((k) => p[k] - cam.eye[k]);
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const along = dot(rel, f);
  if (along <= 0) return null;
  const ty = Math.tan(cam.fovY / 2);
  const tx = ty * (W / H);
  const fx = ((dot(rel, r) / (along * tx) + 1) / 2) * W;
  const fy = ((1 - dot(rel, u) / (along * ty)) / 2) * H;
  return [RECT.left + (fx / W) * RECT.width, RECT.top + (fy / H) * RECT.height];
}

/** The click, in the page's pixels, at the point (fx, fy) of the picture. */
const clientOf = (fx, fy) => ({ x: RECT.left + (fx / W) * RECT.width, y: RECT.top + (fy / H) * RECT.height });

// ------------------------------------------------------------------ scenes and the page around them

/** One box of side `size` with its middle at `at`, named 'box'. */
function boxScene(size, at = [0, 0, 0]) {
  const w = new GlbWriter();
  const mesh = addMesh(w, boxData(), { material: w.material({ pbrMetallicRoughness: { baseColorFactor: [0.7, 0.4, 0.3, 1], metallicFactor: 0 } }) });
  const box = w.node({ name: 'box', mesh, translation: at, scale: [size, size, size] });
  w.scene([box]);
  return { bytes: w.build(), nodes: { box } };
}

/** The camera of the plain scenes: 10 m above the top of the 12 m box at the origin, looking straight down. */
const overhead = () => cameraAt([0, 16, 0], 0, -Math.PI / 2);

/**
 * A frame with the file open, the real picker, the key registry, Select and Measure mounted as the page does it (Select first, so that Measure's
 * handlers come first), and the container of Measure shown or hidden by `panel.set`, as the page's panel does.
 */
async function open(ctx, file, camera = overhead()) {
  const env = await makeFrame(ctx, { width: W, height: H });
  await openBytes(env.frame, file.bytes);
  env.frame.camera.setPose(camera.pose());
  env.frame.renderFrame();
  await env.frame.whenIdle();
  const picker = await createPicker(env.frame);
  const selection = createSelection(env.frame);
  const keys = createKeys();
  const hooks = createHooks(env.frame);
  const state = { locked: false, leaves: 0 };
  const host = document.createElement('div');
  host.style.cssText = 'display:none;position:fixed;left:10px;top:260px;width:300px;height:70px;overflow:hidden'; // the readout box: below the canvas of the tests, unless a test puts it elsewhere
  document.body.append(host);
  const panel = {
    get on() { return host.style.display === 'block'; },
    set(on) { host.style.display = on ? 'block' : 'none'; },
    toggle() { panel.set(!panel.on); },
  };
  keys.on('panel.measure', () => panel.toggle()); // the page's own handlers
  keys.on('cancel', () => { state.leaves++; }); // giving the mouse back
  const canvas = { width: W, height: H, getBoundingClientRect: () => ({ ...RECT }) };
  const pctx = createPanelContext({ frame: env.frame, keys, input: { locked: () => state.locked }, modeBar: null, panels: { measure: panel }, hooks });
  Object.assign(pctx, { picker, selection, canvas, axisSettings: createAxisSettings() });
  const select = wireSelect(pctx);
  const measure = mountMeasure(host, pctx);
  const done = env.done;
  env.done = () => { measure.dispose(); select.dispose(); hooks.dispose(); host.remove(); selection.dispose(); picker.dispose(); done(); };
  const click = (fx, fy, { shift = false } = {}) => {
    const p = clientOf(fx, fy);
    keys.pointer({ type: 'click', button: 0, x: p.x, y: p.y, shift, ctrl: false, alt: false, mode: 'orbit' });
  };
  const press = (code) => keys.key({ code, ctrlKey: false, altKey: false, metaKey: false, shiftKey: false });
  const overlay = () => {
    const svg = [...document.body.querySelectorAll('svg.measure-overlay')].pop();
    return { svg, line: svg.querySelector('line'), label: svg.querySelector('text'), ends: [...svg.querySelectorAll('circle')] };
  };
  const readout = () => ({ text: host.querySelector('.m-text').textContent, parts: host.querySelector('.m-parts').textContent, clear: host.querySelector('.m-clear') });
  return { env, picker, selection, keys, host, panel, state, measure, click, press, overlay, readout, settings: pctx.axisSettings, frame: env.frame, nodes: file.nodes };
}

/** The three differences of a readout line, `ΔX +3.000 m  ΔY ...`, as numbers by the names it gives. */
function deltasOf(parts) {
  const out = {};
  for (const m of parts.matchAll(/Δ(\w+) ([+-]?)([\d.]+) m/g)) out[m[1]] = (m[2] === '-' ? -1 : 1) * Number(m[3]);
  return out;
}

/**
 * Two clicks on a 12 m box 20 km from the origin (off the f32 grid, by 0.97 mm on each axis), the camera moved between the clicks: the points are met
 * from the f64 triangle to 0.1 mm and the edge between them measures 10.000 m. The GPU's own points are about 1 mm out, an f32 eye is 1.9 mm out.
 */
async function farEdge(ctx) {
  // the two eyes are 10.000 m apart along x (to 0.02 mm), look at the top of the box (12 m, so its edge is 12 m and the points are 1 m inside it) and f32 rounds them towards each other
  const top = BOX[1] + 6;
  const near = FAR[0] + 5 - 1 / 512;
  const eyes = [
    [FAR[0] - 5 - 0.00097, badEye(top + 8), badEye(FAR[2] + 6)],
    [near + 0.00097, badEye(top + 8), badEye(FAR[2] + 6)],
  ];
  const pitch = -Math.atan2(8, 6);
  const cams = eyes.map((e) => cameraAt(e, 0, pitch));
  const centre = (c) => through(c, W / 2, H / 2);
  const want = cams.map((c, i) => onPlane(eyes[i], centre(c), top));
  const truth = dist(want[0], want[1]);
  const wrong = dist(...eyes.map((e, i) => { const d = centre(cams[i]); const t = (top - e[1]) / d[1]; return e.map(Math.fround).map((v, k) => v + d[k] * t); }));
  ctx.assert(Math.abs(truth - 10) < 1e-4, `the points are ${truth} m apart`);
  ctx.assert(Math.abs(wrong - truth) > MM, `f32 eyes would be out by only ${((wrong - truth) / MM).toFixed(2)} mm: the test could not tell`);
  const t = await open(ctx, boxScene(12, BOX), cams[0]);
  try {
    t.panel.set(true);
    t.click(W / 2, H / 2);
    await t.measure.whenIdle();
    t.frame.camera.setPose(cams[1].pose()); // the camera moves between the two clicks
    t.click(W / 2, H / 2);
    await t.measure.whenIdle();
    const p = t.measure.points();
    ctx.eq(p.length, 2, 'points measured');
    const gpu = []; // where the GPU's own pick puts the points, to show that the test can tell them from the exact ones
    for (const cam of cams) { t.frame.camera.setPose(cam.pose()); gpu.push((await t.picker.request({ x: Math.floor(W / 2), y: Math.floor(H / 2) })).position); }
    ctx.assert(gpu.every((g, i) => dist(g, want[i]) > MM / 4), `the GPU's own points are only ${gpu.map((g, i) => (dist(g, want[i]) / MM).toFixed(2))} mm out: the test could not tell`);
    ctx.assert(dist(p[0], want[0]) < MM / 10 && dist(p[1], want[1]) < MM / 10, `the points are ${(dist(p[0], want[0]) / MM).toFixed(3)} and ${(dist(p[1], want[1]) / MM).toFixed(3)} mm from where the rays meet the top of the box`);
    const measured = dist(p[0], p[1]);
    ctx.assert(Math.abs(measured - 10) < MM, `the edge measures ${measured} m, ${((measured - 10) / MM).toFixed(2)} mm from 10 m`);
    ctx.eq(t.readout().text, 'Distance 10.000 m', 'the readout (and no "approx.": the refined points were used)');
    ctx.eq(t.picker.stats().errors, 0, 'no pick failed');
  } finally { t.env.done(); }
}

export const tests = [
  {
    name: 'measure: two clicks on a 12 m box 20 km from the origin, the camera moved between them, measure 10.000 m to 1 mm, where an f32 eye would measure 1.9 mm too little',
    break: 'measure-uses-f32-eye',
    rule: farEdge,
  },
  {
    name: 'measure: the same two clicks give points 0.1 mm from the exact ones, where the GPU own points are about 1 mm out (the point is made again in f64, not read from the pick)',
    break: 'measure-skips-refine',
    rule: farEdge,
  },
  {
    name: 'measure: the line and the label follow the camera after every frame, and are hidden when the points are behind it',
    break: 'measure-label-stale',
    rule: async (ctx) => {
      const t = await open(ctx, boxScene(12));
      try {
        t.panel.set(true);
        const cam = t.frame.camera;
        t.click(60, 45);
        t.click(100, 50);
        await until(() => t.measure.points().length === 2, 'the two clicks');
        const [a, b] = t.measure.points();
        const inPicture = (p) => p !== null && p[0] >= RECT.left && p[0] <= RECT.left + RECT.width && p[1] >= RECT.top && p[1] <= RECT.top + RECT.height;
        const near = (got, want, what) => ctx.assert(got !== null && Math.abs(got[0] - want[0]) < 0.6 && Math.abs(got[1] - want[1]) < 0.6, `${what}: (${got}) instead of (${want})`);
        const expectNow = (what) => {
          const o = t.overlay();
          const pa = pageOf(cam, a);
          const pb = pageOf(cam, b);
          ctx.assert(inPicture(pa) && inPicture(pb), `${what}: this test needs both ends in the picture (${pa}, ${pb})`);
          ctx.eq(o.svg.style.display, 'block', `${what}: the overlay is shown`);
          near([Number(o.line.getAttribute('x1')), Number(o.line.getAttribute('y1'))], pa, `${what}: the line starts at A`);
          near([Number(o.line.getAttribute('x2')), Number(o.line.getAttribute('y2'))], pb, `${what}: the line ends at B`);
          near([Number(o.ends[0].getAttribute('cx')), Number(o.ends[0].getAttribute('cy'))], pa, `${what}: the mark of A`);
          near([Number(o.label.getAttribute('x')), Number(o.label.getAttribute('y')) + 8], [(pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2], `${what}: the label is in the middle of the line`);
          ctx.eq(o.label.textContent, t.readout().text.replace('Distance ', ''), `${what}: the label names the distance`);
        };
        expectNow('after the clicks');
        const first = t.overlay().line.getAttribute('x1');
        // the camera moves and a frame is drawn: the overlay is made again for the new view
        cam.setPose({ eye: [3, 17, 4], yaw: 0.25, pitch: -1.2 });
        t.frame.renderFrame();
        ctx.assert(t.overlay().line.getAttribute('x1') !== first, 'the line moved with the camera');
        expectNow('after the camera moved');
        cam.setPose({ eye: [-1, 15, 1], yaw: -0.2, pitch: -1.2 });
        t.frame.renderFrame();
        expectNow('after it moved again');
        // looking away from the points: nothing of the line is in front of the camera
        cam.setPose({ eye: [0, 16, 0], yaw: 0, pitch: 0.5 });
        t.frame.renderFrame();
        ctx.eq(t.overlay().line.style.display, 'none', 'the line is hidden when both points are behind the camera');
        ctx.eq(t.overlay().label.style.display, 'none', 'and so is the label');
      } finally { t.env.done(); }
    },
  },
  {
    name: 'measure: nothing is picked while the mouse is captured, and a click with the mouse free measures',
    break: 'measure-in-pointer-lock',
    rule: async (ctx) => {
      const t = await open(ctx, boxScene(12));
      try {
        t.panel.set(true);
        t.state.locked = true;
        const before = t.picker.stats().requests;
        t.click(60, 45);
        await sleep(80);
        await t.measure.whenIdle();
        ctx.eq(t.picker.stats().requests, before, 'picks asked for under the capture');
        ctx.eq(t.measure.points().length, 0, 'points measured under the capture');
        ctx.eq(t.selection.size, 0, 'nothing is selected either');
        t.state.locked = false;
        t.click(60, 45);
        await until(() => t.measure.points().length === 1, 'the click with the mouse free');
        ctx.eq(t.picker.stats().requests, before + 1, 'the click with the mouse free asked for one pick');
      } finally { t.env.done(); }
    },
  },
  {
    name: 'measure: the differences are named, ordered and signed as the axis preset says (Blender, glTF and the Z-up X-forward one), and follow a change of preset',
    break: 'measure-delta-ignores-preset',
    rule: async (ctx) => {
      const t = await open(ctx, boxScene(12));
      try {
        t.panel.set(true);
        t.click(50, 30); // two points on the top of the box, in glTF's axes 3 m to the right (+x) and 4 m away from the camera (-z) of each other, about
        t.click(95, 62);
        await until(() => t.measure.points().length === 2, 'the two clicks');
        const [a, b] = t.measure.points();
        const d = [0, 1, 2].map((k) => b[k] - a[k]); // in glTF's axes
        ctx.assert(Math.abs(d[0]) > 1 && Math.abs(d[2]) > 1 && Math.abs(d[1]) < 1e-4, `the points differ by (${d}): x and z by more than a metre, y not at all`);
        const want = { // by the table of the design note (section 12): the preset's X, Y and Z from glTF's x, y and z
          blender: { X: d[0], Y: -d[2], Z: d[1] },
          gltf: { X: d[0], Y: d[1], Z: d[2] },
          'zup-xfwd-lh': { X: d[0], Y: d[2], Z: d[1] },
          maya: { X: d[0], Y: d[1], Z: d[2] },
        };
        for (const preset of ['blender', 'gltf', 'zup-xfwd-lh', 'maya']) {
          t.settings.set(preset);
          const got = deltasOf(t.readout().parts);
          for (const axis of ['X', 'Y', 'Z']) ctx.assert(Math.abs(got[axis] - want[preset][axis]) < 1.5 * MM, `${preset}: Δ${axis} is ${got[axis]}, wanted ${want[preset][axis].toFixed(3)} (${t.readout().parts})`);
          ctx.eq(t.readout().text, `Distance ${Math.hypot(...d).toFixed(3)} m`, `${preset}: the distance does not depend on the names`);
        }
        t.settings.set('blender');
        ctx.assert(deltasOf(t.readout().parts).Y > 0 === (-d[2] > 0), 'Blender\'s Y is glTF\'s -z: its sign is the other one');
      } finally { t.env.done(); }
    },
  },
  {
    name: 'measure: while Measure is on its click is taken and Select does not select (off, Select does), the first two clicks are A and B, a third starts again, and a click on the sky is ignored',
    break: 'measure-click-also-selects',
    rule: async (ctx) => {
      const t = await open(ctx, boxScene(12));
      try {
        // Measure off: Select has the click
        t.click(80, 45);
        await until(() => t.selection.size === 1, 'the click with Measure off');
        ctx.eq(t.measure.points().length, 0, 'Measure off: no point');
        t.selection.clear();
        // Measure on: Measure has it
        t.press('KeyM');
        ctx.eq(t.panel.on, true, 'M turns Measure on');
        ctx.eq(t.readout().text, 'Measure: click the first point.', 'the readout asks for the first point');
        t.click(60, 45);
        await until(() => t.measure.points().length === 1, 'the first click');
        ctx.eq(t.readout().text, 'Measure: click the second point.', 'the readout asks for the second point');
        const sel = t.picker.stats().requests;
        await sleep(60);
        ctx.eq(t.selection.size, 0, 'the click did not select');
        t.click(100, 45, { shift: true }); // Shift+click is Measure's too
        await until(() => t.measure.points().length === 2, 'the second click');
        ctx.eq(t.selection.size, 0, 'the second click did not select (nor did Shift)');
        ctx.eq(t.picker.stats().requests, sel + 1, 'one pick for each click: Select asked for none');
        const [a, b] = t.measure.points();
        ctx.assert(/^Distance \d+\.\d{3} m$/.test(t.readout().text), `the readout gives the distance (${t.readout().text})`);
        // the sky: nothing changes
        t.frame.camera.setPose({ eye: [0, 16, 0], yaw: 0, pitch: 0.5 });
        t.frame.renderFrame();
        t.click(80, 45);
        await t.measure.whenIdle();
        await sleep(40);
        ctx.eq(JSON.stringify(t.measure.points()), JSON.stringify([a, b]), 'a click on the sky changes nothing');
        // a third click starts a new measurement
        t.frame.camera.setPose(overhead().pose());
        t.frame.renderFrame();
        t.click(70, 40);
        await until(() => t.measure.points().length === 1, 'the third click');
        ctx.assert(dist(t.measure.points()[0], a) > 0.1, 'the third click is a new point A');
        ctx.eq(t.readout().text, 'Measure: click the second point.', 'and the readout asks for the second again');
        ctx.eq(t.selection.size, 0, 'Select took none of the clicks');
      } finally { t.env.done(); }
    },
  },
  {
    name: 'measure: Esc ends a measurement (and gives the mouse back only when there is none), as do Clear and turning Measure off',
    break: 'measure-esc-ignored',
    rule: async (ctx) => {
      const t = await open(ctx, boxScene(12));
      try {
        t.panel.set(true);
        t.click(60, 45);
        await until(() => t.measure.points().length === 1, 'the first click');
        t.press('Escape');
        ctx.eq(t.measure.points().length, 0, 'Esc with one point set ends the measurement');
        ctx.eq(t.readout().text, 'Measure: click the first point.', 'the readout asks for the first point again');
        ctx.eq(t.state.leaves, 0, 'Esc was taken by the measurement: the mouse capture did not hear it');
        t.click(60, 45);
        t.click(100, 45);
        await until(() => t.measure.points().length === 2, 'two clicks');
        ctx.eq(t.overlay().svg.style.display, 'block', 'the overlay is shown');
        t.press('Escape');
        ctx.eq(t.measure.points().length, 0, 'Esc with two points ends the measurement');
        ctx.eq(t.overlay().svg.style.display, 'none', 'the overlay is gone');
        ctx.eq(t.state.leaves, 0, 'again the mouse capture did not hear it');
        t.press('Escape');
        ctx.eq(t.state.leaves, 1, 'with nothing to end, Esc is for the mouse capture');
        // a click whose pick is on its way when Esc is pressed does not start a measurement
        t.click(60, 45);
        t.press('Escape');
        await t.measure.whenIdle();
        ctx.eq(t.measure.points().length, 0, 'a click answered after Esc is dropped');
        // Clear
        t.click(60, 45);
        t.click(100, 45);
        await until(() => t.measure.points().length === 2, 'two clicks');
        ctx.eq(t.readout().clear.disabled, false, 'Clear is there to press');
        t.readout().clear.click();
        ctx.eq(t.measure.points().length, 0, 'Clear ends the measurement');
        // Measure turned off with a measurement on show
        t.click(60, 45);
        await until(() => t.measure.points().length === 1, 'a click');
        t.press('KeyM');
        ctx.eq(t.panel.on, false, 'M turns Measure off');
        await sleep(20);
        ctx.eq(t.measure.points().length, 0, 'turning Measure off ends the measurement');
        ctx.eq(t.overlay().svg.style.display, 'none', 'and takes the overlay away');
      } finally { t.env.done(); }
    },
  },
  {
    name: 'measure: a click within a millimetre of the top edge of a 12 m box 20 km out, seen from nearly straight down, measures a point within 4 mm of where the ray meets the box, or says "(approx.)" (the GPU may give the pixel to the side face, whose plane the ray meets far away)',
    break: 'refine-accepts-outside',
    rule: async (ctx) => {
      const edgeZ = BOX[2] + 6;
      const top = BOX[1] + 6;
      const eye0 = [BOX[0] + 0.3, top + 10, edgeZ];
      const pitch = -(89 * Math.PI) / 180; // 1 degree off vertical: the side face is seen, 1 mm of edge is 57 mm of side
      const cam0 = cameraAt(eye0, 0, pitch);
      const dir = through(cam0, W / 2, H / 2);
      const hit0 = onPlane(eye0, dir, top);
      const t = await open(ctx, boxScene(12, BOX), cam0);
      try {
        t.panel.set(true);
        const worst = { err: 0, at: 0 }; // the largest miss of a point that was not marked approximate
        let marked = 0; // points marked approximate (the GPU's own point, used for want of a refined one near the triangle)
        let onSide = 0; // clicks whose pick was a triangle of the side face
        let grazing = 0; // clicks where the plane of the picked triangle meets the ray more than 10 mm from the exact point: what an unchecked refinement would have measured
        for (let k = -16; k <= 16; k++) {
          const off = k * 0.25 * MM; // the ray meets the top plane this far from the edge (positive: outside the top face, where the ray meets the side face)
          const eye = [eye0[0], eye0[1], eye0[2] + (off + 0) + (edgeZ - hit0[2])];
          t.frame.camera.setPose({ eye, yaw: 0, pitch });
          const truth = (() => { // the box in f64: the top face up to the edge, else the side face
            const q = onPlane(eye, dir, top);
            if (q[2] <= edgeZ) return q;
            const s = (edgeZ - eye[2]) / dir[2];
            return [0, 1, 2].map((i) => eye[i] + dir[i] * s);
          })();
          t.measure.clear();
          t.click(W / 2, H / 2);
          await t.measure.whenIdle();
          ctx.eq(t.measure.points().length, 1, `offset ${off / MM} mm: the click measured a point`);
          const miss = dist(t.measure.points()[0], truth);
          if (t.measure.approx()[0]) marked++;
          else if (miss > worst.err) { worst.err = miss; worst.at = off / MM; }
          // what the pick gave, and what the plane of its triangle says
          const r = await t.picker.request({ x: Math.floor(W / 2), y: Math.floor(H / 2) });
          const tri = r.hit ? await t.picker.triangleOf(r) : null;
          if (tri) {
            const w = tri.local.map(([x, y, z]) => [0, 1, 2].map((i) => tri.world[i] * x + tri.world[4 + i] * y + tri.world[8 + i] * z + tri.world[12 + i]));
            const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
            const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
            const n = cross(sub(w[1], w[0]), sub(w[2], w[0]));
            const side = Math.abs(n[2]) > Math.abs(n[1]);
            if (side) onSide++;
            const s = ((w[0][0] - eye[0]) * n[0] + (w[0][1] - eye[1]) * n[1] + (w[0][2] - eye[2]) * n[2]) / (dir[0] * n[0] + dir[1] * n[1] + dir[2] * n[2]);
            if (dist([0, 1, 2].map((i) => eye[i] + dir[i] * s), truth) > 10 * MM) grazing++;
          }
        }
        ctx.assert(worst.err < 4 * MM, `a click ${worst.at} mm from the edge measured a point ${(worst.err / MM).toFixed(1)} mm from where the ray meets the box, and did not say "approx."`);
        ctx.assert(onSide > 0 && grazing > 0 && marked > 0, `${onSide} of 33 picks were of the side face, ${grazing} gave a plane point more than 10 mm out, ${marked} were marked approximate: the test could not tell`);
      } finally { t.env.done(); }
    },
  },
  {
    name: 'measure: with one end of the line off the picture the line is cut at the edge of the picture and the label is on the part that shows, inside the picture; the mark of the end that is off is hidden',
    break: 'measure-segment-unclipped',
    rule: async (ctx) => {
      const t = await open(ctx, boxScene(12));
      try {
        t.panel.set(true);
        t.click(60, 45);
        t.click(100, 50);
        await until(() => t.measure.points().length === 2, 'the two clicks');
        const [a, b] = t.measure.points();
        const cam = t.frame.camera;
        const inside = (x, y) => x >= RECT.left - 0.01 && x <= RECT.left + RECT.width + 0.01 && y >= RECT.top - 0.01 && y <= RECT.top + RECT.height + 0.01;
        // the camera slides sideways until B is off the right edge of the picture and A still shows
        let shifted = null;
        for (let dx = 0; dx > -10; dx -= 0.1) {
          cam.setPose({ eye: [dx, 16, 0], yaw: 0, pitch: -Math.PI / 2 });
          const pa = pageOf(cam, a);
          const pb = pageOf(cam, b);
          if (pb && !inside(...pb) && pa && inside(...pa)) { shifted = { pa, pb }; break; }
        }
        ctx.assert(shifted !== null, 'the camera could not be put where only one end shows');
        t.frame.renderFrame();
        const o = t.overlay();
        const x1 = Number(o.line.getAttribute('x1'));
        const y1 = Number(o.line.getAttribute('y1'));
        const x2 = Number(o.line.getAttribute('x2'));
        const y2 = Number(o.line.getAttribute('y2'));
        ctx.eq(o.line.style.display, '', 'the line is shown');
        ctx.assert(inside(x1, y1) && inside(x2, y2), `the line runs from (${x1}, ${y1}) to (${x2}, ${y2}), not inside the picture ${JSON.stringify(RECT)}`);
        ctx.assert(Math.abs(x1 - shifted.pa[0]) < 0.6 && Math.abs(y1 - shifted.pa[1]) < 0.6, 'the line still starts at A');
        ctx.assert(Math.abs(x2 - (RECT.left + RECT.width)) < 0.6, `and ends at the right edge of the picture (x ${x2})`);
        ctx.eq(o.ends[0].style.display, '', 'the mark of A is shown');
        ctx.eq(o.ends[1].style.display, 'none', 'the mark of B, off the picture, is not');
        const box = o.label.getBoundingClientRect();
        ctx.eq(o.label.style.display, '', 'the label is shown');
        ctx.assert(inside(box.left, box.top) && inside(box.right, box.bottom), `the label is at (${box.left}, ${box.top}) to (${box.right}, ${box.bottom}), not inside the picture`);
        ctx.assert(box.left <= Math.max(x1, x2) + 1 && box.right >= Math.min(x1, x2) - 1, 'and over the part of the line that shows');
      } finally { t.env.done(); }
    },
  },
  {
    name: 'measure: the label is never under the readout box: the box in the middle of the line puts the label on another part of it, and the label does not overlap the box',
    break: 'measure-label-under-box',
    rule: async (ctx) => {
      const t = await open(ctx, boxScene(12));
      try {
        t.panel.set(true);
        t.click(50, 30);
        t.click(110, 60);
        await until(() => t.measure.points().length === 2, 'the two clicks');
        t.frame.renderFrame();
        const mid = (() => { const o = t.overlay(); return [(Number(o.line.getAttribute('x1')) + Number(o.line.getAttribute('x2'))) / 2, (Number(o.line.getAttribute('y1')) + Number(o.line.getAttribute('y2'))) / 2]; })();
        // the readout box over the middle of the line
        t.host.style.left = `${mid[0] - 60}px`;
        t.host.style.top = `${mid[1] - 20}px`;
        t.host.style.width = '120px';
        t.host.style.height = '40px';
        t.frame.renderFrame();
        const o = t.overlay();
        const box = t.host.getBoundingClientRect();
        const lab = o.label.getBoundingClientRect();
        ctx.assert(box.width > 100 && box.height > 30, `the box is ${box.width} by ${box.height}`);
        ctx.assert(lab.width > 20, 'the label has a width');
        ctx.assert(lab.right < box.left || lab.left > box.right || lab.bottom < box.top || lab.top > box.bottom, `the label (${lab.left}, ${lab.top}, ${lab.right}, ${lab.bottom}) overlaps the readout box (${box.left}, ${box.top}, ${box.right}, ${box.bottom})`);
        // the box moved away: the label is in the middle of the line again
        t.host.style.top = '260px';
        t.frame.renderFrame();
        const mid2 = t.overlay();
        ctx.assert(Math.abs(Number(mid2.label.getAttribute('x')) - mid[0]) < 0.6, 'with the box away the label is in the middle of the line again');
      } finally { t.env.done(); }
    },
  },
  {
    name: 'measure: a new version of the same file (a reload) keeps the measurement and the readout, and the overlay follows on',
    break: 'measure-cleared-on-reload',
    rule: async (ctx) => {
      const file = boxScene(12);
      const t = await open(ctx, file);
      try {
        t.panel.set(true);
        t.click(60, 45);
        t.click(100, 50);
        await until(() => t.measure.points().length === 2, 'the two clicks');
        const before = JSON.stringify(t.measure.points());
        const text = t.readout().text;
        const next = await loadGlb(file.bytes, { readBin: true });
        await t.frame.reload(next.model, next.bin);
        ctx.eq(JSON.stringify(t.measure.points()), before, 'the points after the reload');
        ctx.eq(t.readout().text, text, 'the readout after the reload');
        t.frame.renderFrame();
        ctx.eq(t.overlay().svg.style.display, 'block', 'the overlay is still shown');
        t.click(70, 40); // and a click works as before: a third click starts again
        await until(() => t.measure.points().length === 1, 'a click after the reload');
      } finally { t.env.done(); }
    },
  },
  {
    name: 'measure: another file shown in place of this one ends the measurement (the points belong to the file they were picked in), with one point set as with two',
    break: 'measure-keeps-on-new-file',
    rule: async (ctx) => {
      const t = await open(ctx, boxScene(12));
      try {
        t.panel.set(true);
        t.click(60, 45);
        await until(() => t.measure.points().length === 1, 'the first click');
        const other = await loadGlb(boxScene(12).bytes, { readBin: true }); // another file that looks the same: the clicks still hit it
        await t.frame.load(other.model, other.bin);
        t.frame.camera.setPose(overhead().pose()); // a new file starts from its own start view
        ctx.eq(t.measure.points().length, 0, 'one point set: the points after another file was shown');
        t.click(60, 45);
        t.click(100, 50);
        await until(() => t.measure.points().length === 2, 'the two clicks');
        const again = await loadGlb(boxScene(12).bytes, { readBin: true });
        await t.frame.load(again.model, again.bin);
        t.frame.camera.setPose(overhead().pose());
        ctx.eq(t.measure.points().length, 0, 'two points set: the points after another file was shown');
        ctx.eq(t.readout().text, 'Measure: click the first point.', 'the readout asks for the first point');
        ctx.eq(t.overlay().svg.style.display, 'none', 'and the overlay is gone');
      } finally { t.env.done(); }
    },
  },
  {
    name: 'measure: a segment that starts in front of the camera and ends behind it is cut at the near plane (its far end is where it crosses), a segment wholly behind the camera is nothing',
    break: 'measure-near-clip-skipped',
    rule: async (ctx) => {
      const cam = cameraAt([0, 0, 0], 0, 0); // looks along -z
      const aspect = W / H;
      const tx = Math.tan(cam.fovY / 2) * aspect;
      const half = cam.near * tx; // at the near plane, this far from the axis is the edge of the picture
      // A is 10 m ahead on the axis; B is 10 m behind the camera, half-way to the edge of the picture at the near plane
      const along = (10 - cam.near) / 20; // how far from A to B the segment crosses the near plane
      const seg = projectSegment(cam, aspect, [0, 0, -10], [half / 2 / along, 0, 10]);
      ctx.assert(seg !== null, 'the part in front of the camera is there');
      ctx.near(seg.a.ndcX, 0, 1e-9, 'A is on the axis');
      ctx.near(seg.b.ndcX, 0.5, 1e-9, 'B is where the segment crosses the near plane');
      ctx.near(seg.b.ndcY, 0, 1e-9, 'and in the middle of the picture, up and down');
      ctx.eq(projectSegment(cam, aspect, [0, 0, 5], [1, 1, 8]), null, 'a segment wholly behind the camera');
      // the same cut when the near end is the first
      const rev = projectSegment(cam, aspect, [half / 2 / along, 0, 10], [0, 0, -10]);
      ctx.near(rev.a.ndcX, 0.5, 1e-9, 'the cut end first: where it crosses');
      ctx.near(rev.b.ndcX, 0, 1e-9, 'and the end ahead second');
    },
  },
  {
    name: 'measure: when the triangle cannot be read back the GPU\'s own point is used and the readout and the label say "(approx.)"; with the refined points they do not',
    break: 'measure-approx-silent',
    rule: async (ctx) => {
      const t = await open(ctx, boxScene(12));
      try {
        t.panel.set(true);
        t.click(60, 45);
        t.click(100, 50);
        await until(() => t.measure.points().length === 2, 'the two clicks');
        ctx.assert(/^Distance \d+\.\d{3} m$/.test(t.readout().text), `the refined points: no "approx." (${t.readout().text})`);
        ctx.eq(JSON.stringify(t.measure.approx()), '[false,false]', 'neither point is the GPU\'s own');
        t.measure.clear();
        t.picker.triangleOf = async () => null; // the read-back fails
        t.click(60, 45);
        t.click(100, 50);
        await until(() => t.measure.points().length === 2, 'the two clicks without the read-back');
        ctx.assert(/^Distance \d+\.\d{3} m \(approx\.\)$/.test(t.readout().text), `the GPU's own points: "approx." (${t.readout().text})`);
        t.frame.renderFrame();
        ctx.assert(t.overlay().label.textContent.endsWith('(approx.)'), `the label says so too (${t.overlay().label.textContent})`);
        ctx.eq(JSON.stringify(t.measure.approx()), '[true,true]', 'both points are the GPU\'s own');
        t.click(60, 45); // a third click: a new A, still the GPU's own
        await until(() => t.measure.points().length === 1, 'the third click');
        delete t.picker.triangleOf; // the read-back works again
        t.click(100, 50);
        await until(() => t.measure.points().length === 2, 'the fourth click');
        ctx.eq(JSON.stringify(t.measure.approx()), '[true,false]', 'the first of this measurement is the GPU\'s, the second is refined');
        ctx.assert(t.readout().text.endsWith('(approx.)'), 'one is enough');
      } finally { t.env.done(); }
    },
  },
  {
    name: 'measure: the screen reader region is the readout text only (not the box with its Clear button)',
    break: 'measure-status-on-box',
    rule: async (ctx) => {
      const t = await open(ctx, boxScene(12));
      try {
        t.panel.set(true);
        const regions = [...t.host.querySelectorAll('[role="status"]')];
        ctx.eq(regions.length, 1, 'regions inside the box');
        ctx.assert(t.host.getAttribute('role') !== 'status', 'the box itself is not the region');
        ctx.assert(regions[0].contains(t.host.querySelector('.m-text')) && regions[0].contains(t.host.querySelector('.m-parts')), 'the region holds the text and the parts');
        ctx.assert(!regions[0].contains(t.readout().clear), 'and not the Clear button');
      } finally { t.env.done(); }
    },
  },
  {
    name: 'measure: pressing Clear leaves the keyboard focus on the Clear button (it is not disabled, which would drop the focus to the page)',
    break: 'measure-clear-disables',
    rule: async (ctx) => {
      const t = await open(ctx, boxScene(12));
      try {
        t.panel.set(true);
        t.click(60, 45);
        await until(() => t.measure.points().length === 1, 'the click');
        const clear = t.readout().clear;
        clear.focus();
        ctx.assert(document.activeElement === clear, 'Clear has the focus');
        clear.click();
        ctx.eq(t.measure.points().length, 0, 'Clear ended the measurement');
        await sleep(30);
        void t.host.getBoundingClientRect(); // a layout, after which the page drops the focus from a button that is disabled
        ctx.assert(!clear.disabled && document.activeElement === clear, `the focus is on ${document.activeElement && document.activeElement.tagName} and Clear is ${clear.disabled ? 'disabled' : 'enabled'}`);
      } finally { t.env.done(); }
    },
  },
];
