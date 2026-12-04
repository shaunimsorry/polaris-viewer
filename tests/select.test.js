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

// Click to select and the Info tab (src/ui/select.js, src/ui/info.js): the clicks go through the key registry as the page's input sends them, the pick
// is the real picker, and the panel is read as a person reads it.

import { makeFrame, openBytes } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh, boxData } from './lib/synth.js';
import { createSelection } from '../src/core/selection.js';
import { createPicker } from '../src/core/pick.js';
import { createKeys } from '../src/ui/keys.js';
import { mountInfo, extrasRows } from '../src/ui/info.js';
import { canvasPoint } from '../src/ui/select.js';
import { visibilityOf } from '../src/core/visibility.js';
import { loadGlb } from '../src/core/gltf.js';

const W = 256;
const H = 192;

/** Two boxes in a row, 'a' (red, with extras) on the left and 'b' (green) on the right, seen from 6 m. */
function scene() {
  const w = new GlbWriter();
  const red = w.material({ name: 'brick', pbrMetallicRoughness: { baseColorFactor: [0.8, 0.2, 0.1, 1], metallicFactor: 0 } });
  const green = w.material({ name: 'lawn', pbrMetallicRoughness: { baseColorFactor: [0.1, 0.8, 0.2, 1], metallicFactor: 0 } });
  const a = w.node({ name: 'a', mesh: addMesh(w, boxData(), { material: red }), translation: [-1.5, 0, 0], extras: { id: 'A-1', height: 3, tags: ['x', 'y'] } });
  const b = w.node({ name: 'b', mesh: addMesh(w, boxData(), { material: green }), translation: [1.5, 0, 0], extras: { id: 'B-2' } });
  w.scene([a, b]);
  return { bytes: w.build(), nodes: { a, b } };
}

/** The pixel of the picture where the world point `p` is seen from the camera of `frame`. */
function pixelOf(frame, p) {
  const cam = frame.camera;
  const m = cam.projection(frame.size.width / frame.size.height);
  const v = [p[0] - cam.eye[0], p[1] - cam.eye[1], p[2] - cam.eye[2], 1];
  const row = (r) => v.reduce((s, x, c) => s + m[c * 4 + r] * x, 0);
  const w = row(3);
  return { x: ((row(0) / w + 1) / 2) * frame.size.width, y: ((1 - row(1) / w) / 2) * frame.size.height };
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function until(cond, what, ms = 3000) {
  const t0 = performance.now();
  while (!cond()) {
    if (performance.now() - t0 > ms) throw new Error(`waited ${ms} ms for ${what}`);
    await sleep(2);
  }
}

/** A frame with the scene open, a picker, the key registry, a selection and the Info tab mounted in a page element. `rect`: where the canvas is on the page (the whole picture's size, at 0, 0, by default). */
async function open(ctx, { rect = null, notice = null } = {}) {
  const env = await makeFrame(ctx, { width: W, height: H });
  const file = scene();
  await openBytes(env.frame, file.bytes);
  env.frame.camera.setLookFrom([0, 0, 6], [0, 0, -1]);
  env.frame.renderFrame();
  await env.frame.whenIdle();
  const picker = await createPicker(env.frame);
  const selection = createSelection(env.frame);
  const keys = createKeys();
  const state = { locked: false };
  const canvas = { width: W, height: H, getBoundingClientRect: () => rect || { left: 0, top: 0, width: W, height: H } };
  const host = document.createElement('div');
  document.body.append(host);
  const pctx = { frame: env.frame, keys, selection, picker, canvas, input: { locked: () => state.locked }, ...(notice ? { notice } : {}) };
  const info = mountInfo(host, pctx);
  const done = env.done;
  env.done = () => { info.dispose(); host.remove(); selection.dispose(); picker.dispose(); done(); };
  const click = (p, { shift = false } = {}) => keys.pointer({ type: 'click', button: 0, x: p.x, y: p.y, shift, ctrl: false, alt: false, mode: 'orbit' });
  const at = (name) => pixelOf(env.frame, { a: [-1.5, 0, 0.5], b: [1.5, 0, 0.5] }[name]); // the middle of the front face
  return { env, picker, selection, keys, host, info, state, click, at, nodes: file.nodes, sky: { x: 4, y: 4 }, pctx };
}

/** The panel as text: each row of the list as `name: value`, and the extras as `name = value`. */
function readPanel(host) {
  const out = { title: host.querySelector('h3').textContent, rows: {}, extras: {}, empty: !host.querySelector('.info-empty').hidden };
  const dts = [...host.querySelectorAll('dl dt')];
  const dds = [...host.querySelectorAll('dl dd')];
  dts.forEach((dt, i) => { out.rows[dt.textContent] = dds[i].textContent; });
  for (const tr of host.querySelectorAll('table.extras tr')) out.extras[tr.querySelector('th').textContent] = tr.querySelector('td').textContent;
  return out;
}

const keysOf = (sel) => JSON.stringify(sel.keys());

export const tests = [
  {
    name: 'select: a click selects the object under the pointer, Shift+click adds it or takes it out, a click on the sky clears (Shift+click on the sky does not)',
    break: 'select-extend-replaces',
    rule: async (ctx) => {
      const t = await open(ctx);
      try {
        const { selection, click, at, sky } = t;
        click(at('a'));
        await until(() => selection.size === 1, 'the click on a');
        ctx.eq(keysOf(selection), '["a"]', 'a click on a');
        click(at('b'), { shift: true });
        await until(() => selection.size === 2, 'the Shift+click on b');
        ctx.eq(keysOf(selection), '["a","b"]', 'Shift+click on b adds it (b is the active one now)');
        ctx.eq(selection.active, 'b', 'the last one added is the active one');
        click(at('a'), { shift: true });
        await until(() => selection.size === 1, 'the Shift+click on a');
        ctx.eq(keysOf(selection), '["b"]', 'Shift+click on a selected object takes it out');
        click(at('a'));
        await until(() => selection.has('a'), 'the click on a');
        ctx.eq(keysOf(selection), '["a"]', 'a click without Shift replaces the selection');
        click(sky, { shift: true });
        await sleep(60);
        ctx.eq(keysOf(selection), '["a"]', 'Shift+click on the sky changes nothing');
        click(sky);
        await until(() => selection.size === 0, 'the click on the sky');
        ctx.eq(keysOf(selection), '[]', 'a click on the sky clears');
        ctx.eq(t.picker.stats().errors, 0, 'no pick failed');
      } finally { t.env.done(); }
    },
  },
  {
    name: 'select: the Info tab shows the facts of the object picked last (name, path, key, material with its colour, triangles, size, extras, the clicked point and its distance), and its buttons hide, isolate, frame and copy',
    break: 'info-shows-stale-node',
    rule: async (ctx) => {
      const t = await open(ctx);
      const clipboard = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
      try {
        const { selection, click, at, host, env } = t;
        const f = env.frame;
        ctx.eq(JSON.stringify(extrasRows(null)), '[]', 'no extras: no rows');
        ctx.eq(JSON.stringify(extrasRows({ a: 'x', b: 2, c: { d: [1] } })), JSON.stringify([['a', 'x'], ['b', '2'], ['c', '{"d":[1]}']]), 'extras that are an object: a row for each member');
        ctx.eq(JSON.stringify(extrasRows(7)), JSON.stringify([['value', '7']]), 'extras that are not an object: one row');
        ctx.assert(extrasRows({ long: 'x'.repeat(1000) })[0][1].length < 400, 'a long value is cut');
        ctx.eq(readPanel(host).empty, true, 'nothing selected: the panel says to click an object');
        click(at('a'));
        await until(() => selection.size === 1, 'the click on a');
        let p = readPanel(host);
        ctx.eq(p.title, 'a', 'the name');
        ctx.eq(p.rows.Path, 'a', 'the path');
        ctx.eq(p.rows.Key, 'a', 'the key');
        ctx.eq(p.rows.Material, 'brick', 'the material');
        ctx.assert(/^rgb\(\d+, \d+, \d+\)$/.test(host.querySelector('.swatch').style.background), `a swatch with the colour (${host.querySelector('.swatch').style.background})`);
        ctx.eq(p.rows.Triangles, '12', 'the triangles of a box');
        ctx.eq(p.rows.Size, '1 x 1 x 1 m', 'the size');
        ctx.eq(JSON.stringify(p.extras), JSON.stringify({ id: 'A-1', height: '3', tags: '["x","y"]' }), 'the extras of a, as a table');
        const point = p.rows['Clicked point'].replace(' m', '').split(', ').map(Number);
        ctx.assert(Math.abs(point[2] - 0.5) < 0.01 && Math.abs(point[0] + 1.5) < 0.2, `the point on the front face of a (${point})`);
        ctx.assert(Math.abs(parseFloat(p.rows.Distance) - Math.hypot(1.5, 5.5)) < 0.1, `the distance from the eye to the point (${p.rows.Distance}, wanted ${Math.hypot(1.5, 5.5).toFixed(2)})`);
        // another object: every row is the new object's, and the rows of the old one are gone
        click(at('b'));
        await until(() => selection.has('b'), 'the click on b');
        p = readPanel(host);
        ctx.eq(p.title, 'b', 'the name of the second object');
        ctx.eq(p.rows.Key, 'b', 'its key');
        ctx.eq(p.rows.Material, 'lawn', 'its material');
        ctx.eq(JSON.stringify(p.extras), JSON.stringify({ id: 'B-2' }), 'its extras and only those');
        ctx.assert(parseFloat(p.rows['Clicked point']) > 0, 'its clicked point is on the right');
        // the buttons
        const button = (label) => [...host.querySelectorAll('button')].find((b) => b.textContent === label);
        const vis = visibilityOf(f);
        button('Hide').click();
        ctx.eq(vis.isVisible(t.nodes.b), false, 'Hide hides the selected object');
        ctx.eq(vis.isVisible(t.nodes.a), true, 'and only that');
        button('Show all').click();
        ctx.eq(vis.isVisible(t.nodes.b), true, 'Show all shows it');
        selection.set(['b']);
        vis.hide(['b']); // hidden by something else (the eye in the tree) while it is selected
        ctx.assert(readPanel(host).title === 'b' && host.querySelector('.info-sub').textContent.includes('hidden'), 'the panel says it is hidden');
        vis.showAll();
        selection.set(['a']);
        button('Isolate').click();
        ctx.eq(vis.isVisible(t.nodes.a), true, 'Isolate keeps the selected object');
        ctx.eq(vis.isVisible(t.nodes.b), false, 'and hides the other');
        button('Show all').click();
        button('Frame').click();
        ctx.assert(Math.hypot(f.flycam.pivot[0] + 1.5, f.flycam.pivot[1], f.flycam.pivot[2]) < 1e-6, `Frame puts the pivot in the middle of a (${f.flycam.pivot})`);
        let copied = null;
        Object.defineProperty(navigator, 'clipboard', { value: { writeText: (text) => { copied = text; return Promise.resolve(); } }, configurable: true });
        button('Copy key').click();
        ctx.eq(copied, 'a', 'Copy key copies the key of the active object');
        selection.clear();
        ctx.eq(readPanel(host).empty, true, 'with nothing selected the panel says so again');
        ctx.eq(button('Hide').disabled, true, 'and the buttons that need an object are off');
      } finally {
        if (clipboard) Object.defineProperty(navigator, 'clipboard', clipboard); else delete navigator.clipboard;
        t.env.done();
      }
    },
  },
  {
    name: 'select: nothing is picked while the mouse is captured',
    break: 'select-picks-under-lock',
    rule: async (ctx) => {
      const t = await open(ctx);
      try {
        const { selection, click, at, picker, state } = t;
        state.locked = true;
        const before = picker.stats().requests;
        click(at('a'));
        await sleep(80);
        ctx.eq(picker.stats().requests, before, 'no pick was asked for');
        ctx.eq(selection.size, 0, 'nothing is selected');
        state.locked = false;
        click(at('a'));
        await until(() => selection.size === 1, 'the click on a, with the mouse free');
        ctx.eq(keysOf(selection), '["a"]', 'the same click selects once the mouse is free');
      } finally { t.env.done(); }
    },
  },
  {
    name: 'select: a handler registered after ours (Measure) takes the click first and ours never hears it; once it is gone the click selects again',
    break: 'dispatch-cannot-take',
    rule: async (ctx) => {
      const t = await open(ctx);
      try {
        const { selection, click, at, picker, keys } = t;
        let taken = 0;
        const off = keys.on('select', () => { taken++; return true; });
        const before = picker.stats().requests;
        click(at('a'));
        await sleep(80);
        ctx.eq(taken, 1, 'the newer handler got the click');
        ctx.eq(picker.stats().requests, before, 'we asked for no pick');
        ctx.eq(selection.size, 0, 'and selected nothing');
        off();
        click(at('a'));
        await until(() => selection.size === 1, 'the click on a, with the newer handler gone');
        ctx.eq(taken, 1, 'the handler that was taken off hears nothing');
      } finally { t.env.done(); }
    },
  },
  {
    name: 'select: the click is turned into picture pixels by the size of the canvas on the page, wherever it is (a canvas at half size, away from 0, 0, picks the object under the pointer)',
    break: 'pick-ignores-canvas-scale',
    rule: async (ctx) => {
      const rect = { left: 100, top: 50, width: W / 2, height: H / 2 };
      const t = await open(ctx, { rect });
      try {
        const { selection, click, at } = t;
        const p = canvasPoint({ width: W, height: H, getBoundingClientRect: () => rect }, 100 + 64, 50 + 48);
        ctx.eq(`${p.x},${p.y}`, '128,96', 'the middle of the canvas on the page is the middle of the picture');
        const page = (name) => ({ x: rect.left + at(name).x * rect.width / W, y: rect.top + at(name).y * rect.height / H });
        click(page('a'));
        await until(() => selection.size === 1, 'the click on a, in the canvas at half size');
        ctx.eq(keysOf(selection), '["a"]', 'a click on the face of a picks a');
        click(page('b'));
        await until(() => selection.has('b'), 'the click on b');
        ctx.eq(keysOf(selection), '["b"]', 'and one on b picks b');
        ctx.eq(t.picker.stats().errors, 0, 'no pick failed');
      } finally { t.env.done(); }
    },
  },
  {
    name: 'select: Frame brings the mode buttons up to date through the mode bar (the camera mode may change when the view is framed)',
    break: 'frame-skips-mode-bar',
    rule: async (ctx) => {
      const t = await open(ctx);
      try {
        const { selection, host, pctx } = t;
        let updates = 0;
        pctx.modeBar = { update: () => { updates++; } };
        selection.set(['a']);
        [...host.querySelectorAll('button')].find((b) => b.textContent === 'Frame').click();
        ctx.eq(updates, 1, 'the mode bar was told once');
        ctx.assert(Math.hypot(t.env.frame.flycam.pivot[0] + 1.5, t.env.frame.flycam.pivot[1], t.env.frame.flycam.pivot[2]) < 1e-6, 'and the view was framed on a');
      } finally { t.env.done(); }
    },
  },
  {
    name: 'select: H hides the selected objects and deselects them (the Info tab goes back to its empty page), Alt+H shows all, Shift+H hides everything but the selection and keeps it selected',
    break: 'hide-keeps-selection',
    rule: async (ctx) => {
      const t = await open(ctx);
      try {
        const { selection, keys, host, env } = t;
        const vis = visibilityOf(env.frame);
        const press = (code, init = {}) => keys.key({ code, shiftKey: false, ctrlKey: false, altKey: false, metaKey: false, repeat: false, ...init });
        selection.set(['a']);
        ctx.eq(readPanel(host).title, 'a', 'a is selected and shown on the panel');
        press('KeyH');
        ctx.eq(vis.isVisible(t.nodes.a), false, 'H hides a');
        ctx.eq(vis.isVisible(t.nodes.b), true, 'and only a');
        ctx.eq(selection.size, 0, 'and a is not selected any more');
        ctx.eq(readPanel(host).empty, true, 'the panel is empty');
        press('KeyH', { altKey: true });
        ctx.eq(vis.isVisible(t.nodes.a), true, 'Alt+H shows it again');
        selection.set(['a']);
        press('KeyH', { shiftKey: true });
        ctx.eq(vis.isVisible(t.nodes.a), true, 'Shift+H keeps the selected object');
        ctx.eq(vis.isVisible(t.nodes.b), false, 'and hides the other');
        ctx.eq(keysOf(selection), '["a"]', 'a stays selected');
        press('KeyH', { altKey: true });
        ctx.eq(vis.hiddenKeys().length, 0, 'Alt+H shows everything');
      } finally { t.env.done(); }
    },
  },
  {
    name: 'select: the point that was clicked is dropped when a new version of the file or a new file is shown (the Info tab does not show a point of the old picture)',
    break: 'pick-kept-over-swap',
    rule: async (ctx) => {
      const t = await open(ctx);
      try {
        const { selection, click, at, host, env } = t;
        click(at('a'));
        await until(() => selection.size === 1, 'the click on a');
        ctx.assert('Clicked point' in readPanel(host).rows, 'the panel shows the clicked point');
        const p = await loadGlb(scene().bytes, { readBin: true });
        await env.frame.reload(p.model, p.bin);
        ctx.eq(selection.keys().join(), 'a', 'a is still selected in the new version');
        ctx.eq(readPanel(host).title, 'a', 'and shown');
        ctx.assert(!('Clicked point' in readPanel(host).rows), 'but the point that was clicked in the old picture is gone');
        ctx.assert(!('Distance' in readPanel(host).rows), 'and so is its distance');
        selection.set(['b']);
        selection.set(['a']);
        ctx.assert(!('Clicked point' in readPanel(host).rows), 'it does not come back with the selection');
      } finally { t.env.done(); }
    },
  },
  {
    name: 'select: Copy key says so only when the copy worked: the fallback is checked by what the browser answers, and a refused copy says it was not allowed',
    break: 'copy-result-ignored',
    rule: async (ctx) => {
      const t = await open(ctx);
      const clipboard = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
      const exec = document.execCommand;
      try {
        const { selection, host } = t;
        selection.set(['a']);
        const note = () => host.querySelector('.info-note').textContent;
        Object.defineProperty(navigator, 'clipboard', { value: { writeText: () => Promise.reject(new Error('no')) }, configurable: true }); // the clipboard API refuses: the fallback runs
        document.execCommand = () => false; // and the browser refuses it too (it answers false and does not throw)
        const button = [...host.querySelectorAll('button')].find((b) => b.textContent === 'Copy key');
        button.click();
        await until(() => note() !== '', 'a note after Copy key');
        ctx.eq(note(), 'The browser did not allow copying.', 'a refused copy says so');
        document.execCommand = () => true;
        button.click();
        await until(() => note() === 'Key copied.', 'the note of the second Copy key');
        ctx.eq(note(), 'Key copied.', 'a copy that worked says so');
      } finally {
        document.execCommand = exec;
        if (clipboard) Object.defineProperty(navigator, 'clipboard', clipboard); else delete navigator.clipboard;
        t.env.done();
      }
    },
  },
];
