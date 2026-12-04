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

// The selection outline (src/core/outline.js, src/core/wgsl/outline.wgsl): the picture of a scene of two boxes, a wall in front of them that can be
// hidden, and a backdrop, drawn with and without a selection. The outline is the difference between the two pictures.

import { makeFrame, openBytes, readPixels, diffPictures, showMode } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh, boxData } from './lib/synth.js';
import { createSelection } from '../src/core/selection.js';
import { createOutline, outlineWork, screenRect, workRanges } from '../src/core/outline.js';
import { visibilityOf } from '../src/core/visibility.js';
import { keyIndex } from '../src/core/selection.js';
import { createWireRenderer, createWireFlatRenderer, WIRE_WGSL } from '../src/render/wire/index.js';
import { createDebugRenderer, DEBUG_WGSL, DEBUG_VIEWS } from '../src/render/debug/index.js';

const W = 256;
const H = 192;

const material = (w, rgb) => w.material({ pbrMetallicRoughness: { baseColorFactor: [...rgb, 1], metallicFactor: 0 } });

/** A rectangle facing +Z at z = 0, counter-clockwise seen from +Z, of half sizes hx and hy. */
function quad(hx, hy) {
  return {
    positions: new Float32Array([-hx, -hy, 0, hx, -hy, 0, hx, hy, 0, -hx, hy, 0]),
    indices: new Uint16Array([0, 1, 2, 0, 2, 3]),
    min: [-hx, -hy, 0],
    max: [hx, hy, 0],
  };
}

/** Two boxes ('target' red at the origin, 'other' green two and a half metres to the right), 'wall' (blue, 3 x 3 m, 2 m in front of the target) and 'backdrop' (grey, 4 m behind). */
function scene() {
  const w = new GlbWriter();
  const box = boxData();
  const names = {};
  const list = [];
  const add = (name, mesh, translation) => { names[name] = w.node({ name, mesh, translation }); list.push(names[name]); };
  add('target', addMesh(w, box, { material: material(w, [0.9, 0.1, 0.1]) }), [0, 0, 0]);
  add('other', addMesh(w, box, { material: material(w, [0.1, 0.8, 0.2]) }), [2.5, 0, 0]);
  add('wall', addMesh(w, quad(1.5, 1.5), { material: material(w, [0.15, 0.25, 0.9]) }), [0, 0, 2]);
  add('backdrop', addMesh(w, quad(10, 10), { material: material(w, [0.55, 0.55, 0.55]) }), [0, 0, -4]);
  w.scene(list);
  return { bytes: w.build(), nodes: names };
}

const CONFIGS = [{ msaa: 4, occlusion: true }, { msaa: 1, occlusion: false }];

/** A frame with the scene open, looking at the boxes from 4 m, and a function that draws one picture and reads it back. */
async function open(ctx, config, more = {}) {
  const env = await makeFrame(ctx, { width: W, height: H, ...config, ...more });
  const file = scene();
  await openBytes(env.frame, file.bytes);
  env.frame.camera.setLookFrom([0, 0, 4], [0, 0, -1]);
  env.nodes = file.nodes;
  env.draw = async () => {
    env.frame.renderFrame();
    await env.frame.whenIdle();
    return readPixels(env.device, env.target.texture, W, H);
  };
  return env;
}

/** The pixels of `pic` that are mostly colour `want` (a test of the channels), as a box { x0, y0, x1, y1 } (inclusive), or null. */
function boxOf(pic, test) {
  let x0 = W; let y0 = H; let x1 = -1; let y1 = -1;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = (y * W + x) * 4;
      if (!test(pic[i], pic[i + 1], pic[i + 2])) continue;
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
    }
  }
  return x1 < 0 ? null : { x0, y0, x1, y1 };
}

const reddish = (r, g, b) => r > 30 && r > 2.2 * g && r > 2.2 * b;
const greenish = (r, g, b) => g > 30 && g > 1.6 * r && g > 1.6 * b;

/** The pixels that differ between two pictures: [{ x, y, a: [r, g, b], b: [r, g, b] }]. */
function changed(a, b) {
  const out = [];
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = (y * W + x) * 4;
      if (a[i] !== b[i] || a[i + 1] !== b[i + 1] || a[i + 2] !== b[i + 2]) out.push({ x, y, a: [a[i], a[i + 1], a[i + 2]], b: [b[i], b[i + 1], b[i + 2]] });
    }
  }
  return out;
}

/** How far (in pixels, the larger of the two directions) a pixel is from a box; 0 inside it. */
const outside = (p, r) => Math.max(r.x0 - p.x, p.x - r.x1, r.y0 - p.y, p.y - r.y1, 0);

/** How far inside a box a pixel is (1 on its edge pixel); 0 or less outside. */
const inside = (p, r) => Math.min(p.x - r.x0, r.x1 - p.x, p.y - r.y0, r.y1 - p.y) + 1;

/**
 * How much of the outline colour a changed pixel took: the blend alpha, worked out on the channel where the picture and the outline colour
 * differ most, from `colour` (the outline's own, 0 to 255).
 */
function alphaOf(p, colour) {
  let best = 0;
  for (let c = 1; c < 3; c++) if (Math.abs(colour[c] - p.a[c]) > Math.abs(colour[best] - p.a[best])) best = c;
  const d = colour[best] - p.a[best];
  return d === 0 ? 0 : (p.b[best] - p.a[best]) / d;
}

const median = (v) => [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)];
const ACTIVE = [255, 189, 71]; // the light orange of outline.wgsl, 0 to 255
const OTHER = [217, 107, 10];
const near = (p, c, tol) => [0, 1, 2].every((k) => Math.abs(p[k] - c[k]) <= tol);

export const tests = [
  {
    name: 'outline: only round the selected object, not on the object, not round the others, and fainter where the object is behind something; nothing selected draws the same picture to the byte (MSAA 4 with occlusion, and MSAA 1 without)',
    break: 'outline-ignores-depth',
    rule: async (ctx) => {
      for (const config of CONFIGS) {
        const at = `msaa ${config.msaa}, occlusion ${config.occlusion}`;
        const env = await open(ctx, config);
        try {
          const f = env.frame;
          const vis = visibilityOf(f);
          const sel = createSelection(f);
          // nothing selected: the pass is there and the picture is the one without it, byte for byte
          const plain = await env.draw();
          const outline = createOutline(f, sel);
          await outline.ready;
          const withPass = await env.draw();
          ctx.eq(diffPictures(plain, withPass, 0).max, 0, `${at}: the picture with the pass added and nothing selected`);
          ctx.eq(outline.stats().frames, 0, `${at}: the pass drew nothing`);
          ctx.eq(f.revisions.visibility, 0, `${at}: the pass changed no visibility`);

          // the wall is hidden: the target is in front of the backdrop
          vis.hide('wall');
          const clear = await env.draw();
          const redBox = boxOf(clear, reddish);
          ctx.assert(redBox && redBox.x1 - redBox.x0 > 30, `${at}: the target is seen as a box (${JSON.stringify(redBox)}; centre ${JSON.stringify(Array.from(clear.subarray(((H / 2) * W + W / 2) * 4, ((H / 2) * W + W / 2) * 4 + 4)))}; corner ${JSON.stringify(Array.from(clear.subarray(0, 4)))})`);
          sel.set(['target']);
          const lit = await env.draw();
          const d = changed(clear, lit);
          ctx.assert(d.length > 100, `${at}: the outline changed pixels (${d.length})`);
          ctx.assert(d.every((p) => outside(p, redBox) <= 4), `${at}: every changed pixel is within 4 pixels of the target (farthest ${Math.max(...d.map((p) => outside(p, redBox)))})`);
          ctx.assert(d.every((p) => inside(p, redBox) <= 1), `${at}: no pixel inside the target changed (deepest ${Math.max(...d.map((p) => inside(p, redBox)))})`);
          const sides = { left: d.some((p) => p.x < redBox.x0), right: d.some((p) => p.x > redBox.x1), top: d.some((p) => p.y < redBox.y0), bottom: d.some((p) => p.y > redBox.y1) };
          ctx.assert(sides.left && sides.right && sides.top && sides.bottom, `${at}: the outline is all the way round (${JSON.stringify(sides)})`);
          const strongest = d.filter((p) => alphaOf(p, ACTIVE) > 0.9);
          ctx.assert(strongest.length > 60, `${at}: a full line in the light orange of the active object (${strongest.length} pixels)`);
          ctx.assert(median(d.map((p) => alphaOf(p, ACTIVE))) > 0.9, `${at}: the line of an object in front is at full strength (median ${median(d.map((p) => alphaOf(p, ACTIVE))).toFixed(2)})`);
          const midY = Math.floor((redBox.y0 + redBox.y1) / 2);
          const beside = d.filter((p) => p.y === midY && p.x < redBox.x0 && p.x >= redBox.x0 - 4);
          ctx.assert(beside.length >= 2 && beside.some((p) => near(p.b, ACTIVE, 14)), `${at}: beside the middle of the target the line is the active orange (${JSON.stringify(beside.map((p) => p.b))})`);

          // the wall is shown, in front of the target: the line is there, fainter
          vis.show('wall');
          sel.clear();
          const walled = await env.draw();
          sel.set(['target']);
          const hiddenLit = await env.draw();
          const h = changed(walled, hiddenLit);
          ctx.assert(h.length > 100, `${at}: a target behind the wall still has a line (${h.length} pixels)`);
          const alpha = median(h.map((p) => alphaOf(p, ACTIVE)));
          ctx.assert(alpha > 0.25 && alpha < 0.55, `${at}: the line of an object behind something is faint (median alpha ${alpha.toFixed(2)}, wanted about 0.4)`);
          ctx.assert(h.every((p) => outside(p, redBox) <= 4), `${at}: and still only round the target`);

          // a second selected object that is not the active one: darker orange, and the outline round the first stays
          vis.hide('wall');
          sel.set(['other', 'target']);
          const both = await env.draw();
          const greenBox = boxOf(clear, greenish);
          ctx.assert(greenBox, `${at}: the other box is seen`);
          const dd = changed(clear, both);
          const nearOther = dd.filter((p) => outside(p, greenBox) <= 4 && outside(p, redBox) > 6);
          ctx.assert(nearOther.length > 100, `${at}: the other selected box has a line (${nearOther.length} pixels)`);
          const fullOther = nearOther.filter((p) => alphaOf(p, OTHER) > 0.9);
          ctx.assert(fullOther.length > 40, `${at}: its line is the darker orange (${fullOther.length} full pixels)`);
          ctx.assert(nearOther.every((p) => !near(p.b, ACTIVE, 14)), `${at}: and not the colour of the active one`);
          ctx.assert(dd.filter((p) => outside(p, redBox) <= 4).length > 100, `${at}: and the active one keeps its line`);
          sel.clear();
          const gone = await env.draw();
          ctx.eq(diffPictures(clear, gone, 0).max, 0, `${at}: clearing the selection gives the plain picture again, byte for byte`);
          outline.dispose();
          const removed = await env.draw();
          ctx.eq(diffPictures(clear, removed, 0).max, 0, `${at}: and so does taking the pass out`);
          sel.dispose();
        } finally { env.done(); }
      }
    },
  },
  {
    name: 'outline: the list of work items is the selected objects only, each item once, the others first and the active object last',
    break: 'outline-draws-nodes-twice',
    rule: async (ctx) => {
      const env = await open(ctx, CONFIGS[0]);
      try {
        const f = env.frame;
        const scn = f.scene;
        const r = workRanges(scn);
        ctx.eq(r.workStart[0], scn.info.firstWork, 'the work ranges start at the first work item');
        ctx.eq(r.workStart[scn.info.items], scn.info.firstWork + scn.info.work, 'and end after the last');
        const idx = keyIndex(scn);
        const t = idx.get('target');
        const o = idx.get('other');
        const work = (nodes, active) => outlineWork(scn, nodes, active);
        const itemOf = (w) => scn.tables.work.u32[w * 2 + 1];
        const slotOfItem = (i) => scn.tables.items.u32[i * 4];
        const a = work([o], t);
        ctx.eq(a.list.length, 2, 'two boxes, one cluster each');
        ctx.eq(a.activeFrom, 1, 'the others come first');
        ctx.eq(slotOfItem(itemOf(a.list[0])), scn.nodeSlot[o], 'the first is the other box');
        ctx.eq(slotOfItem(itemOf(a.list[1])), scn.nodeSlot[t], 'the last is the active box');
        ctx.eq(work([t, t, o], t).list.length, 2, 'a node named twice, or the active one among the others, is drawn once');
        ctx.eq(work([], null).list.length, 0, 'nothing selected, nothing listed');
        ctx.eq(work([idx.get('backdrop')], null).list.length, 1, 'the backdrop is one item');
      } finally { env.done(); }
    },
  },
  {
    name: 'outline: it is there in every view mode (Flat, Wire, Flat with the wire overlay, Debug), round the selected object, and fainter where the object is behind something',
    break: 'keep-depth-ignores-passes',
    rule: async (ctx) => {
      const modes = {
        renderers: { wire: createWireRenderer, wireflat: createWireFlatRenderer, debug: () => createDebugRenderer({ view: () => DEBUG_VIEWS[0].name }) },
        wgsl: [WIRE_WGSL, DEBUG_WGSL],
      };
      const env = await open(ctx, CONFIGS[0], modes);
      try {
        const f = env.frame;
        const vis = visibilityOf(f);
        const sel = createSelection(f);
        const outline = createOutline(f, sel);
        await outline.ready;
        vis.hide('wall');
        const flat = await env.draw();
        const redBox = boxOf(flat, reddish);
        ctx.assert(redBox, 'the target is seen in Flat');
        for (const mode of ['flat', 'wire', 'wireflat', 'debug']) {
          ctx.assert(await showMode(f, mode), `${mode} is shown`);
          sel.clear();
          vis.hide('wall');
          const plain = await env.draw();
          sel.set(['target']);
          const lit = await env.draw();
          const d = changed(plain, lit);
          ctx.assert(d.length > 100, `${mode}: the outline changed pixels (${d.length})`);
          ctx.assert(d.every((p) => outside(p, redBox) <= 4), `${mode}: only round the target (farthest ${Math.max(...d.map((p) => outside(p, redBox)))})`);
          ctx.assert(median(d.map((p) => alphaOf(p, ACTIVE))) > 0.9, `${mode}: at full strength where the object is in front (${median(d.map((p) => alphaOf(p, ACTIVE))).toFixed(2)})`);
          if (mode === 'wire') continue; // the wall is lines only here: it hides nothing
          sel.clear();
          vis.show('wall');
          const walled = await env.draw();
          sel.set(['target']);
          const behind = changed(walled, await env.draw());
          ctx.assert(behind.length > 100, `${mode}: a target behind the wall has a line (${behind.length})`);
          const alpha = median(behind.map((p) => alphaOf(p, ACTIVE)));
          ctx.assert(alpha > 0.25 && alpha < 0.55, `${mode}: and it is faint (${alpha.toFixed(2)})`);
        }
        outline.dispose();
        sel.dispose();
      } finally { env.done(); }
    },
  },
  {
    name: 'outline: the edge pass is limited to the rectangle the selected objects can cover (their box, projected, widened by the reach of the line), which holds the whole line; a box that reaches the eye is not limited',
    break: 'outline-scissor-ignored',
    rule: async (ctx) => {
      const env = await open(ctx, CONFIGS[0]);
      try {
        const f = env.frame;
        const vis = visibilityOf(f);
        vis.hide('wall');
        const flat = await env.draw();
        const redBox = boxOf(flat, reddish);
        const size = { width: W, height: H };
        const box = { min: [-0.5, -0.5, -0.5], max: [0.5, 0.5, 0.5] };
        const r = screenRect(box, f.camera, size);
        ctx.assert(r !== null, 'a box in view has a rectangle');
        ctx.assert(r.width < W / 2 && r.height < H / 2, `and it is small (${JSON.stringify(r)})`);
        ctx.assert(r.x <= redBox.x0 - 2 && r.y <= redBox.y0 - 2 && r.x + r.width >= redBox.x1 + 3 && r.y + r.height >= redBox.y1 + 3, `it holds the box with the reach of the line (${JSON.stringify(r)} for ${JSON.stringify(redBox)})`);
        ctx.eq(screenRect({ min: [-1, -1, 3], max: [1, 1, 6] }, f.camera, size), null, 'a box that reaches behind the eye is not limited');
        ctx.eq(screenRect(null, f.camera, size), null, 'no box, no limit');
        const away = screenRect({ min: [500, 0, -10], max: [501, 1, -9] }, f.camera, size);
        ctx.assert(away && away.width <= 1 && away.height <= 1, `a box far off to the side is no area on the picture (${JSON.stringify(away)})`);
      } finally { env.done(); }
    },
  },
];
