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

// Vertex reuse in the renderers (brief 40, team/notes/vertex-reuse-design.md section 2.4): Flat, Solid and Debug draw indexed through the Culler's
// index stream when the scene has the table. The picture must be the same bytes as the non-indexed draw, every byte: at three views and in motion,
// with occlusion on and off, on a file with mirrored and double-sided nodes, hidden nodes, a colour override, shared normals and several
// clusters; and nothing changes while the switch is off. Each comparison draws the same frames in two frames of the engine, one with the switch
// off and one on, and counts the indexed draws so that a run that fell back to the plain draw cannot pass as equal.

import { makeFrame, openBytes, readPixels, showMode, diffPictures, coverage } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh, boxData, gridData } from './lib/synth.js';
import { NODE_FLAG } from '../src/core/scene.js';
import { createFlatRenderer } from '../src/render/flat/index.js';
import { createSolidRenderer, SOLID_WGSL } from '../src/render/solid/index.js';
import { createDebugRenderer, DEBUG_WGSL, DEBUG_VIEWS } from '../src/render/debug/index.js';

const deg = Math.PI / 180;
const W = 256;
const H = 192;

const material = (w, rgb, extra = {}) => w.material({ pbrMetallicRoughness: { baseColorFactor: [...rgb, 1], metallicFactor: 0 }, ...extra });
const unit = (v) => { const l = Math.hypot(...v); return l > 0 ? v.map((x) => x / l) : v; };

/** A mesh with NORMAL: `normals` is one unit vector per vertex (smooth, so that a normal is interpolated across a face). */
function addNormalMesh(w, data, normals, mat) {
  const attributes = {
    POSITION: w.accessor(data.positions, 'VEC3', { min: data.min, max: data.max, target: 34962 }),
    NORMAL: w.accessor(Float32Array.from(normals), 'VEC3', { target: 34962 }),
  };
  return w.mesh([{ attributes, indices: w.accessor(data.indices, 'SCALAR', { target: 34963 }), material: mat }]);
}

/** One normal per vertex of `data`, from its position by `f`. */
const normalsOf = (data, f) => {
  const out = [];
  for (let k = 0; k < data.positions.length; k += 3) out.push(...unit(f(data.positions[k], data.positions[k + 1], data.positions[k + 2])));
  return out;
};

/**
 * A field of 96 boxes (some mirrored, some with a double-sided material, some without normals, 12 triangles and 8 shared vertices each), grids of 128, 288,
 * 50 and 128 triangles (clusters of 128, a short last one, 32-bit indices, mirrored and double sided) with smooth normals, a non-indexed list, a strip
 * and a fan; spread over a plane in front of a camera that looks at the middle, so that moving the camera brings other items in. Some nodes are to be
 * hidden and some to have a colour of their own (`hide`, `tint`: glTF node indices).
 */
function indexedFile() {
  const w = new GlbWriter();
  const plain = material(w, [0.7, 0.7, 0.2]);
  const two = material(w, [0.2, 0.7, 0.7], { doubleSided: true });
  const red = material(w, [0.8, 0.25, 0.2]);
  const box = boxData();
  const boxNormals = normalsOf(box, (x, y, z) => [x, y, z]);
  const meshes = {
    box: addNormalMesh(w, box, boxNormals, plain),
    boxTwo: addNormalMesh(w, box, boxNormals, two),
    boxBare: addMesh(w, box, { material: red }),
  };
  const nodes = [];
  const hide = [];
  const tint = [];
  const cols = 24;
  const rows = 4;
  for (let k = 0; k < cols * rows; k++) {
    const mesh = k % 7 === 3 ? meshes.boxTwo : k % 4 === 1 ? meshes.boxBare : meshes.box;
    const n = w.node({
      mesh,
      translation: [((k % cols) - cols / 2) * 3, 0.5, (Math.floor(k / cols) - rows / 2) * 3 - 12],
      scale: k % 5 === 2 ? [-1, 1, 1] : [1, 1, 1],
      rotation: k % 3 === 0 ? [0, Math.sin(0.3), 0, Math.cos(0.3)] : [0, 0, 0, 1],
    });
    nodes.push(n);
    if (k % 11 === 5) hide.push(n);
    if (k % 13 === 1) tint.push(n);
  }
  const place = (mesh, x, z, extra = {}) => nodes.push(w.node({ mesh, translation: [x, 0, z], ...extra }));
  const wave = (data) => normalsOf(data, (x, y, z) => [0.35 * x, 1, 0.25 * z]);
  const grid = (n, size, wv, mat, indexArray) => { const d = gridData(n, size, wv); return addNormalMesh(w, indexArray ? { ...d, indices: indexArray.from(d.indices) } : d, wave(d), mat); };
  place(grid(8, 6, 0, plain), -12, 6); // 128 triangles: one full cluster
  place(grid(12, 8, 0.3, plain), -2, 6); // 288 triangles: 128, 128, 32
  place(grid(5, 4, 0, plain, Uint32Array), 8, 6); // 32-bit indices, 50 triangles
  place(grid(8, 6, 0, two), -22, 6, { scale: [-1, 1, 1] }); // mirrored and double sided
  place(grid(8, 6, 0, two), 20, 6, { rotation: [Math.sin(1.2), 0, 0, Math.cos(1.2)] }); // double sided, seen from both sides
  let s = 7;
  const rnd = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return (s / 4294967296) * 6 - 3; };
  const list = new Float32Array(130 * 9);
  for (let i = 0; i < list.length; i++) list[i] = rnd();
  place(w.mesh([{ attributes: { POSITION: w.accessor(list, 'VEC3') }, material: red }]), 16, 12); // not indexed: 128 + 2 triangles
  const strip = new Float32Array(60 * 3);
  for (let i = 0; i < 60; i++) strip.set([(i >> 1) * 0.5, i & 1, 0.1 * Math.sin(i)], i * 3);
  place(w.mesh([{ attributes: { POSITION: w.accessor(strip, 'VEC3', { min: [0, 0, -0.1], max: [15, 1, 0.1] }) }, mode: 5, material: plain }]), -8, 12);
  const fan = new Float32Array(40 * 3);
  for (let i = 1; i < 40; i++) fan.set([Math.cos(i * 0.15), Math.sin(i * 0.15), 0], i * 3);
  place(w.mesh([{ attributes: { POSITION: w.accessor(fan, 'VEC3', { min: [-1, -1, 0], max: [1, 1, 0] }) }, mode: 6, material: two }]), 4, 12);
  w.scene(nodes);
  return { bytes: w.build(), hide, tint };
}

/** The camera views: the whole plane, between the boxes, and low behind the grids (seeing their backs). */
const VIEWS = [
  { target: [0, 0, -2], distance: 70, azimuth: 0, elevation: 55 * deg },
  { target: [-6, 0.5, -12], distance: 14, azimuth: 20 * deg, elevation: 12 * deg },
  { target: [2, 0, 6], distance: 16, azimuth: 200 * deg, elevation: 20 * deg },
];
/** A short motion: along the plane in steps, each shown for two frames; with occlusion this brings new work items into phase 2 at every step. */
const motionView = (i) => ({ target: [-30 + i * 7, 0, -4], distance: 28, azimuth: (i % 3) * 25 * deg, elevation: 40 * deg });
const STEPS = 9;

/** How many indexed and how many plain indirect draws `body` makes. */
async function counting(body) {
  const proto = GPURenderPassEncoder.prototype;
  const realIndexed = proto.drawIndexedIndirect;
  const realPlain = proto.drawIndirect;
  const counts = { indexed: 0, plain: 0 };
  proto.drawIndexedIndirect = function (...args) { counts.indexed++; return realIndexed.apply(this, args); };
  proto.drawIndirect = function (...args) { counts.plain++; return realPlain.apply(this, args); };
  try { await body(); } finally { proto.drawIndexedIndirect = realIndexed; proto.drawIndirect = realPlain; }
  return counts;
}

/** A frame with the three renderers, the file loaded, some nodes hidden and some tinted. */
async function session(ctx, { reuse, occlusion }) {
  const state = { debugView: DEBUG_VIEWS[0].name };
  const env = await makeFrame(ctx, {
    width: W, height: H, occlusion, sceneOptions: { canonTable: reuse }, wgsl: [SOLID_WGSL, DEBUG_WGSL],
    renderers: {
      flat: () => createFlatRenderer({ reuse }),
      solid: () => createSolidRenderer({ reuse }),
      debug: () => createDebugRenderer({ reuse, view: () => state.debugView }),
    },
  });
  try {
    const file = indexedFile();
    await openBytes(env.frame, file.bytes);
    const scene = env.frame.scene;
    for (const n of file.hide) scene.setVisible(n, false, { subtree: false });
    const at = (n) => scene.nodeSlot[n] * 16;
    for (const n of file.tint) { // the colour override of a node: the flag and the colour (rgba8, red in the lowest byte)
      scene.tables.nodes.u32[at(n) + 12] |= NODE_FLAG.COLOUR;
      scene.tables.nodes.u32[at(n) + 14] = 0xff2080e0;
      scene.tables.nodes.mark(scene.nodeSlot[n]);
    }
    scene.flush();
    ctx.eq(scene.reuse !== null, reuse, `the scene has a table when the switch is on: ${reuse}`);
    return { env, state };
  } catch (e) { env.done(); throw e; }
}

const shoot = async (env, frames = 3) => {
  for (let i = 0; i < frames; i++) env.frame.renderFrame();
  return readPixels(env.device, env.target.texture, W, H);
};

/**
 * The pictures of one mode (and Debug view) in one session: the three views (three frames each, the last one read), then the motion (every frame read).
 * @returns {Promise<{ id: string, pixels: Uint8Array }[]>}
 */
async function pictures(ctx, { env, state }, mode, debugView = null) {
  ctx.assert(await showMode(env.frame, mode), `the mode "${mode}" is the one shown`);
  if (debugView) state.debugView = debugView;
  const out = [];
  const tag = `${mode}${debugView ? `:${debugView}` : ''}`;
  for (const [i, v] of VIEWS.entries()) {
    env.frame.camera.setView(v);
    out.push({ id: `${tag} view ${i}`, pixels: await shoot(env) });
  }
  for (let i = 0; i < STEPS; i++) {
    env.frame.camera.setView(motionView(i));
    out.push({ id: `${tag} motion ${i}a`, pixels: await shoot(env, 1) });
    out.push({ id: `${tag} motion ${i}b`, pixels: await shoot(env, 1) });
  }
  return out;
}

/** Draw `variants` of `mode` with the switch off and on, and say how they differ. */
async function compare(ctx, occlusion, mode, variants) {
  const off = await session(ctx, { reuse: false, occlusion });
  const on = await session(ctx, { reuse: true, occlusion });
  try {
    let pa = [];
    let pb = [];
    const a = await counting(async () => { for (const v of variants) pa = pa.concat(await pictures(ctx, off, mode, v)); });
    const b = await counting(async () => { for (const v of variants) pb = pb.concat(await pictures(ctx, on, mode, v)); });
    ctx.eq(a.indexed, 0, `${mode}, occlusion ${occlusion}: the switch off makes no indexed draw`);
    ctx.assert(a.plain > 0, `${mode}: the switch off draws`);
    ctx.assert(b.indexed > 0, `${mode}, occlusion ${occlusion}: the switch on draws indexed (${b.indexed} indexed, ${b.plain} plain draws)`);
    ctx.eq(b.plain, 0, `${mode}, occlusion ${occlusion}: and nothing is drawn the plain way beside it`);
    ctx.eq(pa.length, pb.length, 'pictures drawn');
    let drawn = 0;
    for (let i = 0; i < pa.length; i++) {
      if (pa[i].id.includes(' view ')) { ctx.assert(coverage(pa[i].pixels, W, H) > 1500, `${pa[i].id}: the picture shows something (${coverage(pa[i].pixels, W, H)} pixels differ from the background)`); drawn++; }
      const d = diffPictures(pa[i].pixels, pb[i].pixels, 0);
      ctx.eq(d.pixels, 0, `${mode}, occlusion ${occlusion}, ${pa[i].id}: pixels that differ between the plain and the indexed draw`);
    }
    ctx.assert(drawn >= 3, 'the three views were drawn');
  } finally { off.env.done(); on.env.done(); }
}

export const tests = [
  {
    name: 'indexed: Flat draws the same bytes indexed as plain, at three views and in motion, occlusion on and off, mirrored, double-sided, hidden and tinted nodes in the file',
    break: 'indexed-slot-decode-wrong',
    rule: async (ctx) => {
      for (const occlusion of [true, false]) await compare(ctx, occlusion, 'flat', [null]);
    },
  },
  {
    name: 'indexed: Solid draws the same bytes indexed as plain (smooth normals, none, mirrored and double sided), at three views and in motion, occlusion on and off',
    break: 'indexed-slot-decode-wrong',
    rule: async (ctx) => {
      for (const occlusion of [true, false]) await compare(ctx, occlusion, 'solid', [null]);
    },
  },
  {
    name: 'indexed: Debug draws the same bytes indexed as plain in every view (cluster, object, material, normal, phase, depth), at three views and in motion, occlusion on and off',
    break: 'indexed-slot-decode-wrong',
    rule: async (ctx) => {
      for (const occlusion of [true, false]) await compare(ctx, occlusion, 'debug', DEBUG_VIEWS.map((v) => v.name));
    },
  },
  {
    name: 'indexed: after a guard trips (the table is gone) every renderer draws the plain picture again, whatever it drew the frame before',
    break: 'indexed-flag-stale',
    rule: async (ctx) => {
      for (const [mode, view] of [['flat', null], ['solid', null], ['debug', 'normals']]) {
        const off = await session(ctx, { reuse: false, occlusion: true });
        const on = await session(ctx, { reuse: true, occlusion: true });
        try {
          const plain = await pictures(ctx, off, mode, view);
          ctx.assert(await showMode(on.env.frame, mode), `${mode} is shown`);
          if (view) on.state.debugView = view;
          on.env.frame.camera.setView(VIEWS[0]);
          const before = await counting(async () => { await shoot(on.env); });
          ctx.assert(before.indexed > 0, `${mode}: indexed while the table is there`);
          on.env.frame.scene._disposeReuse(); // what a guard does: no table, no stream
          let got = [];
          const after = await counting(async () => { got = await pictures(ctx, on, mode, view); });
          ctx.eq(after.indexed, 0, `${mode}: nothing is drawn indexed after the guard tripped`);
          ctx.assert(on.env.frame.culler.draws(1).index === null, `${mode}: the Culler offers no indexed draw`);
          for (let i = 0; i < plain.length; i++) ctx.eq(diffPictures(plain[i].pixels, got[i].pixels, 0).pixels, 0, `${mode}, ${plain[i].id}: pixels that differ from the plain draw after the guard tripped`);
        } finally { off.env.done(); on.env.done(); }
      }
    },
  },
  {
    name: 'indexed: in motion with occlusion on the second pass draws phase 2\'s indices and not phase 1\'s, in Flat, Solid and Debug (the phase view)',
    break: 'indexed-phase1-lists',
    rule: async (ctx) => {
      for (const [mode, view] of [['flat', null], ['solid', null], ['debug', 'phase']]) await compare(ctx, true, mode, [view]);
    },
  },
  {
    name: 'indexed: with the switch off a frame is what it was: no table, no stream, no index pass, no option asked of the Culler, no indexed draw',
    break: 'reuse-table-default-on',
    rule: async (ctx) => {
      const off = await session(ctx, { reuse: false, occlusion: true });
      try {
        const f = off.env.frame;
        const scene = f.scene;
        ctx.eq(scene.reuse, null, 'no table, no stream');
        ctx.eq(f.culler.pipelines.indexArgs, null, 'no index pass was compiled');
        ctx.eq(scene.bounds.canonPipeline, null, 'no table kernel was compiled');
        const counts = await counting(async () => {
          for (const mode of ['flat', 'solid', 'debug']) {
            ctx.assert(await showMode(f, mode), `${mode} is shown`);
            ctx.assert(!('cullOptions' in f._entries.get(mode).renderer), `${mode} asks nothing of the Culler`);
            f.camera.setView(VIEWS[1]);
            await shoot(off.env);
            ctx.eq(f.culler.draws(1).index, null, `${mode}: the draw offers no index`);
            ctx.eq(f.culler.draws(2).index, null, `${mode}: nor in phase 2`);
            ctx.eq(f.culler.ixBuf, null, `${mode}: the Culler made no buffers for an index pass`);
          }
        });
        ctx.eq(counts.indexed, 0, 'no indexed draw');
        ctx.assert(counts.plain > 0, 'the plain draw is there');
      } finally { off.env.done(); }
    },
  },
  {
    name: 'indexed: the wire overlay of Solid draws plain with the switch on: its draw is today\'s, in cost and in picture, and the overlay going off brings the indexed draw back',
    break: 'solid-overlay-indexed',
    rule: async (ctx) => {
      const off = await session(ctx, { reuse: false, occlusion: true });
      const on = await session(ctx, { reuse: true, occlusion: true });
      try {
        for (const s of [off, on]) { ctx.assert(await showMode(s.env.frame, 'solid'), 'solid is shown'); s.env.frame.setToggles({ wire: true }); }
        const shots = [];
        const counts = [];
        for (const s of [off, on]) {
          const out = [];
          counts.push(await counting(async () => {
            for (const v of VIEWS) { s.env.frame.camera.setView(v); out.push(await shoot(s.env)); }
            for (let i = 0; i < 4; i++) { s.env.frame.camera.setView(motionView(i * 2)); out.push(await shoot(s.env, 1)); }
          }));
          shots.push(out);
        }
        ctx.eq(counts[1].indexed, 0, 'with the overlay on nothing is drawn indexed');
        ctx.assert(counts[1].plain > 0, 'the plain draw is there');
        ctx.assert(on.env.frame.culler.draws(1).index === null, 'and the Culler makes no stream for it');
        shots[0].forEach((p, i) => ctx.eq(diffPictures(p, shots[1][i], 0).pixels, 0, `overlay picture ${i}: pixels that differ with the switch on`));
        // the overlay off again: indexed
        on.env.frame.setToggles({ wire: false });
        on.env.frame.camera.setView(VIEWS[1]);
        const back = await counting(async () => { await shoot(on.env); });
        ctx.assert(back.indexed > 0, 'without the overlay Solid is indexed again');
      } finally { off.env.done(); on.env.done(); }
    },
  },
];
