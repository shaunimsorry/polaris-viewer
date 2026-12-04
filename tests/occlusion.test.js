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

// Occlusion culling: the picture with occlusion is the picture without it, pixel for pixel; the
// depth pyramid never claims more than the depth buffer holds; a frame with no history (after a
// load or a resize) is still right; the history, the hidden flags and the raster buckets behave.
// The scenes have real occluders: a wall in front of many boxes.

import { makeFrame, openBytes, readPixels, diffPictures, coverage, shaders } from './lib/engine.js';
import { referenceDraw } from './lib/refdraw.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh, boxData, mixedScene } from './lib/synth.js';
import { createTextureTarget } from '../src/core/frame.js';
import { Pyramid, pyramidSizes } from '../src/core/occlusion.js';

const deg = Math.PI / 180;

const material = (w, rgb) => w.material({ pbrMetallicRoughness: { baseColorFactor: [...rgb, 1], metallicFactor: 0 } });

/** A deterministic random sequence in [0, 1). */
function rng(seed) {
  let s = seed >>> 0;
  return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
}

/**
 * A wall (40 m wide, 16 m high, facing +z) with many boxes behind it, some of them poking out past
 * its edges, a dozen boxes in front of it, and nothing coplanar: no two surfaces tie in depth, so the
 * order of drawing cannot change a pixel. The camera looks at it along -z from some distance.
 */
function wallScene(seed = 1, behind = 160) {
  const w = new GlbWriter();
  const colours = [[0.9, 0.2, 0.2], [0.2, 0.8, 0.3], [0.25, 0.35, 0.9], [0.9, 0.8, 0.2]];
  const boxes = colours.map((c) => addMesh(w, boxData(), { material: material(w, c) }));
  const wall = addMesh(w, {
    positions: new Float32Array([-20, 0, 0, 20, 0, 0, 20, 16, 0, -20, 16, 0]),
    indices: new Uint16Array([0, 1, 2, 0, 2, 3]),
    min: [-20, 0, 0], max: [20, 16, 0],
  }, { material: material(w, [0.6, 0.6, 0.65]) });
  const r = rng(seed);
  const nodes = [w.node({ mesh: wall })];
  for (let k = 0; k < behind; k++) { // a grid wider and taller than the wall, jittered in depth
    const s = 1 + r() * 2;
    nodes.push(w.node({
      mesh: boxes[k % 4],
      translation: [-38 + (k % 20) * 4 + (r() - 0.5) * 2, 0.5 + Math.floor(k / 20) * 2.4 + r() * 0.5, -3 - r() * 22],
      scale: [s, s, s],
    }));
  }
  for (const side of [-1, 1]) { // behind the side edges: partly hidden, partly not
    for (let q = 0; q < 6; q++) {
      nodes.push(w.node({ mesh: boxes[q % 4], translation: [side * (19.2 + q * 0.7), 1 + q * 2.4, -4 - q * 0.9], scale: [1.6, 1.6, 1.6] }));
    }
  }
  for (let k = 0; k < 12; k++) { // in front of the wall
    nodes.push(w.node({ mesh: boxes[k % 4], translation: [-20 + r() * 40, 0.8 + r() * 7, 8 + r() * 8], scale: [1.4, 1.4, 1.4] }));
  }
  w.scene(nodes);
  return w.build();
}

const WALL_VIEWS = {
  front: { target: [0, 5, 0], distance: 40, azimuth: 0, elevation: 4 * deg },
  right: { target: [6, 5, 0], distance: 38, azimuth: 25 * deg, elevation: 8 * deg },
  high: { target: [0, 4, -5], distance: 45, azimuth: -15 * deg, elevation: 35 * deg },
  close: { target: [10, 6, 0], distance: 16, azimuth: 8 * deg, elevation: 3 * deg },
  far: { target: [0, 6, -10], distance: 90, azimuth: 0, elevation: 10 * deg },
};

/** Draw `view` and return the picture. */
async function draw(env, view) {
  env.frame.camera.setView(view);
  env.frame.renderFrame();
  return readPixels(env.device, env.target.texture, env.target.width, env.target.height);
}

/** Two frames of the same size on the same file: with occlusion and without. `size` may hold width, height and msaa. */
async function pair(ctx, bytes, size = {}) {
  const on = await makeFrame(ctx, { ...size, occlusion: true });
  const off = await makeFrame(ctx, { ...size, occlusion: false });
  await openBytes(on.frame, bytes);
  await openBytes(off.frame, bytes);
  return { on, off, done() { on.done(); off.done(); } };
}

const sum = (a) => Array.from(a).reduce((x, y) => x + y, 0);

// ------------------------------------------------------------------ the pyramid, on its own

const FILL = `
@group(0) @binding(0) var<storage, read> values: array<f32>;
@group(0) @binding(1) var<uniform> dims: vec4u; // width, height, samples
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.5, 1.0);
}
struct Out { @builtin(frag_depth) d: f32 }
@fragment fn fs(@builtin(position) pos: vec4f, @builtin(sample_index) s: u32) -> Out {
  return Out(values[(u32(pos.y) * dims.x + u32(pos.x)) * dims.z + s]);
}
`;

/**
 * Build the pyramid of a depth buffer whose sample `s` of pixel (x, y) holds `depth(x, y, s)`, and
 * return its levels. The depth is written by a draw that sets the depth of every sample itself.
 */
async function pyramidOf(ctx, pyramid, width, height, samples, depth) {
  const device = (await ctx.gpu()).device;
  const values = new Float32Array(width * height * samples);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) for (let s = 0; s < samples; s++) values[(y * width + x) * samples + s] = Math.fround(depth(x, y, s));
  const buffer = device.createBuffer({ size: Math.max(16, values.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(buffer, 0, values);
  const dims = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(dims, 0, new Uint32Array([width, height, samples, 0]));
  const texture = device.createTexture({ size: [width, height], format: 'depth32float', sampleCount: samples, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
  const module = device.createShaderModule({ code: FILL });
  const pipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module, entryPoint: 'vs' },
    fragment: { module, entryPoint: 'fs', targets: [] },
    depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always' },
    multisample: { count: samples },
  });
  const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer } }, { binding: 1, resource: { buffer: dims } }] });
  const enc = device.createCommandEncoder();
  const pass = enc.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: texture.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, group);
  pass.draw(3);
  pass.end();
  pyramid.configure(width, height, samples, texture);
  pyramid.encode(enc);
  device.queue.submit([enc.finish()]);
  const levels = await pyramid.readBack();
  texture.destroy();
  buffer.destroy();
  dims.destroy();
  return levels;
}

/**
 * What each texel of each level must hold: the smallest depth of the pixels it covers. Texel i of
 * level k covers 2^(k + 1) pixels from i * 2^(k + 1), and the last texel of a row also covers whatever
 * pixels are left over (an odd size). Worked out here from that sentence, not from the shader.
 */
function expectedLevels(width, height, samples, depth) {
  const out = [];
  for (let k = 0; ; k++) {
    const span = 2 ** (k + 1);
    const w = Math.max(1, Math.floor(width / span));
    const h = Math.max(1, Math.floor(height / span));
    const data = new Float32Array(w * h);
    for (let j = 0; j < h; j++) {
      for (let i = 0; i < w; i++) {
        const x1 = i === w - 1 ? width : (i + 1) * span;
        const y1 = j === h - 1 ? height : (j + 1) * span;
        let m = Infinity;
        for (let y = j * span; y < y1; y++) for (let x = i * span; x < x1; x++) for (let s = 0; s < samples; s++) m = Math.min(m, Math.fround(depth(x, y, s)));
        data[j * w + i] = m;
      }
    }
    out.push({ w, h, data });
    if (w === 1 && h === 1) return out;
  }
}

/** Depths with no pattern a wrong rule could hide in: every pixel and sample different, in (0.02, 0.98). */
function scattered(x, y, s) {
  let h = Math.imul(x + 1, 73856093) ^ Math.imul(y + 1, 19349663) ^ Math.imul(s + 1, 83492791);
  h = Math.imul(h ^ (h >>> 15), 2246822519);
  h = Math.imul(h ^ (h >>> 13), 3266489917);
  return 0.02 + 0.96 * (((h ^ (h >>> 16)) >>> 0) / 4294967296);
}

export const tests = [
  {
    name: 'occlusion: a wall in front of many boxes draws the same picture with occlusion and without, on still views, even when the history comes from another view',
    break: 'pyramid-uses-max',
    rule: async (ctx) => {
      for (const msaa of [4, 1]) { // the pyramid reads a multisampled or a single-sample depth texture
        const p = await pair(ctx, wallScene(1), { width: 157, height: 93, msaa }); // odd sizes
        try {
          let culled = 0;
          for (const [name, view] of Object.entries(WALL_VIEWS)) {
            const expected = await draw(p.off, view);
            ctx.assert(coverage(expected, 157, 93) > 300, `msaa ${msaa}, ${name}: the picture is empty`);
            for (let i = 1; i <= 3; i++) { // frame 1 has the history of the view before; frame 3 has its own
              const mine = await draw(p.on, view);
              const d = diffPictures(mine, expected, 0);
              ctx.eq(d.pixels, 0, `msaa ${msaa}, ${name}, frame ${i}: ${d.pixels} pixels differ from the picture without occlusion (largest difference ${d.max})`);
            }
            const r = await p.on.frame.culler.readBack();
            culled += r.inFrustum - r.visible;
          }
          ctx.assert(culled > 150, `msaa ${msaa}: the wall hid only ${culled} work items over all the views: the test would prove little`);
        } finally { p.done(); }
      }
    },
  },
  {
    name: 'occlusion: on every frame of a scripted camera path (with a cut in the middle) no object that comes into view is missing, and phase 2 draws them',
    break: 'occlusion-phase2-skipped',
    rule: async (ctx) => {
      const p = await pair(ctx, wallScene(3), {});
      try {
        const frames = 40;
        let secondDrew = 0;
        let hidden = 0;
        for (let i = 0; i < frames; i++) {
          const t = i / (frames - 1);
          const cut = i >= 20; // the camera jumps to the other side at frame 20
          const view = {
            target: [-12 + 24 * t, 5, -2],
            distance: cut ? 22 + 12 * t : 44 - 16 * t,
            azimuth: (cut ? 150 - 80 * t : -20 + 90 * t) * deg,
            elevation: (3 + 22 * t) * deg,
          };
          const expected = await draw(p.off, view);
          const mine = await draw(p.on, view);
          const d = diffPictures(mine, expected, 0);
          ctx.eq(d.pixels, 0, `frame ${i}: ${d.pixels} pixels differ from the picture without occlusion (largest difference ${d.max}, ${coverage(mine, 160, 120)} drawn)`);
          const r = await p.on.frame.culler.readBack();
          if (i > 0 && r.phases[1].drawn > 0) secondDrew++;
          hidden += r.inFrustum - r.visible;
        }
        ctx.assert(secondDrew >= 5, `phase 2 drew new work items on only ${secondDrew} of the frames`);
        ctx.assert(hidden > 400, `occlusion hid only ${hidden} work items over the path`);
      } finally { p.done(); }
    },
  },
  {
    name: 'pyramid: every texel is the smallest depth under it, at every level, for odd and even sizes, with 1 and 4 samples',
    break: 'pyramid-odd-edge-dropped',
    rule: async (ctx) => {
      const pyramid = new Pyramid((await ctx.gpu()).device, await shaders());
      await pyramid.init();
      try {
        for (const [width, height] of [[1, 1], [2, 3], [5, 7], [37, 23], [64, 48], [161, 121], [33, 2]]) {
          for (const samples of [1, 4]) {
            const levels = await pyramidOf(ctx, pyramid, width, height, samples, scattered);
            const want = expectedLevels(width, height, samples, scattered);
            const what = `${width}x${height}, ${samples} sample(s)`;
            ctx.eq(levels.map((l) => `${l.w}x${l.h}`).join(' '), want.map((l) => `${l.w}x${l.h}`).join(' '), `${what}: level sizes`);
            ctx.eq(pyramidSizes(width, height).length, want.length, `${what}: number of levels`);
            levels.forEach((l, k) => {
              for (let i = 0; i < l.data.length; i++) {
                if (l.data[i] !== want[k].data[i]) ctx.assert(false, `${what}: level ${k}, texel ${i % l.w},${Math.floor(i / l.w)} is ${l.data[i]}, the smallest depth under it is ${want[k].data[i]}`);
              }
            });
          }
        }
      } finally { pyramid.dispose(); }
    },
  },
  {
    name: 'pyramid: reversed-Z, a texel with one far sample is far: a hole in a near surface shows at every level, in any sample',
    break: 'pyramid-first-sample-only',
    rule: async (ctx) => {
      const pyramid = new Pyramid((await ctx.gpu()).device, await shaders());
      await pyramid.init();
      try {
        const near = 0.9;
        // a near surface everywhere; sample 3 of pixel (10, 5) is nothing (0, the clear value: infinitely far)
        // and the corner pixel, in the extra column and row of the odd size, is a little farther than the rest
        const depth = (x, y, s) => (x === 10 && y === 5 && s === 3 ? 0 : x === 32 && y === 16 && s === 0 ? 0.2 : near);
        const levels = await pyramidOf(ctx, pyramid, 33, 17, 4, depth);
        ctx.eq(levels[0].data[2 * levels[0].w + 5], 0, 'the texel over the hole holds the far value, not the near one');
        ctx.eq(levels[0].data[0], Math.fround(near), 'a texel with only near samples holds the near value');
        const lastX = levels[0].w - 1;
        const lastY = levels[0].h - 1;
        ctx.eq(levels[0].data[lastY * levels[0].w + lastX], Math.fround(0.2), 'the corner texel holds its farther depth');
        ctx.eq(levels[levels.length - 1].data[0], 0, 'the top level holds the farthest depth of the whole buffer');
        const mid = levels[2];
        ctx.eq(mid.data[1], 0, 'the level-2 texel over the hole (pixels 8 to 15 across, 0 to 7 down) holds the far value');
        ctx.eq(mid.data[0], Math.fround(near), 'the level-2 texel next to it holds the near value');
        ctx.assert(mid.data[mid.w * mid.h - 1] > 0 && mid.data[mid.w * mid.h - 1] <= Math.fround(0.2), 'the corner texel of level 2 is far but not infinitely');
      } finally { pyramid.dispose(); }
    },
  },
  {
    name: 'occlusion: the first frame after a load has no history and still draws the right picture',
    break: 'occlusion-history-kept-on-reload',
    rule: async (ctx) => {
      const p = await pair(ctx, wallScene(1), {});
      try {
        for (let i = 0; i < 3; i++) await draw(p.on, WALL_VIEWS.front);
        ctx.assert(sum(await p.on.frame.culler.readHistory()) > 20, 'the history of the first file should hold visible work items');
        await openBytes(p.on.frame, wallScene(2)); // another file with as many work items
        await openBytes(p.off.frame, wallScene(2));
        const history = await p.on.frame.culler.readHistory();
        ctx.eq(sum(history), 0, 'work items in the history of the new file before its first frame');
        const mine = await draw(p.on, WALL_VIEWS.front);
        const r = await p.on.frame.culler.readBack();
        ctx.eq(r.phases[0].drawn, 0, 'work items drawn in phase 1 of the first frame');
        ctx.assert(r.phases[1].drawn > 100, `phase 2 drew only ${r.phases[1].drawn} work items`);
        const d = diffPictures(mine, await draw(p.off, WALL_VIEWS.front), 0);
        ctx.eq(d.pixels, 0, `${d.pixels} pixels differ from the picture without occlusion`);
      } finally { p.done(); }
    },
  },
  {
    name: 'occlusion: the first frame after a resize has no history and still draws the right picture',
    break: 'occlusion-history-kept-on-resize',
    rule: async (ctx) => {
      const p = await pair(ctx, wallScene(1), {});
      const targets = [];
      try {
        for (let i = 0; i < 3; i++) await draw(p.on, WALL_VIEWS.front);
        ctx.assert(sum(await p.on.frame.culler.readHistory()) > 20, 'the history should hold visible work items before the resize');
        for (const e of [p.on, p.off]) {
          const t = createTextureTarget(e.device, 97, 61);
          targets.push(t);
          e.frame.setTarget(t);
          e.target = t;
        }
        const mine = await draw(p.on, WALL_VIEWS.front);
        const r = await p.on.frame.culler.readBack();
        ctx.eq(r.phases[0].drawn, 0, 'work items drawn in phase 1 of the first frame after the resize');
        ctx.assert(r.phases[1].drawn > 100, `phase 2 drew only ${r.phases[1].drawn} work items`);
        const expected = await draw(p.off, WALL_VIEWS.front);
        ctx.assert(coverage(expected, 97, 61) > 200, 'the picture is empty');
        const d = diffPictures(mine, expected, 0);
        ctx.eq(d.pixels, 0, `${d.pixels} pixels differ from the picture without occlusion`);
        const again = await draw(p.on, WALL_VIEWS.front); // and the next frame uses what the first one stored
        ctx.eq(diffPictures(again, expected, 0).pixels, 0, 'the second frame after the resize differs');
        const r2 = await p.on.frame.culler.readBack();
        ctx.assert(r2.phases[0].drawn > 20, 'the second frame draws the history in phase 1');
      } finally { p.done(); for (const t of targets) t.destroy(); }
    },
  },
  {
    name: 'occlusion: in a still view the history settles: phase 1 draws exactly the visible work items and phase 2 draws none',
    break: 'occlusion-history-not-updated',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, { occlusion: true });
      try {
        await openBytes(env.frame, wallScene(1));
        const seen = [];
        for (let i = 0; i < 4; i++) {
          await draw(env, WALL_VIEWS.front);
          seen.push(await env.frame.culler.readBack());
        }
        const [a, b, c, d] = seen;
        ctx.eq(a.phases[0].drawn, 0, 'frame 1: phase 1 (no history)');
        ctx.assert(a.phases[1].drawn > 100, `frame 1: phase 2 drew only ${a.phases[1].drawn}`);
        ctx.eq(a.phases[1].drawn, a.inFrustum, 'frame 1: everything in the frustum is drawn (nothing hides anything in an empty pyramid)');
        ctx.eq(b.phases[0].drawn, a.phases[1].drawn, 'frame 2: phase 1 draws what frame 1 drew');
        ctx.eq(b.phases[1].drawn, 0, 'frame 2: nothing new for phase 2');
        ctx.assert(b.visible < b.inFrustum - 50, `the wall hides only ${b.inFrustum - b.visible} work items`);
        for (const [n, f] of [['3', c], ['4', d]]) {
          ctx.eq(f.phases[0].drawn, f.visible, `frame ${n}: phase 1 draws the work items that are visible`);
          ctx.eq(f.phases[1].drawn, 0, `frame ${n}: phase 2 draws nothing`);
        }
        ctx.eq(sum(await env.frame.culler.readHistory()), d.visible, 'history entries set');
      } finally { env.done(); }
    },
  },
  {
    name: 'occlusion: a node hidden after it was visible is not drawn in phase 1, and shown again it is drawn in phase 2',
    break: 'occlusion-phase1-ignores-hidden',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, { occlusion: true });
      try {
        const synth = mixedScene();
        const { model, bin } = await openBytes(env.frame, synth.bytes);
        const view = { target: [0, 1, 0], distance: 9, azimuth: 20 * deg, elevation: 8 * deg };
        const node = synth.nodes['box b'];
        const refPicture = async (hidden) => {
          const ref = createTextureTarget(env.device, env.target.width, env.target.height);
          const r = referenceDraw(env.device, env.shaders, model, bin, env.frame, ref, hidden);
          const pic = await readPixels(env.device, ref.texture, ref.width, ref.height);
          r.destroy();
          ref.destroy();
          return pic;
        };
        let shown;
        for (let i = 0; i < 4; i++) shown = await draw(env, view);
        const before = await env.frame.culler.readBack();
        ctx.eq(before.phases[1].drawn, 0, 'the view has settled');
        ctx.eq(diffPictures(shown, await refPicture(new Set()), 2).pixels, 0, 'the settled picture differs from the reference');
        env.frame.scene.setVisible(node, false);
        const gone = await draw(env, view);
        const after = await env.frame.culler.readBack();
        ctx.eq(after.phases[0].drawn, before.phases[0].drawn - 1, 'work items drawn in phase 1 with one node hidden');
        ctx.eq(diffPictures(gone, await refPicture(new Set([node])), 2).pixels, 0, 'the picture with the node hidden differs from the reference');
        ctx.assert(diffPictures(gone, shown, 2).pixels > 20, 'hiding the node changed nothing');
        env.frame.scene.setVisible(node, true);
        const back = await draw(env, view);
        const again = await env.frame.culler.readBack();
        ctx.eq(again.phases[1].drawn, 1, 'work items phase 2 draws when the node is shown again');
        ctx.eq(diffPictures(back, shown, 0).pixels, 0, 'showing the node again did not restore the picture');
      } finally { env.done(); }
    },
  },
  {
    name: 'occlusion: the three raster buckets draw the right faces in phase 1 and in phase 2 (mirrored node, double-sided material)',
    break: 'cull-buckets-collapsed',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, { occlusion: true });
      try {
        const synth = mixedScene();
        const { model, bin } = await openBytes(env.frame, synth.bytes);
        const views = {
          mirror: { target: [6, 0.5, -8], distance: 9, azimuth: 160 * deg, elevation: 30 * deg },
          triangle: { target: [10, 1, -10.5], distance: 9, azimuth: 90 * deg, elevation: 15 * deg },
          behind: { target: [8, 1, -4], distance: 40, azimuth: 225 * deg, elevation: 20 * deg },
        };
        for (const [name, view] of Object.entries(views)) {
          for (let i = 1; i <= 3; i++) { // frame 1 draws through phase 2 (the last view's history is no help), frame 3 through phase 1
            const mine = await draw(env, view);
            const ref = createTextureTarget(env.device, env.target.width, env.target.height);
            const r = referenceDraw(env.device, env.shaders, model, bin, env.frame, ref);
            const theirs = await readPixels(env.device, ref.texture, ref.width, ref.height);
            r.destroy();
            ref.destroy();
            ctx.assert(coverage(mine, env.target.width, env.target.height) > 100, `${name}: the picture is empty`);
            const d = diffPictures(mine, theirs, 2);
            ctx.eq(d.pixels, 0, `${name}, frame ${i}: ${d.pixels} pixels differ from the reference (largest difference ${d.max})`);
          }
          const counts = (await env.frame.culler.readBack()).counts;
          ctx.assert(counts[0] > 0 && counts[1] + counts[2] > 0, `${name}: buckets in use ${counts}`);
        }
      } finally { env.done(); }
    },
  },
];
