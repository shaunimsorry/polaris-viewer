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

// Ambient occlusion of Lit (job J6, src/render/lit/ao.js and its three WGSL files). Two kinds of test. Pictures: the whole frame draws a scene with the occlusion
// on and off and the 8-bit pictures are compared (an inner corner is darker, an open plane is not, the sun's light is not). The chain alone: a depth buffer is
// made from planes worked out here in doubles (a perspective camera and an orthographic one, which no camera of the viewer makes yet), the hook's chain runs on it
// and the half-size occlusion it leaves is read back. The policy (when the chain runs) and the loop (one frame more after the camera stops) are tested with the
// frame's own loop and a scheduler turned by hand.

import { makeFrame, openBytes, readPixels, shaders as loadTestShaders, showMode } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh, gridData } from './lib/synth.js';
import { createLitRenderer, invertMat4, LIT_WGSL } from '../src/render/lit/index.js';
import { AO_STRONG_MS, AO_WEAK_MS, AoPolicy, aoTexts, createAo, litFrameDrewChain, litFrameMs } from '../src/render/lit/ao.js';
import { createTextureTarget } from '../src/core/frame.js';
import { requestGpu, TimestampRing } from '../src/platform/gpu.js';
import { TERMS } from '../src/core/look.js';
import { Camera, DEFAULT_LOOK } from '../src/core/camera.js';

const PI = Math.PI;
const unit = (v) => { const l = Math.hypot(...v); return v.map((x) => x / l); };
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
let testShaders = null;

/** The pixels of an rg32float texture, as two Float32Arrays (width * height each): the occlusion (x) and the depth of the texel (y). */
async function readOcclusion(device, texture, width, height) {
  const bytesPerRow = Math.ceil((width * 8) / 256) * 256;
  const buf = device.createBuffer({ size: bytesPerRow * height, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture }, { buffer: buf, bytesPerRow }, [width, height]);
  device.queue.submit([enc.finish()]);
  await buf.mapAsync(GPUMapMode.READ);
  const f32 = new Float32Array(buf.getMappedRange().slice(0));
  buf.unmap();
  buf.destroy();
  const ao = new Float32Array(width * height);
  const depth = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      ao[y * width + x] = f32[(y * bytesPerRow) / 4 + 2 * x];
      depth[y * width + x] = f32[(y * bytesPerRow) / 4 + 2 * x + 1];
    }
  }
  return { ao, depth };
}

// ------------------------------------------------------------------------ the frame, with Lit

/** A frame with the Lit renderer (and Flat, shown first); `hooks` are the hooks of `createLitRenderer`. */
async function makeEnv(ctx, { width = 160, height = 120, hooks, ...rest } = {}) {
  const env = await makeFrame(ctx, {
    width, height, wgsl: [LIT_WGSL], ...rest,
    renderers: { lit: () => { env.lit = createLitRenderer(hooks); return env.lit; } },
  });
  return env;
}

const material = (w, rgb) => w.material({ pbrMetallicRoughness: { baseColorFactor: [...rgb, 1], metallicFactor: 0, roughnessFactor: 1 } });

/**
 * A floor 20 m square at y = 0 (facing +Y) and, when `wall` is set, a wall 20 m square at z = -5 that rises from the floor (facing +Z, toward a camera at z > -5).
 * The inner corner is the line y = 0, z = -5.
 */
function cornerFile({ wall = true, floor = true, rgb = [0.8, 0.8, 0.8] } = {}) {
  const w = new GlbWriter();
  const mat = material(w, rgb);
  const nodes = [];
  if (floor) nodes.push(w.node({ name: 'floor', mesh: addMesh(w, gridData(4, 20), { material: mat }) }));
  if (wall) {
    const s = Math.SQRT1_2;
    nodes.push(w.node({ name: 'wall', mesh: addMesh(w, gridData(4, 20), { material: mat }), rotation: [s, 0, 0, s], translation: [0, 10, -5] }));
  }
  w.scene(nodes);
  return w.build();
}

/** The corner of `cornerFile` and a plate 3 m square that floats in front of it: its bottom edge 1.1 m above the floor, its face (toward +Z) 2 m in front of the wall, centred at x = 0. */
function plateFile(rgb = [0.8, 0.8, 0.8]) {
  const w = new GlbWriter();
  const mat = material(w, rgb);
  const s = Math.SQRT1_2;
  const quad = (n, size, translation) => w.node({ mesh: addMesh(w, gridData(n, size), { material: mat }), rotation: [s, 0, 0, s], translation });
  w.scene([
    w.node({ name: 'floor', mesh: addMesh(w, gridData(4, 20), { material: mat }) }),
    quad(4, 20, [0, 10, -5]),
    quad(2, 3, [0, 2.6, -3]),
  ]);
  return w.build();
}

/** The pixel of a picture w x h that the world point `p` falls in (the camera's own projection). */
function pixelOf(camera, p, w, h) {
  const d = p.map((v, k) => v - camera.eye[k]);
  const t = Math.tan(camera.fovY / 2);
  const depth = dot(d, camera.forward);
  const nx = dot(d, camera.right) / depth / (t * (w / h));
  const ny = dot(d, camera.up) / depth / t;
  return [Math.floor(((nx + 1) / 2) * w), Math.floor(((1 - ny) / 2) * h)];
}

/** The look of the picture tests: the default light, the occlusion drawn in every frame. */
const lookOf = (patch = {}) => ({ ...DEFAULT_LOOK, aoPolicy: 'always', ...patch });

/** Draw the shown Lit frame again and read the picture (rgba8, width * height * 4). */
async function shot(env, frames = 2) {
  for (let i = 0; i < frames; i++) env.frame.renderFrame();
  await env.device.queue.onSubmittedWorkDone();
  return readPixels(env.device, env.target.texture, env.target.width, env.target.height);
}

const at = (pic, w, [x, y]) => Array.from(pic.subarray((y * w + x) * 4, (y * w + x) * 4 + 3));
const sum3 = (c) => c[0] + c[1] + c[2];

/** The largest channel difference between two pictures, and the pixel it is at. */
function maxDiff(a, b, w) {
  let max = 0;
  let where = [0, 0];
  for (let i = 0; i < a.length; i += 4) {
    for (let c = 0; c < 3; c++) {
      const d = Math.abs(a[i + c] - b[i + c]);
      if (d > max) { max = d; where = [(i / 4) % w, Math.floor(i / 4 / w)]; }
    }
  }
  return { max, where };
}

/** Show a corner scene in Lit from `eye` looking along `forward`, with the look; the hooks' occlusion is on (`ao`) or off. */
async function setUp(ctx, env, file, { eye = [0, 2.2, 6.5], forward = [0, -0.22, -1], look = lookOf() } = {}) {
  await openBytes(env.frame, file);
  env.frame.camera.setLookFrom(eye, unit(forward), [0, 1, 0]);
  env.frame.setLook(look);
  ctx.assert(await showMode(env.frame, 'lit'), 'Lit is shown');
}

// ------------------------------------------------------------------------ the chain alone, on a depth buffer made here

const SKY = 0; // the depth the buffer is cleared to

/** A perspective camera (the viewer's own) at the origin looking along `forward`: its camera-relative view-projection matrix. */
function perspectiveMatrix(forward, aspect) {
  const cam = new Camera();
  cam.setLookFrom([0, 0, 0], unit(forward), [0, 1, 0]);
  return cam.projection(aspect);
}

/** An orthographic view-projection like the one of the Lit test: half width `hw`, half height `hh`, depth 1 on the near plane at `d0` and 0 at `range` metres from it; camera-relative. */
function orthoMatrix(forward, { hw = 4, hh = 3, d0 = 3, range = 50 } = {}) {
  const fwd = unit(forward);
  const side = unit([-fwd[2], 0, fwd[0]]);
  const upv = cross(side, fwd);
  const rows = [
    [side[0] / hw, side[1] / hw, side[2] / hw, 0],
    [upv[0] / hh, upv[1] / hh, upv[2] / hh, 0],
    [-fwd[0] / range, -fwd[1] / range, -fwd[2] / range, 1 + d0 / range],
    [0, 0, 0, 1],
  ];
  const m = new Float32Array(16);
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) m[c * 4 + r] = rows[r][c];
  return m;
}

/** The product of the column-major matrix `m` and the point (x, y, z, 1). */
const project = (m, p) => [0, 1, 2, 3].map((r) => m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r]);

/**
 * The depth buffer of a floor (y = -`eye`, in camera-relative space) and a wall (z = -`wallZ`, rising `wallHeight` metres from the floor), seen through `matrix`:
 * for each pixel the ray (from the matrix alone, as the shaders do) meets the nearer of the two; nothing is `SKY`. The floor exists in front of the wall only.
 * @returns {Float32Array} width * height depth values (reversed: 1 on the near plane)
 */
function planeDepths(matrix, width, height, { eye = 1.6, wallZ = 4, wallHeight = 100 } = {}) {
  const inv = invertMat4(matrix);
  const homog = (ndc, z) => { const h = [0, 1, 2, 3].map((r) => inv[r] * ndc[0] + inv[4 + r] * ndc[1] + inv[8 + r] * z + inv[12 + r]); return [h[0] / h[3], h[1] / h[3], h[2] / h[3], h[3]]; };
  const out = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const ndc = [((x + 0.5) / width) * 2 - 1, 1 - ((y + 0.5) / height) * 2];
      const a = homog(ndc, 1);
      const b = homog(ndc, 0.5);
      const ortho = Math.abs(a[3] - b[3]) <= 1e-5 * Math.max(Math.abs(a[3]), Math.abs(b[3]));
      const dir = unit([b[0] - a[0], b[1] - a[1], b[2] - a[2]]);
      const o = ortho ? a.slice(0, 3) : [0, 0, 0];
      let best = Infinity;
      if (dir[1] < 0) {
        const t = (-eye - o[1]) / dir[1];
        const p = [o[0] + dir[0] * t, o[1] + dir[1] * t, o[2] + dir[2] * t];
        if (t > 0 && p[2] >= -wallZ && t < best) best = t;
      }
      if (dir[2] < 0) {
        const t = (-wallZ - o[2]) / dir[2];
        const p = [o[0] + dir[0] * t, o[1] + dir[1] * t, o[2] + dir[2] * t];
        if (t > 0 && p[1] >= -eye && p[1] <= -eye + wallHeight && t < best) best = t;
      }
      if (best === Infinity) { out[y * width + x] = SKY; continue; }
      const c = project(matrix, [o[0] + dir[0] * best, o[1] + dir[1] * best, o[2] + dir[2] * best]);
      out[y * width + x] = c[2] / c[3];
    }
  }
  return out;
}

/**
 * Run the hook's chain on a depth buffer (single-sampled, so the chain reads `texture_depth_2d`) and read back the half-size occlusion it leaves.
 * @returns {Promise<{ ao: Float32Array, hw: number, hh: number, width: number, height: number }>}
 */
async function runChain(ctx, { matrix, depths, width, height, look = lookOf() }) {
  const { device } = await ctx.gpu();
  testShaders ||= await loadTestShaders([LIT_WGSL]);
  const depth = device.createTexture({ size: [width, height], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
  const src = device.createTexture({ size: [width, height], format: 'r32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  const ao = createAo();
  try {
    device.queue.writeTexture({ texture: src }, depths, { bytesPerRow: width * 4, rowsPerImage: height }, [width, height]);
    const module = device.createShaderModule({
      code: `@group(0) @binding(0) var src: texture_2d<f32>;
struct Out { @builtin(frag_depth) d: f32 }
@vertex fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f { let p = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u)); return vec4f(p * 2.0 - 1.0, 0.0, 1.0); }
@fragment fn fs(@builtin(position) pos: vec4f) -> Out { var o: Out; o.d = textureLoad(src, vec2i(pos.xy), 0).x; return o; }`,
    });
    const pipeline = await device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [] },
      primitive: { topology: 'triangle-list' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always' },
    });
    const enc = device.createCommandEncoder();
    const pass = enc.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: depth.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: src.createView() }] }));
    pass.draw(3);
    pass.end();
    await ao.init({ device, shaders: testShaders, msaa: 1, toggles: () => ({ shadows: true, ao: true, sky: true, wire: false }), look: () => look });
    ao.resize(width, height);
    const f = {
      encoder: enc, depthView: depth.createView(), depthTexture: depth, size: { width, height }, look, toggles: { shadows: true, ao: true, sky: true, wire: false },
      timing: null, keepDepth: true, camera: { projection: () => matrix, revision: 0 },
    };
    ao.encode(f, { width, height });
    device.queue.submit([enc.finish()]);
    const tex = ao.debug().textures;
    const out = await readOcclusion(device, tex.occlusion, tex.hw, tex.hh);
    return { ao: out.ao, depth: out.depth, hw: tex.hw, hh: tex.hh, width, height };
  } finally { ao.dispose(); depth.destroy(); src.destroy(); }
}

/** The occlusion texel that holds the point `p` (camera-relative) of a picture of `width` x `height` seen through `matrix`. */
function texelOf(matrix, p, width, height) {
  const c = project(matrix, p);
  const x = Math.floor(((c[0] / c[3] + 1) / 2) * width);
  const y = Math.floor(((1 - c[1] / c[3]) / 2) * height);
  return [x >> 1, y >> 1];
}

/** A compute kernel built from the chain's module text (`kernel` is the chain's, planted breaks in), run over `input` (vec4f each) with a matrix; `outCount` vec4f come back. */
async function runKernel(ctx, kernel, { input, matrix = new Float32Array(16), outCount }) {
  const { device } = await ctx.gpu();
  testShaders ||= await loadTestShaders([LIT_WGSL]);
  const texts = aoTexts(testShaders, { msaa: 1 });
  const prelude = `@group(1) @binding(0) var<storage, read> kin: array<vec4f>;
@group(1) @binding(1) var<storage, read_write> kout: array<vec4f>;
@group(1) @binding(2) var<uniform> kmat: mat4x4f;`;
  const module = device.createShaderModule({ code: `${texts.kernel}\n${prelude}\n${kernel}` });
  const info = await module.getCompilationInfo();
  ctx.assert(info.messages.every((m) => m.type !== 'error'), `the kernel does not compile: ${info.messages.map((m) => `${m.lineNum}: ${m.message}`).join('; ')}`);
  const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  const inBuf = device.createBuffer({ size: Math.max(16, input.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const outBuf = device.createBuffer({ size: outCount * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const matBuf = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const stage = device.createBuffer({ size: outCount * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  try {
    device.queue.writeBuffer(inBuf, 0, input);
    device.queue.writeBuffer(matBuf, 0, matrix);
    const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(1), entries: [inBuf, outBuf, matBuf].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(1, group);
    pass.dispatchWorkgroups(input.length / 4);
    pass.end();
    enc.copyBufferToBuffer(outBuf, 0, stage, 0, outCount * 16);
    device.queue.submit([enc.finish()]);
    await stage.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(stage.getMappedRange().slice(0));
    stage.unmap();
    return out;
  } finally { inBuf.destroy(); outBuf.destroy(); matBuf.destroy(); stage.destroy(); }
}

// ------------------------------------------------------------------------ the loop: one frame more after the camera stops

function fakeScheduler() {
  const s = {
    requests: 0, pending: null, next: 1,
    request(fn) { s.requests++; s.pending = { id: s.next++, fn }; return s.pending.id; },
    cancel(id) { if (s.pending && s.pending.id === id) s.pending = null; },
  };
  return s;
}

/** Run the pending tick (the clock `ms` later); true when there was one. */
function tick(sched, clock, ms = 1000 / 60) {
  const p = sched.pending;
  if (!p) return false;
  sched.pending = null;
  clock.t += ms;
  p.fn();
  return true;
}

function drain(sched, clock, max = 60) {
  let n = 0;
  while (n < max && tick(sched, clock)) n++;
  return n;
}

/**
 * A frame in Lit with the 'still' policy and the hook's own chain, a fake scheduler and a clock; `frames` records, for every frame drawn, whether it made the chain.
 * The scene is the corner, the camera has been still for a while.
 */
async function loopEnv(ctx) {
  const clock = { t: 1000 };
  let hook = null;
  const frames = [];
  const env = await makeEnv(ctx, { hooks: { ao: () => (hook = createAo()) }, extra: { now: () => clock.t, maxFramesInFlight: Infinity } });
  env.hook = () => hook;
  env.clock = clock;
  env.frames = frames;
  env.sched = fakeScheduler();
  await setUp(ctx, env, cornerFile(), { look: lookOf({ aoPolicy: 'still' }) });
  env.frame.onFrame = () => frames.push(hook.debug().drawn);
  env.frame.start(env.sched);
  drain(env.sched, clock);
  frames.length = 0;
  return env;
}

/**
 * The hook alone, on a depth buffer that is all sky: `step` encodes one frame (the chain, when the policy draws it) with the revisions of `state` and the timings
 * `latest` (the ring's `latest`, or null for a device without timestamps) and says what the hook did.
 */
async function policyRig(ctx, { now, look = { ...DEFAULT_LOOK, aoPolicy: 'auto' } } = {}) {
  const { device } = await ctx.gpu();
  testShaders ||= await loadTestShaders([LIT_WGSL]);
  const width = 64; const height = 48;
  const depth = device.createTexture({ size: [width, height], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
  const depthView = depth.createView();
  const matrix = perspectiveMatrix([0, -0.3, -1], width / height);
  const ao = createAo(now ? { now } : {});
  const toggles = { shadows: true, ao: true, sky: true, wire: false };
  const listeners = [];
  const on = (name, fn) => { const l = { name, fn }; listeners.push(l); return () => listeners.splice(listeners.indexOf(l), 1); };
  await ao.init({ device, shaders: testShaders, msaa: 1, toggles: () => toggles, look: () => look, on });
  ao.resize(width, height);
  const state = { camera: 0, look: 0, sun: 0 };
  return {
    ao,
    state,
    emit(name) { for (const l of [...listeners]) if (l.name === name) l.fn({}); },
    step(latest = null) {
      const encoder = device.createCommandEncoder();
      const f = {
        encoder, depthView, depthTexture: depth, size: { width, height }, look, toggles, keepDepth: true,
        timing: latest ? { latest, writes: () => undefined } : null,
        camera: { projection: () => matrix, revision: state.camera },
        revisions: { look: state.look, sun: state.sun, scene: 0, visibility: 0, selection: 0 },
      };
      ao.encode(f, { width, height });
      device.queue.submit([encoder.finish()]);
      return ao.debug();
    },
    done() { ao.dispose(); depth.destroy(); },
  };
}

// ------------------------------------------------------------------------ the tests

export const tests = [
  {
    name: 'ao: an inner corner is darker than an open plane: the wall and the floor beside it darken, the floor far from it does not',
    break: 'ao-normal-flipped',
    rule: async (ctx) => {
      const env = await makeEnv(ctx);
      try {
        await setUp(ctx, env, cornerFile());
        const w = env.target.width;
        const h = env.target.height;
        const cam = env.frame.camera;
        const on = await shot(env);
        env.frame.setToggles({ ao: false });
        const off = await shot(env);
        const wall = pixelOf(cam, [0, 0.3, -5], w, h);
        const foot = pixelOf(cam, [0, 0, -4.7], w, h);
        const open = pixelOf(cam, [0, 0, 1.5], w, h);
        const [wOn, wOff] = [sum3(at(on, w, wall)), sum3(at(off, w, wall))];
        const [fOn, fOff] = [sum3(at(on, w, foot)), sum3(at(off, w, foot))];
        ctx.assert(wOn < 0.92 * wOff, `the wall 0.3 m above the corner is darker with the occlusion: ${wOn} against ${wOff} without`);
        ctx.assert(fOn <= fOff - 3, `the floor 0.3 m from the corner is darker with the occlusion: ${fOn} against ${fOff} without`);
        ctx.assert(sum3(at(on, w, open)) >= sum3(at(off, w, open)) - 3, 'the open floor is not darker than without');
        // and the corner is darker than the open plane in proportion
        const ratio = (p) => sum3(at(on, w, p)) / sum3(at(off, w, p));
        ctx.assert(ratio(wall) < ratio(open) - 0.05, `the wall's ratio ${ratio(wall)} is under the open floor's ${ratio(open)}`);
      } finally { env.done(); }
    },
  },
  {
    name: 'ao: an open plane is unchanged within 1/255 (a floor to the horizon seen at a grazing angle, and a wall seen face on), the sky beside it exactly',
    break: 'ao-self-occlusion-bias',
    rule: async (ctx) => {
      for (const [file, eye, forward] of [
        [cornerFile({ wall: false }), [0, 1.2, 4], [0, -0.04, -1]],
        [cornerFile({ floor: false }), [0, 4, 4], [0, 0, -1]],
        [cornerFile({ wall: false }), [0, 8, 3], [0.2, -0.8, -1]],
      ]) {
        const env = await makeEnv(ctx);
        try {
          await setUp(ctx, env, file, { eye, forward });
          const on = await shot(env);
          env.frame.setToggles({ ao: false });
          const off = await shot(env);
          const d = maxDiff(on, off, env.target.width);
          ctx.assert(d.max <= 1, `the picture with the occlusion differs by ${d.max} levels at ${d.where} from the picture without (an open plane: at most 1)`);
        } finally { env.done(); }
      }
    },
  },
  {
    name: 'ao: the occlusion darkens the sky light only: a pixel never gets darker than its sun light alone, and the pixels in the corner do get darker',
    break: 'ao-applied-to-sun',
    rule: async (ctx) => {
      // a white sky and no haze, so that the sun's share of a grey pixel is `1 - share` in every channel
      const terms = TERMS.brdf | TERMS.skyAmbient | TERMS.ao;
      const env = await makeEnv(ctx);
      try {
        await setUp(ctx, env, cornerFile(), { look: lookOf({ skyColour: [1, 1, 1], skyLux: 4000, terms, bounce: 0 }) }); // bounce 0: the ground's light is sky light too (the sun's own bounce would be left in the "sun only" picture)
        const w = env.target.width;
        const on = await shot(env);
        env.frame.setToggles({ ao: false });
        const off = await shot(env);
        env.frame.setLook({ skyLux: 0 });
        const sunOnly = await shot(env);
        // the corner line (y = 0, z = -5) is a row of the picture: on it the MSAA resolve of the wall and the floor mixes two pixels' share and colour (mean(colour) x mean(share)
        // is not mean(colour x share)), which can be 2 levels under the sun light alone; everywhere else a pixel has one surface and must be within 1 level
        const lineRow = pixelOf(env.frame.camera, [0, 0, -5], w, env.target.height)[1];
        let darker = 0;
        let worstAway = 0; let whereAway = [0, 0];
        let worstLine = 0; let whereLine = [0, 0];
        for (let i = 0; i < on.length; i += 4) {
          const x = (i / 4) % w; const y = Math.floor(i / 4 / w);
          const onLine = Math.abs(y - lineRow) <= 1;
          for (let c = 0; c < 3; c++) {
            const lost = sunOnly[i + c] - on[i + c];
            if (onLine) { if (lost > worstLine) { worstLine = lost; whereLine = [x, y]; } } else if (lost > worstAway) { worstAway = lost; whereAway = [x, y]; }
            if (on[i + c] < off[i + c] - 2) darker++;
          }
        }
        ctx.assert(darker >= 20, `the occlusion darkens the corner: ${darker} channel values are under their value without it`);
        ctx.assert(worstAway <= 1, `a pixel away from the corner line (row ${lineRow} +-1) is darker than its sun light alone by ${worstAway} levels at ${whereAway}: the sun's light was occluded too (at most 1; picture width ${w})`);
        ctx.assert(worstLine <= 2, `a pixel on the corner line (row ${lineRow} +-1) is darker than its sun light alone by ${worstLine} levels at ${whereLine} (at most 2: the MSAA resolve of two surfaces' share and colour)`);
      } finally { env.done(); }
    },
  },
  {
    name: 'ao: positions come from the depth through the inverse view-projection, for a perspective matrix and an orthographic one (parallel rays that start on the near plane), and the chain finds the corner and leaves the open planes alone in both',
    break: 'ao-assumes-perspective',
    rule: async (ctx) => {
      // 1. the function of positions, in a compute kernel built from the chain's text
      const fwd = unit([0.3, -0.5, -1]);
      const side = unit([-fwd[2], 0, fwd[0]]);
      const upv = cross(side, fwd);
      const hw = 4; const hh = 3; const d0 = 3; const range = 50;
      const ortho = orthoMatrix(fwd, { hw, hh, d0, range });
      const aspect = 1.6;
      const cam = new Camera();
      cam.setLookFrom([0, 0, 0], fwd, [0, 1, 0]);
      const persp = cam.projection(aspect);
      const points = [[0, 0, 0.9], [0.7, -0.4, 0.5], [-0.9, 0.8, 0.12], [0.2, 0.95, 0.03], [-0.5, -0.6, 0.7]];
      const input = new Float32Array(points.length * 4);
      points.forEach((p, i) => input.set([p[0], p[1], p[2], 0], i * 4));
      const kernel = `@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let p = kin[id.x];
  kout[id.x] = vec4f(aoPosition(kmat, p.xy, p.z), 0.0);
}`;
      const near = (a, b, eps) => Math.abs(a - b) <= eps;
      const o = await runKernel(ctx, kernel, { input, matrix: invertMat4(ortho), outCount: points.length });
      points.forEach(([nx, ny, z], i) => {
        const expected = [0, 1, 2].map((k) => side[k] * nx * hw + upv[k] * ny * hh + fwd[k] * (d0 + (1 - z) * range));
        const got = Array.from(o.subarray(i * 4, i * 4 + 3));
        ctx.assert(expected.every((v, k) => near(got[k], v, 3e-4 * (1 + Math.abs(v)))), `orthographic position ${i}: ${got}, the near-plane point plus the depth along the view direction is ${expected}`);
      });
      const p = await runKernel(ctx, kernel, { input, matrix: invertMat4(persp), outCount: points.length });
      const t = Math.tan(cam.fovY / 2);
      points.forEach(([nx, ny, z], i) => {
        const along = [0, 1, 2].map((k) => cam.forward[k] + cam.right[k] * nx * t * aspect + cam.up[k] * ny * t);
        const expected = along.map((v) => v * (cam.near / z)); // the view depth is near / depth; the ray is `along` per unit of it
        const got = Array.from(p.subarray(i * 4, i * 4 + 3));
        ctx.assert(expected.every((v, k) => near(got[k], v, 3e-4 * (1 + Math.abs(v)))), `perspective position ${i}: ${got}, the ray through the pixel at that depth is ${expected}`);
      });
      // 2. the chain on a floor and a wall seen through each matrix
      const width = 128; const height = 96;
      for (const [name, matrix] of [['perspective', perspectiveMatrix([0, -0.3, -1], width / height)], ['orthographic', orthoMatrix([0, -0.5, -1], { hw: 6, hh: 4.5, d0: 1, range: 60 })]]) {
        const depths = planeDepths(matrix, width, height);
        const r = await runChain(ctx, { matrix, depths, width, height, look: lookOf({ aoRadius: 1 }) }); // 1 m: the far points below are placed out of that radius (the default is 3 m)
        ctx.assert(r.ao.every((v) => v >= 0 && v <= 1), `${name}: every texel of the occlusion is a number in 0..1`);
        // texels on the floor and the wall that are far from the corner must be open, the ones close to it dark
        const floorNear = texelOf(matrix, [0, -1.6, -3.7], width, height);
        const wallNear = texelOf(matrix, [0, -1.3, -4], width, height);
        const floorFar = texelOf(matrix, [0, -1.6, -2.2], width, height); // 1.8 m from the wall: out of the kernel's radius and of the blur's reach (6 pixels, 1.3 m of floor here)
        const wallFar = texelOf(matrix, [0, 0.2, -4], width, height);
        for (const [what, [x, y]] of [['floorNear', floorNear], ['wallNear', wallNear], ['floorFar', floorFar], ['wallFar', wallFar]]) {
          ctx.assert(x > 0 && y > 0 && x < r.hw - 1 && y < r.hh - 1 && depths[(2 * y) * width + 2 * x] !== SKY, `${name}: the point ${what} is in the picture, on a surface (texel ${x},${y})`);
        }
        const v = ([x, y]) => r.ao[y * r.hw + x];
        ctx.assert(v(floorNear) < 0.9, `${name}: the floor 0.3 m from the wall is darkened: ${v(floorNear)}`);
        ctx.assert(v(wallNear) < 0.9, `${name}: the wall 0.3 m above the floor is darkened: ${v(wallNear)}`);
        ctx.assert(v(floorFar) >= 1 - 1 / 255, `${name}: the open floor stays open: ${v(floorFar)}`);
        ctx.assert(v(wallFar) >= 1 - 1 / 255, `${name}: the wall high above the floor stays open: ${v(wallFar)}`);
      }
    },
  },
  {
    name: 'ao: when the camera stops, the frame that drew without the chain is followed by exactly one frame that draws it',
    break: 'ao-never-refines',
    rule: async (ctx) => {
      const env = await loopEnv(ctx);
      try {
        const cam = env.frame.camera;
        // the camera moves in three ticks: the chain is deferred in each (the 'still' policy)
        for (let i = 0; i < 3; i++) {
          cam.setLookFrom([0.1 * (i + 1), 2.2, 6.5], unit([0, -0.22, -1]), [0, 1, 0]);
          env.frame.invalidate();
          tick(env.sched, env.clock);
        }
        ctx.eq(env.frames.join(), 'false,false,false', 'the frames drawn while the camera moved made no chain');
        ctx.assert(env.sched.pending !== null, 'the loop is still asked for a frame: the last one owes the chain');
        const n = drain(env.sched, env.clock);
        ctx.eq(env.frames.join(), 'false,false,false,true', `after the camera stopped exactly one frame drew the chain (${n} ticks)`);
        ctx.eq(env.hook().debug().owed, false, 'and nothing is owed afterwards');
      } finally { env.done(); }
    },
  },
  {
    name: 'ao: after the frame that draws the chain once the camera stood still, the loop is idle (and a later change draws one frame, with the chain)',
    break: 'ao-refine-spins',
    rule: async (ctx) => {
      const env = await loopEnv(ctx);
      try {
        const cam = env.frame.camera;
        cam.setLookFrom([0.3, 2.2, 6.5], unit([0, -0.22, -1]), [0, 1, 0]);
        env.frame.invalidate();
        const n = drain(env.sched, env.clock, 30);
        ctx.assert(env.sched.pending === null, `the loop is idle (it ran ${n} ticks)`);
        ctx.eq(env.frames.join(), 'false,true', 'one frame without the chain for the move, one with it');
        // a change that is not a camera move draws once, with the chain
        env.frame.invalidate();
        drain(env.sched, env.clock, 30);
        ctx.eq(env.frames.join(), 'false,true,true', 'an invalidate with the camera still draws one frame, with the chain');
        ctx.assert(env.sched.pending === null, 'and the loop is idle again');
      } finally { env.done(); }
    },
  },
  {
    name: 'ao: the sky guard: a depth that is NaN, infinite, negative or tiny is stored as the sky, and the sky (and the geometry beside it) has an occlusion of exactly 1 and none of it is NaN',
    break: 'ao-sky-nan',
    rule: async (ctx) => {
      // 1. the function that stores the depth, run over bit patterns
      const bits = [0x7fc00000, 0x7f800000, 0xff800000, 0xbf800000, 0x00000000, 0x80000000, 0x00000001, 0x2f800000, 0x30800000, 0x3f000000, 0x3f800000];
      const words = new Uint32Array(bits.length * 4);
      bits.forEach((b, i) => { words[i * 4] = b; });
      const input = new Float32Array(words.buffer);
      const kernel = `@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  kout[id.x] = vec4f(aoStored(kin[id.x].x), kmat[0][0], 0.0, 0.0);
}`;
      const got = await runKernel(ctx, kernel, { input, outCount: bits.length });
      const expected = [0, 0, 0, 0, 0, 0, 0, 0, 2 ** -30, 0.5, 1];
      bits.forEach((b, i) => ctx.assert(Object.is(got[i * 4], expected[i]), `the depth with the bits ${b.toString(16)} is stored as ${got[i * 4]}, expected ${expected[i]}`));
      // 2. the chain on a wall that ends: the sky above it is 1
      const width = 128; const height = 96;
      const matrix = perspectiveMatrix([0, 0.05, -1], width / height);
      const depths = planeDepths(matrix, width, height, { wallHeight: 2.6 });
      let sky = 0;
      for (const d of depths) if (d === SKY) sky++;
      ctx.assert(sky > width * height / 8, `the scene has sky in it (${sky} pixels)`);
      const r = await runChain(ctx, { matrix, depths, width, height });
      ctx.assert(r.ao.every((v) => Number.isFinite(v) && v >= 0 && v <= 1), 'every texel of the occlusion is a finite number in 0..1');
      let skyTexels = 0;
      for (let j = 0; j < r.hh; j++) for (let i = 0; i < r.hw; i++) if (depths[(2 * j) * width + 2 * i] === SKY) { skyTexels++; ctx.eq(r.ao[j * r.hw + i], 1, `the sky texel ${i},${j} is unoccluded`); }
      ctx.assert(skyTexels > 100, `${skyTexels} sky texels were judged`);
    },
  },
  {
    name: 'ao: "auto" draws the chain in every frame until a Lit frame costs over 8 ms (median of the last 5), then only when the camera stands still, and goes back below 6 ms; "always" and "still" ignore the cost',
    break: 'ao-weak-no-hysteresis',
    rule: async (ctx) => {
      const feed = (p, ms, n = 5) => { for (let i = 0; i < n; i++) p.sample(ms); };
      const p = new AoPolicy();
      ctx.eq(JSON.stringify(p.decide('auto', true)), '{"draw":true,"owed":false}', 'a policy that has seen nothing draws while the camera moves');
      feed(p, AO_WEAK_MS - 1);
      ctx.eq(p.weak, false, '7 ms is not weak');
      feed(p, AO_WEAK_MS + 1);
      ctx.eq(p.weak, true, '9 ms is weak');
      ctx.eq(JSON.stringify(p.decide('auto', true)), '{"draw":false,"owed":true}', 'weak and moving: no chain, and it is owed');
      ctx.eq(JSON.stringify(p.decide('auto', false)), '{"draw":true,"owed":false}', 'weak and still: the chain, nothing owed');
      feed(p, AO_WEAK_MS - 1);
      ctx.eq(p.weak, true, '7 ms, between the limits, does not make the policy strong again (the hysteresis)');
      feed(p, AO_STRONG_MS - 1);
      ctx.eq(p.weak, false, '5 ms is strong again');
      ctx.eq(JSON.stringify(p.decide('auto', true)), '{"draw":true,"owed":false}', 'strong: always');
      // one slow frame in five does not flip it (a median)
      p.sample(40);
      feed(p, 4, 4);
      ctx.eq(p.weak, false, 'a single slow frame among fast ones is not weak');
      // 'always' and 'still'
      feed(p, 30);
      ctx.eq(JSON.stringify(p.decide('always', true)), '{"draw":true,"owed":false}', '"always" draws even when weak and moving');
      const q = new AoPolicy();
      ctx.eq(JSON.stringify(q.decide('still', true)), '{"draw":false,"owed":true}', '"still" defers while moving, whatever the cost');
      ctx.eq(JSON.stringify(q.decide('still', false)), '{"draw":true,"owed":false}', '"still" draws when the camera stands still');
      ctx.eq(JSON.stringify(q.decide('nonsense', true)), '{"draw":true,"owed":false}', 'a policy it does not know is "auto"');
      // the cost of a frame is the timed passes but the chain's own
      ctx.eq(litFrameMs({ draw: 2, draw2: 1.5, composite: 0.5, cull: null, 'ao kernel': 9, 'ao blur': 3, 'ao depth': 4 }), 3.5, 'the chain\'s passes are not part of the frame it is judged by');
    },
  },
  {
    name: 'ao: the radius and the strength are the look\'s: strength 0 draws the picture without the occlusion, 2 darkens more than 1, and a radius of 0.2 m darkens less of the wall than 2 m',
    break: 'ao-look-ignored',
    rule: async (ctx) => {
      const env = await makeEnv(ctx);
      try {
        await setUp(ctx, env, cornerFile());
        const w = env.target.width;
        const h = env.target.height;
        const cam = env.frame.camera;
        const wallPx = pixelOf(cam, [0, 0.3, -5], w, h);
        const highPx = pixelOf(cam, [0, 1.2, -5], w, h); // 1.2 m above the floor, on the wall
        env.frame.setToggles({ ao: false });
        const off = await shot(env);
        env.frame.setToggles({ ao: true });
        env.frame.setLook({ aoStrength: 0 });
        const none = await shot(env);
        ctx.assert(maxDiff(none, off, w).max <= 1, `strength 0 is the picture without the occlusion (differs by ${maxDiff(none, off, w).max})`);
        env.frame.setLook({ aoStrength: 1 });
        const one = await shot(env);
        env.frame.setLook({ aoStrength: 2 });
        const two = await shot(env);
        ctx.assert(sum3(at(two, w, wallPx)) < sum3(at(one, w, wallPx)) - 3, `strength 2 darkens the wall more than 1: ${sum3(at(two, w, wallPx))} against ${sum3(at(one, w, wallPx))}`);
        env.frame.setLook({ aoStrength: 1, aoRadius: 0.2 });
        const small = await shot(env);
        env.frame.setLook({ aoRadius: 2 });
        const large = await shot(env);
        ctx.assert(sum3(at(large, w, highPx)) < sum3(at(small, w, highPx)) - 3, `a radius of 2 m darkens the wall 1.2 m above the corner, one of 0.2 m does not: ${sum3(at(large, w, highPx))} against ${sum3(at(small, w, highPx))}`);
        ctx.assert(sum3(at(small, w, highPx)) >= sum3(at(off, w, highPx)) - 1, 'the small radius leaves the wall 1.2 m above the corner as it was');
      } finally { env.done(); }
    },
  },

  {
    name: 'ao: the weak-GPU measure is the Lit frame without the chain and without the composite that reads it: a GPU at 5.7 ms that AO makes 3 ms dearer never flips, one at 12 ms is weak, a repeated reading counts once, and a weak GPU is judged by frames that drew no chain',
    break: 'ao-weak-counts-own-cost',
    rule: async (ctx) => {
      // the GPU: `draw` ms of Lit frame; the chain adds 2.3 ms of passes and 2.5 ms to the composite; the timings of a frame arrive two frames late
      const timings = (log, n, draw) => {
        const was = log[n - 2];
        if (was === undefined) return {};
        const jitter = 0.001 * n; // (a new reading every frame)
        return { cull: 0.2, draw: draw + jitter, composite: 0.5 + (was ? 2.5 : 0), 'ao depth': was ? 0.8 : null, 'ao kernel': was ? 1 : null, 'ao blur': was ? 0.7 : null };
      };
      // 1. 5.2 + 0.2 + 0.5 = 5.9 ms without AO, 8.4 ms with the composite as it is with AO: the chain is drawn in every frame, whatever the composite costs
      let rig = await policyRig(ctx);
      try {
        const log = [];
        for (let n = 0; n < 60; n++) {
          rig.state.camera++;
          log.push(rig.step(timings(log, n, 5.2)).drawn);
        }
        const changes = log.filter((v, i) => i > 0 && v !== log[i - 1]).length;
        ctx.assert(changes === 0, `a GPU whose Lit frame is 5.9 ms without AO and 8.4 ms with it draws the chain in every frame it moves, not on and off (${changes} changes of the 60 frames: ${log.map(Number).join('')})`);
        ctx.eq(rig.ao.debug().weak, false, 'and is not weak');
      } finally { rig.done(); }
      // 2. a GPU at 12 ms is weak, and draws no chain while it moves; when its frames get fast it is strong again (they did not draw the chain: they are the ones sampled)
      rig = await policyRig(ctx);
      try {
        const log = [];
        for (let n = 0; n < 40; n++) {
          rig.state.camera++;
          log.push(rig.step(timings(log, n, n < 24 ? 12 : 4)).drawn);
        }
        ctx.assert(log.slice(10, 24).every((v) => !v), `a GPU at 12 ms draws no chain while the view moves (${log.map(Number).join('')})`);
        ctx.assert(log.slice(36).every((v) => v), `and draws it again when its frames take 4 ms (${log.map(Number).join('')})`);
      } finally { rig.done(); }
      // 3. one reading, shown again in every frame (the ring keeps a value until a newer frame replaces it), is one sample
      rig = await policyRig(ctx);
      try {
        const stale = { cull: 0.2, draw: 9, composite: 0.5, 'ao depth': null, 'ao kernel': null, 'ao blur': null };
        for (let n = 0; n < 12; n++) rig.step(stale);
        ctx.eq(rig.ao.debug().policy.samples.length, 1, 'a reading that did not change is sampled once, not once per frame');
        ctx.eq(rig.ao.debug().weak, false, 'so nine ms, once, is no median of five');
      } finally { rig.done(); }
    },
  },
  {
    name: 'ao: with no timestamp queries the frame interval makes a GPU weak and it stays weak while the view moves (its frames get faster without the chain), until a mode switch starts afresh',
    break: 'ao-fallback-toggles',
    rule: async (ctx) => {
      const clock = { t: 5000 };
      const rig = await policyRig(ctx, { now: () => clock.t });
      try {
        const log = [];
        const move = (ms, n) => { for (let i = 0; i < n; i++) { clock.t += ms; rig.state.camera++; log.push(rig.step(null).drawn); } };
        move(16.7, 10);
        ctx.assert(log.every(Boolean) && !rig.ao.debug().weak, '60 Hz, with the chain: strong, the chain in every frame');
        move(28, 8);
        ctx.eq(rig.ao.debug().weak, true, '28 ms between frames with the chain: weak');
        ctx.eq(log[log.length - 1], false, 'and the chain is not drawn while the view moves');
        const n0 = log.length;
        move(16.7, 14); // the frames are fast now: they have no chain
        ctx.assert(log.slice(n0).every((v) => !v) && rig.ao.debug().weak, `the faster frames without the chain do not make the GPU strong again (${log.slice(n0).map(Number).join('')})`);
        // a pause is no frame time, and a frame at rest samples nothing
        clock.t += 3000; rig.state.camera++; rig.step(null);
        ctx.eq(rig.ao.debug().weak, true, 'a pause leaves it weak');
        // a mode switch: the frame says so with its 'mode' event, and the policy starts afresh
        rig.emit('mode');
        ctx.eq(rig.ao.debug().weak, false, 'a mode switch makes it strong again');
      } finally { rig.done(); }
    },
  },

  {
    name: 'ao: a plate 2 m in front of a dark corner keeps its own light within 1/255: the blur and the lookup weigh a neighbour by its distance from the pixel\'s plane, so the corner does not leak onto it',
    break: 'ao-blur-ignores-depth',
    rule: async (ctx) => {
      // the sky is the one light (no sun), the radius 1 m, the strength 8: the plate (1.1 m above the floor, 2 m from the wall) has an occlusion of exactly 1, and its bottom
      // edge touches, on the screen, a band of the wall within 0.7 m of the corner, which is dark
      const terms = TERMS.brdf | TERMS.skyAmbient | TERMS.ao;
      const env = await makeEnv(ctx, { width: 320, height: 240 });
      try {
        await setUp(ctx, env, plateFile(), { eye: [0, 2.2, 1], look: lookOf({ sunLux: 0, skyLux: 20000, ev100: 13, terms, aoRadius: 1, aoStrength: 8 }) });
        const w = env.target.width;
        const h = env.target.height;
        const cam = env.frame.camera;
        const on = await shot(env);
        env.frame.setToggles({ ao: false });
        const off = await shot(env);
        const [x0, edge] = pixelOf(cam, [-1.4, 1.1, -3], w, h); // the plate's bottom left, 0.1 m in from its sides
        const [x1] = pixelOf(cam, [1.4, 1.1, -3], w, h);
        const y1 = edge - 1; // (the row of the edge itself is part plate, part wall)
        ctx.assert(x1 - x0 > 60 && y1 > 60, `the plate is on the screen (${x0}..${x1}, 0..${y1})`);
        let worst = 0;
        let where = [0, 0];
        for (let y = 0; y < y1; y++) {
          for (let x = x0; x <= x1; x++) {
            for (let c = 0; c < 3; c++) {
              const d = Math.abs(on[(y * w + x) * 4 + c] - off[(y * w + x) * 4 + c]);
              if (d > worst) { worst = d; where = [x, y]; }
            }
          }
        }
        ctx.assert(worst <= 1, `the plate differs by up to ${worst} levels from its picture without the occlusion, at ${where} (at most 1)`);
        // and the corner behind it is dark: the scene has something to leak
        const wall = pixelOf(cam, [0, 0.3, -5], w, h);
        ctx.assert(sum3(at(on, w, wall)) < 0.8 * sum3(at(off, w, wall)), `the wall 0.3 m above the corner is darker with the occlusion: ${sum3(at(on, w, wall))} against ${sum3(at(off, w, wall))}`);
      } finally { env.done(); }
    },
  },
  {
    name: 'ao: at the default radius of 3 m a plate 2 m in front of a wall (not touching it) leaves the wall within 2 levels of its value without the occlusion: a tap that is much nearer to the camera than the centre fades out',
    break: 'ao-no-thickness',
    rule: async (ctx) => {
      // the sky is the one light, the strength 8; the wall beside the plate (x = +-2, 3 m up, out of the floor's reach) has the plate's edge 2.06 m in front of it, inside the radius
      const terms = TERMS.brdf | TERMS.skyAmbient | TERMS.ao;
      const env = await makeEnv(ctx, { width: 320, height: 240 });
      try {
        await setUp(ctx, env, plateFile(), { eye: [0, 2.2, 1], look: lookOf({ sunLux: 0, skyLux: 20000, ev100: 13, terms, aoRadius: 3, aoStrength: 8, bounce: 0 }) });
        const w = env.target.width;
        const h = env.target.height;
        const cam = env.frame.camera;
        const on = await shot(env);
        env.frame.setToggles({ ao: false });
        const off = await shot(env);
        let worst = 0;
        let where = [0, 0];
        for (const x of [-2.2, -2, 2, 2.2]) {
          const [px, py] = pixelOf(cam, [x, 3, -5], w, h);
          ctx.assert(px > 4 && px < w - 5 && py > 4 && py < h - 5, `the wall point (${x}, 3, -5) is on the screen at ${px},${py}`);
          for (let dy = -2; dy <= 2; dy++) {
            for (let dx = -2; dx <= 2; dx++) {
              for (let c = 0; c < 3; c++) {
                const i = ((py + dy) * w + px + dx) * 4 + c;
                if (off[i] - on[i] > worst) { worst = off[i] - on[i]; where = [px + dx, py + dy]; }
              }
            }
          }
        }
        ctx.assert(worst <= 2, `the wall beside the plate is darker by up to ${worst} levels with the occlusion than without, at ${where} (at most 2)`);
        // and the occlusion is there: the corner at the foot of the wall is dark
        const wall = pixelOf(cam, [0, 0.3, -5], w, h);
        ctx.assert(sum3(at(on, w, wall)) < 0.8 * sum3(at(off, w, wall)), `the wall 0.3 m above the corner is darker with the occlusion: ${sum3(at(on, w, wall))} against ${sum3(at(off, w, wall))}`);
      } finally { env.done(); }
    },
  },
  {
    name: 'ao: a look or sun change counts as the view moving: on a weak GPU the chain is not drawn in every frame of a drag, and the release draws it once',
    break: 'ao-look-drag-draws-chain',
    rule: async (ctx) => {
      const env = await loopEnv(ctx); // the 'still' policy: the chain only when nothing moves
      try {
        for (const [what, patch] of [['look', (i) => ({ aoRadius: 1 + 0.1 * (i + 1) })], ['sun', (i) => ({ sunLux: 90000 - 5000 * (i + 1) })]]) {
          env.frames.length = 0;
          for (let i = 0; i < 3; i++) {
            env.frame.setLook(patch(i));
            tick(env.sched, env.clock);
          }
          ctx.eq(env.frames.join(), 'false,false,false', `the frames of a ${what} drag made no chain`);
          ctx.assert(env.sched.pending !== null, `the loop is asked for the frame that pays the chain after the ${what} drag`);
          drain(env.sched, env.clock);
          ctx.eq(env.frames.join(), 'false,false,false,true', `the release of the ${what} drag drew the chain once`);
          ctx.assert(env.sched.pending === null, `and the loop is idle after the ${what} drag`);
        }
      } finally { env.done(); }
    },
  },
  {
    name: 'ao: a resize makes the chain and the composite group again at the new size of the HDR target, and the picture after it has the occlusion',
    break: 'ao-resize-stale',
    rule: async (ctx) => {
      let hook = null;
      const env = await makeEnv(ctx, { width: 160, height: 120, hooks: { ao: () => (hook = createAo()) } });
      let second = null;
      try {
        await setUp(ctx, env, cornerFile());
        const before = hook.debug().textures;
        ctx.eq(`${before.hw}x${before.hh}`, '80x60', 'the chain is at half of the 160 x 120 picture');
        await shot(env);
        second = createTextureTarget(env.device, 240, 180);
        env.frame.setTarget(second);
        for (let i = 0; i < 3; i++) env.frame.renderFrame();
        await env.device.queue.onSubmittedWorkDone();
        const pic = await readPixels(env.device, second.texture, 240, 180);
        const after = hook.debug().textures;
        ctx.eq(`${after.hw}x${after.hh}`, '120x90', 'a resize to 240 x 180 makes the chain again, at half of it');
        ctx.assert(after.full.width === 240 && after.full.height === 180, `and the depth copy is at the size of the picture (${after.full.width} x ${after.full.height})`);
        const cam = env.frame.camera;
        const wall = pixelOf(cam, [0, 0.3, -5], 240, 180);
        const open = pixelOf(cam, [0, 0, 1.5], 240, 180);
        env.frame.setToggles({ ao: false });
        for (let i = 0; i < 2; i++) env.frame.renderFrame();
        await env.device.queue.onSubmittedWorkDone();
        const off = await readPixels(env.device, second.texture, 240, 180);
        ctx.assert(sum3(at(pic, 240, wall)) < 0.97 * sum3(at(off, 240, wall)), `the wall near the corner is darker with the occlusion at the new size: ${sum3(at(pic, 240, wall))} against ${sum3(at(off, 240, wall))}`);
        ctx.assert(sum3(at(pic, 240, open)) >= sum3(at(off, 240, open)) - 3, `the open floor is not darker: ${at(pic, 240, open)} against ${at(off, 240, open)} at ${open}`);
      } finally { env.done(); if (second) second.destroy(); }
    },
  },
  {
    name: 'ao: the cost of a Lit frame is read from the timestamps of a real frame: the chain\'s passes and the composite are named as the policy expects, the policy takes a sample from them, and a frame without the chain is told apart',
    break: 'ao-frame-cost-inverted',
    rule: async (ctx) => {
      const gpu = await requestGpu();
      try {
        ctx.assert(gpu.timestamps, 'this adapter has no timestamp-query: the policy cannot be tested here');
        const ring = new TimestampRing(gpu.device, ['cull', 'draw', 'pyramid0', 'pyramid', 'cull2', 'draw2']);
        let hook = null;
        const env = await makeEnv(ctx, { width: 2560, height: 1440, device: gpu.device, hooks: { ao: () => (hook = createAo()) }, extra: { timing: ring } });
        try {
          await setUp(ctx, env, cornerFile(), { look: lookOf({ aoPolicy: 'always' }) });
          const settle = async () => {
            for (let i = 0; i < 5; i++) {
              env.frame.renderFrame();
              await gpu.device.queue.onSubmittedWorkDone();
              for (let k = 0; k < 400 && ring.busy.some(Boolean); k++) await wait(5);
            }
          };
          let latest = {};
          let expected = 0;
          let chain = 0;
          // (the timestamps are rounded, to 0.065 ms here: a pass of a small picture reads 0, so a frame is read until the frame and the chain both have a time, and not the same)
          for (let round = 0; round < 30 && !(expected > 0 && chain > 0 && chain !== expected); round++) {
            await settle();
            latest = { ...ring.latest };
            expected = 0;
            chain = 0;
            for (const [name, ms] of Object.entries(latest)) {
              if (typeof ms !== 'number') continue;
              if (name.startsWith('ao ')) chain += ms;
              else if (name !== 'composite') expected += ms;
            }
          }
          ctx.assert(expected > 0 && chain > 0 && chain !== expected, `the frame's passes (${expected} ms) and the chain's (${chain} ms) have times of their own: ${JSON.stringify(latest)}`);
          for (const name of ['composite', 'ao depth', 'ao kernel', 'ao blur']) ctx.assert(typeof latest[name] === 'number', `the frame times "${name}": ${latest[name]}`);
          ctx.assert(expected > 0, `the frame has timed passes besides the chain and the composite: ${JSON.stringify(latest)}`);
          ctx.eq(litFrameMs(latest), expected, 'litFrameMs is the sum of the timed passes but those of the chain and the composite');
          ctx.eq(litFrameDrewChain(latest), true, 'a frame with the chain is told so');
          env.frame.renderFrame(); // the hook reads `latest` at the start of this frame
          ctx.assert(hook.debug().policy.samples.includes(expected), `the policy sampled the Lit frame time ${expected} (its samples: ${hook.debug().policy.samples.join(', ')})`);
          env.frame.setToggles({ ao: false });
          await settle();
          ctx.eq(litFrameDrewChain({ ...ring.latest }), false, 'a frame without the chain is told apart');
        } finally { env.done(); ring.dispose(); }
      } finally { gpu.device.destroy(); }
    },
  },
];
