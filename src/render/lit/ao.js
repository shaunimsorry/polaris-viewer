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

// Ambient occlusion of the Lit renderer (job J6; view modes design, sections 3.5, 8.3, 11 and 12): a horizon-based kernel at half size over a resolved copy of
// the depth, a depth-aware blur, and a depth-aware upsample in the composite. This file, `ao.wgsl`, `aoblur.wgsl` and `aoread.wgsl` are the whole of it. What
// `render/lit/index.js` calls:
//
//   init(ctx)         at the start of Lit's `init`, before its first await: makes the pipelines and listens to the frame's 'mode' event (a mode switch starts the policy afresh)
//   needsDepth()      from Lit's `keepDepth()`: true while the occlusion may be drawn (the toggle and the term are on, no wire overlay), so the frame keeps the depth
//   encode(f, hdr)    from Lit's `finish(f)`, between the resolve and the composite: this frame's uniform, then, when the policy says so, the chain
//   layoutEntries()   the composite's group 0, binding 1 and up: the uniform, the full-size depth, the half-size (occlusion, depth), a non-filtering sampler (`aoread.wgsl`)
//   resources(f)      the entries for them (stable objects: the composite's bind group is made again only when the textures were)
//   progress()        0.5 while a frame owes its occlusion (the view moved and the policy defers it), else 1: the frame then draws once more
//   resize(w, h)      the textures of the chain (the depth copy at the size of the HDR target, the rest at half of it)
//   dispose()
//
// The chain (pass by pass, timed as `ao depth`, `ao kernel`, `ao blur`): the 4-sample depth of the main pass is read ONCE, sample 0, into `aoFull`
// (r32float, the size of the picture): the 4-sample depth is slow to read (section 11: 18 to 47 ms on the AMD where a resolved copy costs 2.3), so nothing else
// reads it. `aoHalf` (r32float, half size) takes every second pixel of `aoFull`. The kernel (ao.wgsl) makes the occlusion of each half-size texel into an
// rg32float texture (occlusion, depth: one fetch per tap of what follows); two blur passes (aoblur.wgsl) smooth it; the composite reads it back through `aoAt`
// (aoread.wgsl), which also guards the sky. Every texture is sized from the HDR target of the frame (`encode`'s `hdr`), nothing else.
//
// The policy (owner decision D3, `look.aoPolicy`), the exact rule, in `AoPolicy` and `encode`:
//   moving    this frame's camera revision, or its look or sun revision, differs from the one of the last Lit frame (a Look-panel or sun drag counts: it redraws
//             the whole picture as much as a camera move does);
//   'always'  the chain runs in every frame;
//   'still'   it runs in a frame that is not moving, and in no other;
//   'auto'    (the default) as 'always' on a GPU that is not weak and as 'still' on a weak one.
// Weak: the GPU is weak when the median of the last 5 samples of the cost of a Lit frame is over the limit, and strong again when it is under the lower limit
// (between the two it stays as it was, so a frame time at the limit does not flip the policy every few frames). A sample is
//   with timestamp queries   the GPU time of every timed pass of one frame except the chain's (`ao ...`) and the `composite` (which reads the occlusion and pays for
//                            it: it is AO's cost, not the frame's), limits `AO_WEAK_MS` = 8 ms and `AO_STRONG_MS` = 6 ms. A `latest` that has not changed since the
//                            last sample is not sampled again. While weak, only a frame that did not draw the chain (its `ao kernel` time is null) is sampled.
//   without                  the time between two frames that were both drawn while moving, limits `AO_WEAK_INTERVAL_MS` = 22 ms and `AO_STRONG_INTERVAL_MS` = 18 ms
//                            (the interval holds the chain when it was drawn). Once weak, the GPU stays weak until a reload or a mode switch: a weak GPU draws
//                            no chain while moving, and the faster frames that follow say nothing about the GPU with the chain.
// A frame that defers the chain draws without it (the composite answers 1) and owes it: `progress()` is 0.5, so the frame loop draws exactly one more frame,
// and that one, nothing having moved, draws the chain and pays the debt; the loop then idles. A frame the policy does not defer, or one with the occlusion
// switched off, owes nothing.

import { section } from '../../core/shadertext.js';
import { isBroken } from '../../core/testhooks.js';
import { TERMS, fullLook, termsOf } from '../../core/look.js';
import { invertMat4 } from './index.js'; // (a cycle with index.js, which makes the hook: used only when a frame is drawn, long after both are loaded)

/** The bytes of the chain's uniform (`AoParams` in aoread.wgsl). */
export const AO_UNIFORM_BYTES = 112;

/** The formats of the chain's textures: the depth copies, and the occlusion with the depth of its texel. */
export const AO_DEPTH_FORMAT = 'r32float';
export const AO_OCCLUSION_FORMAT = 'rg32float'; // (occlusion, depth)

/** A GPU is weak above `AO_WEAK_MS` ms of Lit frame (median of the last `AO_SAMPLES`) and strong again below `AO_STRONG_MS`; without timestamps the same with the frame interval. */
export const AO_WEAK_MS = 8;
export const AO_STRONG_MS = 6;
export const AO_WEAK_INTERVAL_MS = 22;
export const AO_STRONG_INTERVAL_MS = 18;
export const AO_SAMPLES = 5;
/** A gap between two frames of this many ms is a pause, not a frame time. */
const AO_PAUSE_MS = 250;

/** Text with `from` replaced by `to`; a planted break must change the text, so a `from` that is not there is an error. */
function patch(text, from, to) {
  if (!text.includes(from)) throw new Error(`planted break cannot find "${from}" in the shader text`);
  return text.split(from).join(to);
}

/**
 * The texts of the chain's three modules (and of the composite's lookup), with the planted breaks of the shaders applied, so that a test that compiles them meets them.
 * @param {{ ao: string, aoblur: string, aoread: string }} shaders the WGSL texts (`loadShaders`)
 * @param {{ msaa?: number }} [options] `msaa`: the sample count of the frame's depth (1: the depth copy reads a texture that is not multisampled)
 * @returns {{ common: string, kernel: string, blur: string, read: string }} `common` is what the kernel and the blur start with, `read` the whole lookup file (the composite's)
 */
export function aoTexts(shaders, { msaa = 4 } = {}) {
  let source = shaders.aoread;
  if (isBroken('ao-assumes-perspective')) source = patch(source, 'return h.xyz / h.w;', 'let a = m * vec4f(ndc, 1.0, 1.0);\n  return normalize(a.xyz / a.w) * length(h.xyz / h.w);'); // planted break: a position is the ray from the eye through the pixel, as far as the distance says: right for a perspective view, wrong for parallel rays
  if (isBroken('ao-blur-ignores-depth')) source = patch(source, 'return 1.0 / (AO_GAP_EPS + gap * gap);', 'return 1.0;'); // planted break: every neighbour has the same weight, whatever its distance from the plane: the blur and the lookup cross edges
  const common = section(source, 'common');
  let kernel = shaders.ao;
  if (msaa <= 1) kernel = patch(kernel, 'texture_depth_multisampled_2d', 'texture_depth_2d');
  if (isBroken('ao-normal-flipped')) kernel = patch(kernel, 'let nv = cross(down, right);', 'let nv = cross(right, down);'); // planted break: the normal points away from the viewer
  if (isBroken('ao-self-occlusion-bias')) kernel = patch(kernel, 'dot(n, h) * inverseSqrt(dist2) - AO_BIAS', 'dot(n, h) * inverseSqrt(dist2) + AO_BIAS'); // planted break: the bias is added, so every tap of a flat surface is above the horizon
  if (isBroken('ao-no-thickness')) kernel = patch(kernel, 'let thick = clamp((AO_THICK_END * radius - nearer) / ((AO_THICK_END - AO_THICK_START) * radius), 0.0, 1.0);', 'let thick = 1.0;'); // planted break: the depth-thickness fade is off, a plate in front of a wall counts in full
  if (isBroken('ao-sky-nan')) kernel = patch(kernel, 'return select(d, 0.0, b < 0x30800000u || b >= 0x7f800000u);', 'return d;'); // planted break: a depth that is NaN (what the AMD gave for the sky) is not turned into the sky
  let read = source;
  if (isBroken('ao-applied-to-sun')) read = patch(read, 'return pow(max(sum / weights, 1e-4), aop.look.y);', 'let share = textureLoad(hdr, pixel, 0).a;\n  let ao = pow(max(sum / weights, 1e-4), aop.look.y);\n  return select(ao, 1.0 - (1.0 - ao) / share, share > 0.001);'); // planted break: the occlusion cancels the composite's sky share, so it darkens the sun's light too
  return { common, kernel: `${common}\n${kernel}`, blur: `${common}\n${shaders.aoblur}`, read };
}

/** Is the occlusion wanted in this frame: the toggle is on, the look's term mask allows it, and the wire overlay (which has no sky share to darken) is not drawn. */
export function aoWanted(toggles, look) {
  const terms = termsOf(toggles, fullLook(look).terms);
  return (terms & TERMS.ao) !== 0 && (terms & TERMS.wire) === 0;
}

/**
 * Fill the chain's uniform (`AoParams`).
 * @param {object} look the frame's look (the radius and the strength)
 * @param {{ projection: (aspect: number) => Float32Array }} camera
 * @param {{ width: number, height: number }} size the picture
 * @param {boolean} draw whether this frame's occlusion is made (the composite reads it) or not (it answers 1)
 * @param {ArrayBuffer} [out]
 */
export function packAo(look, camera, size, draw, out = new ArrayBuffer(AO_UNIFORM_BYTES)) {
  const L = fullLook(look);
  const f32 = new Float32Array(out);
  const projection = camera.projection(size.width / size.height);
  f32.set(invertMat4(projection), 0);
  f32.set([size.width, size.height, Math.ceil(size.width / 2), Math.ceil(size.height / 2)], 16);
  // an orthographic projection has w = 1 in the last row: its depth is linear in the view direction, 1 / |row 2| metres from 1 to 0
  const range = projection[15] !== 0 ? 1 / Math.hypot(projection[2], projection[6], projection[10]) : 0;
  const look1 = isBroken('ao-look-ignored'); // planted break: the radius and the strength are the defaults, whatever the look says
  f32.set([look1 ? 1 : L.aoRadius, look1 ? 1 : L.aoStrength, 0, range], 20);
  f32.set([draw ? 1 : 0, 0, 0, 0], 24);
  return out;
}

const median = (v) => { const s = [...v].sort((a, b) => a - b); return s[s.length >> 1]; };

/** The cost of a Lit frame for the policy: the GPU time of every timed pass the last frame ran, but the chain's own (`ao ...`) and the composite, which pays for reading it. 0 when there is none yet. */
export function litFrameMs(latest) {
  let sum = 0;
  const own = isBroken('ao-weak-counts-own-cost'); // planted break: the composite (which AO makes dearer) is part of the frame's cost
  const inverted = isBroken('ao-frame-cost-inverted'); // planted break: the filter keeps the chain's passes and drops the frame's
  for (const [name, ms] of Object.entries(latest || {})) if ((name.startsWith('ao ') === inverted) && (own || inverted || name !== 'composite') && typeof ms === 'number' && Number.isFinite(ms)) sum += ms;
  return sum;
}

/** Did the frame that `latest` is the times of draw the chain? (A pass that a frame did not run reads `null`.) */
export function litFrameDrewChain(latest) {
  return Boolean(latest) && typeof latest['ao kernel'] === 'number';
}

/** The numbers of `latest` as one text: the same text twice is the same frame twice (the ring keeps a value until a newer frame replaces it). */
function litFrameKey(latest) {
  return Object.entries(latest || {}).map(([name, ms]) => `${name}=${typeof ms === 'number' ? ms : ''}`).join(',');
}

/** The policy of 'auto' and 'still': when the chain runs (see the top of this file). Pure state, no GPU. */
export class AoPolicy {
  constructor() {
    this.samples = [];
    this.weak = false;
  }

  /** Forget everything: a reload or a mode switch. */
  reset() {
    this.samples = [];
    this.weak = false;
  }

  /**
   * Take the cost of a frame: GPU ms of the Lit frame, or, with `interval`, the ms between two frames drawn while the view moved.
   * @param {number} ms
   * @param {{ interval?: boolean, chain?: boolean }} [options] `chain`: the frame drew the chain (with timestamps; a weak GPU is judged by frames that did not)
   */
  sample(ms, { interval = false, chain = false } = {}) {
    if (!(ms > 0) || ms > 1000) return;
    if (this.weak && interval && !isBroken('ao-fallback-toggles')) return; // planted break: the interval of a frame that drew no chain makes the GPU strong again, and the chain is drawn again, and it is weak again
    if (this.weak && chain && !isBroken('ao-weak-counts-own-cost')) return;
    this.samples.push(ms);
    if (this.samples.length > AO_SAMPLES) this.samples.shift();
    if (this.samples.length < AO_SAMPLES) return;
    const m = median(this.samples);
    const up = interval ? AO_WEAK_INTERVAL_MS : AO_WEAK_MS;
    const down = isBroken('ao-weak-no-hysteresis') ? up : interval ? AO_STRONG_INTERVAL_MS : AO_STRONG_MS; // planted break: one limit both ways
    if (m > up) this.weak = true;
    else if (m < down) this.weak = false;
  }

  /**
   * @param {string} policy 'auto', 'always' or 'still' (a name it does not know is 'auto')
   * @param {boolean} moving the camera, the look or the sun is not the one of the last frame
   * @returns {{ draw: boolean, owed: boolean }} whether this frame makes the chain, and whether it owes it (draws without, and wants one more frame)
   */
  decide(policy, moving) {
    const deferred = policy === 'still' || (policy !== 'always' && this.weak);
    const defer = deferred && moving;
    return { draw: !defer, owed: defer };
  }
}

/**
 * @param {{ now?: () => number }} [options] `now`: the clock of the frame-interval fallback (milliseconds)
 * @returns {{ init: Function, needsDepth: () => boolean, encode: Function, layoutEntries: () => object[], resources: (f: object) => object[], progress: () => number, resize: Function, dispose: Function, debug: () => object }}
 */
export function createAo({ now = () => performance.now() } = {}) {
  let ctx = null;
  let device = null;
  let pipelines = null; // { full, half, kernel, blurH, blurV }
  let uniform = null;
  let sampler = null; // non-filtering, for the lookup's gathers
  let size = null; // { width, height }: the HDR target the textures were last asked for
  let leaveMode = null; // stops listening to 'mode'
  let tex = null; // { width, height, full, half, a, b, fullView, halfView, aView, bView }
  let groups = null; // the bind groups of the chain, made for `groupsFor` (the depth view) and `tex`
  let groupsFor = null;
  const data = new ArrayBuffer(AO_UNIFORM_BYTES);
  const policy = new AoPolicy();
  let lastView = null; // the camera, look and sun revisions of the last frame
  let lastKey = null; // the timings that were sampled last (`litFrameKey`)
  let lastTime = null; // the clock at the last frame that was drawn while the view moved
  let owed = false;
  let drawn = false; // the chain was made in the last frame
  let frames = 0;

  const F = GPUShaderStage.FRAGMENT;
  const unfilterable = (binding) => ({ binding, visibility: F, texture: { sampleType: 'unfilterable-float' } });

  function ensure(width, height) {
    size = { width, height };
    if (isBroken('ao-resize-stale') && tex) return; // planted break: the textures are made once and kept for every size
    if (tex && tex.width === width && tex.height === height) return;
    destroyTextures();
    const hw = Math.max(1, Math.ceil(width / 2));
    const hh = Math.max(1, Math.ceil(height / 2));
    const usage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC; // (copy source: a test or a report reads the chain back)
    const make = (label, w, h, format) => device.createTexture({ label, size: [w, h], format, usage });
    const full = make('ao depth', width, height, AO_DEPTH_FORMAT);
    const half = make('ao depth half', hw, hh, AO_DEPTH_FORMAT);
    const a = make('ao occlusion', hw, hh, AO_OCCLUSION_FORMAT);
    const b = make('ao occlusion blur', hw, hh, AO_OCCLUSION_FORMAT);
    tex = { width, height, hw, hh, full, half, a, b, fullView: full.createView(), halfView: half.createView(), aView: a.createView(), bView: b.createView() };
    groups = null;
  }

  function destroyTextures() {
    if (!tex) return;
    for (const t of [tex.full, tex.half, tex.a, tex.b]) t.destroy();
    tex = null;
    groups = null;
  }

  function makeGroups(depthView) {
    const bind = (pipeline, label, entries) => device.createBindGroup({ label, layout: pipeline.getBindGroupLayout(0), entries });
    const u = { binding: 0, resource: { buffer: uniform } };
    groups = {
      full: bind(pipelines.full, 'ao depth copy', [{ binding: 1, resource: depthView }]),
      half: bind(pipelines.half, 'ao depth half', [u, { binding: 2, resource: tex.fullView }]),
      kernel: bind(pipelines.kernel, 'ao kernel', [u, { binding: 3, resource: tex.halfView }]),
      blurH: bind(pipelines.blurH, 'ao blur across', [u, { binding: 1, resource: tex.aView }]),
      blurV: bind(pipelines.blurV, 'ao blur down', [u, { binding: 1, resource: tex.bView }]),
    };
    groupsFor = depthView;
  }

  /** One full-screen triangle into `view`. */
  function pass(f, label, pipeline, group, view, timing) {
    const p = f.encoder.beginRenderPass({
      label,
      colorAttachments: [{ view, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
      ...(timing ? { timestampWrites: timing } : {}),
    });
    p.setPipeline(pipeline);
    p.setBindGroup(0, group);
    p.draw(3);
    p.end();
  }

  function chain(f) {
    if (!groups || groupsFor !== f.depthView) makeGroups(f.depthView);
    const times = (name, which) => (f.timing && f.timing.writes ? f.timing.writes(name, which) : undefined);
    pass(f, 'ao depth copy', pipelines.full, groups.full, tex.fullView, times('ao depth', 'begin'));
    pass(f, 'ao depth half', pipelines.half, groups.half, tex.halfView, times('ao depth', 'end'));
    pass(f, 'ao kernel', pipelines.kernel, groups.kernel, tex.aView, times('ao kernel', 'both'));
    pass(f, 'ao blur across', pipelines.blurH, groups.blurH, tex.bView, times('ao blur', 'begin'));
    pass(f, 'ao blur down', pipelines.blurV, groups.blurV, tex.aView, times('ao blur', 'end'));
  }

  return {
    async init(c) {
      ctx = c;
      device = c.device;
      const texts = aoTexts(c.shaders, { msaa: c.msaa });
      if (texts.read !== c.shaders.aoread) ctx.shaders = { ...c.shaders, aoread: texts.read }; // only a planted break changes the composite's text: Lit composes it from this context after its hooks' init
      const kernelModule = device.createShaderModule({ label: 'ao kernel', code: texts.kernel });
      const blurModule = device.createShaderModule({ label: 'ao blur', code: texts.blur });
      const make = (label, module, entryPoint, format, constants) => device.createRenderPipelineAsync({
        label,
        layout: 'auto',
        vertex: { module, entryPoint: 'vs' },
        fragment: { module, entryPoint, targets: [{ format }], ...(constants ? { constants } : {}) },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      });
      const [full, half, kernel, blurH, blurV] = await Promise.all([
        make('ao depth copy', kernelModule, 'fsFull', AO_DEPTH_FORMAT),
        make('ao depth half', kernelModule, 'fsHalf', AO_DEPTH_FORMAT),
        make('ao kernel', kernelModule, 'fsKernel', AO_OCCLUSION_FORMAT),
        make('ao blur across', blurModule, 'fsBlur', AO_OCCLUSION_FORMAT, { HORIZONTAL: 1 }),
        make('ao blur down', blurModule, 'fsBlur', AO_OCCLUSION_FORMAT, { HORIZONTAL: 0 }),
      ]);
      pipelines = { full, half, kernel, blurH, blurV };
      sampler = device.createSampler({ label: 'ao gather', magFilter: 'nearest', minFilter: 'nearest', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
      policy.reset();
      lastView = null; lastKey = null; lastTime = null; owed = false;
      if (c.on) leaveMode = c.on('mode', () => { policy.reset(); lastView = null; lastKey = null; lastTime = null; owed = false; }); // a mode switch: the policy starts afresh
      uniform = device.createBuffer({ label: 'ao uniform', size: AO_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    },

    needsDepth() {
      return Boolean(ctx) && aoWanted(ctx.toggles(), ctx.look());
    },

    layoutEntries: () => [
      { binding: 1, visibility: F, buffer: { type: 'uniform' } },
      unfilterable(2),
      unfilterable(3),
      { binding: 4, visibility: F, sampler: { type: 'non-filtering' } },
    ],

    resources(f) {
      if (!tex) ensure(size ? size.width : f.size.width, size ? size.height : f.size.height); // (only before the first `resize` or `encode`: the size is the HDR target's)
      return [
        { binding: 1, resource: { buffer: uniform } },
        { binding: 2, resource: tex.fullView },
        { binding: 3, resource: tex.aView },
        { binding: 4, resource: sampler },
      ];
    },

    encode(f, hdr) {
      ensure(hdr.width, hdr.height);
      frames++;
      const revisions = f.revisions || {};
      const dragging = !isBroken('ao-look-drag-draws-chain'); // planted break: only the camera is a move, a Look-panel or sun drag draws the chain in every frame
      const view = [f.camera.revision, dragging ? revisions.look : 0, dragging ? revisions.sun : 0];
      const moving = lastView !== null && view.some((v, i) => v !== lastView[i]);
      lastView = view;
      // the cost of a Lit frame: the timestamps when the frame has them, else the time between two frames drawn while the view moved
      if (f.timing && f.timing.latest) {
        const key = litFrameKey(f.timing.latest);
        if (key !== lastKey || isBroken('ao-weak-counts-own-cost')) { // (planted break: a value the ring has not replaced is sampled again in every frame)
          lastKey = key;
          const ms = litFrameMs(f.timing.latest);
          if (ms > 0) policy.sample(ms, { chain: litFrameDrewChain(f.timing.latest) });
        }
      } else {
        const t = now();
        if (moving) { if (lastTime !== null && t - lastTime < AO_PAUSE_MS) policy.sample(t - lastTime, { interval: true }); lastTime = t; } else lastTime = null;
      }
      const wanted = aoWanted(f.toggles, f.look);
      const d = wanted ? policy.decide(fullLook(f.look).aoPolicy, moving) : { draw: false, owed: false };
      if (isBroken('ao-refine-spins')) owed = owed || d.owed; // planted break: the debt is never paid off in the books, the frame after the one that drew the chain is wanted again and again
      else owed = d.owed;
      if (isBroken('ao-never-refines')) owed = false; // planted break: a frame that deferred the chain does not ask for the one that would draw it
      drawn = d.draw;
      packAo(f.look, f.camera, f.size, d.draw, data);
      device.queue.writeBuffer(uniform, 0, data);
      if (d.draw) chain(f);
    },

    progress: () => (owed ? 0.5 : 1),

    resize(width, height) {
      if (device) ensure(width, height);
    },

    dispose() {
      if (leaveMode) leaveMode();
      leaveMode = null;
      destroyTextures();
      if (uniform) uniform.destroy();
      uniform = null;
      sampler = null;
      size = null;
      pipelines = null;
      device = null;
      ctx = null;
    },

    /** What a test or a report wants to know: whether the last frame made the chain, whether a frame is owed, the policy's state, the chain's textures. */
    debug: () => ({ drawn, owed, weak: policy.weak, frames, policy, textures: tex ? { full: tex.full, half: tex.half, occlusion: tex.a, hw: tex.hw, hh: tex.hh } : null }),
  };
}
