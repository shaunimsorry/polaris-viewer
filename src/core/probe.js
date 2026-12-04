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

// The core's id and depth pass, and the ground probe built on it (architecture note, sections 9 and 13).
//
// The pass draws the scene, through its own cull, into a small target with two attachments: the id
// (`rg32uint`: work item + 1 and triangle in its cluster + 1, 0 = nothing; the work item gives the item and
// the node by a table lookup, draw-design note section 7) and the depth (`depth32float`, reversed: 1 at the
// near plane, 0 at the far one, compare "greater", clear 0). The pass is the class `IdPass`; it has two users, each
// with an instance, a Culler, a frame uniform and a target of its own: the ground probe below (8 by 8 texels, only the
// depth is read) and the picker (src/core/pick.js: one texel, the id and the depth are read).
//
// The ground probe is that pass looking straight down: an orthographic view about 0.2 m by 0.2 m (8 by 8
// texels) whose top is at the height asked for and whose depth runs linearly down `range` metres. The
// nearest surface under any texel wins (the highest), so a raised edge inside the footprint counts. Hidden nodes
// are not drawn; the three raster buckets are, so mirrored and double-sided ground is found.
//
// It has its own `Culler` (occlusion off) and its own frame uniform: a view's culler holds that view's
// visibility history and depth pyramid, and the probe must not touch them. One request at a time; the answer arrives with `mapAsync`, so the frame loop never waits.
//
//   const probe = new Probe(device, shaders, { timing });
//   await probe.init(scene, frameLayout);
//   probe.configure(scene.numWork);                    // after every load
//   const r = await probe.request(scene, { x, z, top, range });   // { y: number | null, ... }

import { Culler } from './cull.js';
import { composeShader } from './shadertext.js';
import { DEFAULT_LOOK, FRAME_UNIFORM_BYTES, packFrame } from './camera.js';
import { isBroken } from './testhooks.js';

export const PROBE_SIZE = 0.2; // metres, the side of the footprint
export const PROBE_TEXELS = 8; // the target is PROBE_TEXELS x PROBE_TEXELS
export const ID_FORMAT = 'rg32uint';
export const DEPTH_FORMAT = 'depth32float';
const SECTIONS = ['types', 'frame', 'pool', 'pull', 'bindings', 'vertex'];
const ROW_BYTES = 256; // a row of the readback buffer (the copy needs a multiple of 256)
const DEPTH_BYTES = ROW_BYTES * PROBE_TEXELS;

/** The depth rule of the core's camera (reversed: 1 at the near plane, 0 far away): what the picker uses. */
export const REVERSED_DEPTH = Object.freeze({ compare: 'greater', clear: 0 });

/**
 * The orthographic view straight down, with the members `packFrame` asks of a camera: the eye is at
 * (x, top, z), the view looks along -Y with -Z up on the screen, and the depth is 1 at the eye's height
 * and 0 at `range` metres below it.
 */
export class DownView {
  constructor({ x, z, top, range, size = PROBE_SIZE }) {
    this.eye = [x, top, z];
    this.range = range;
    this.half = size / 2;
    this.near = 0;
  }

  projection() {
    const k = 1 / this.half;
    const m = new Float32Array(16);
    // rows (x, y, z, w) of a column-major matrix: x = rel.x / half, y = -rel.z / half, z = 1 + rel.y / range, w = 1
    const rows = [[k, 0, 0, 0], [0, 0, -k, 0], [0, 1 / this.range, 0, 1], [0, 0, 0, 1]];
    for (let row = 0; row < 4; row++) for (let col = 0; col < 4; col++) m[col * 4 + row] = rows[row][col];
    return m;
  }

  /** The five planes (left, right, bottom, top, near) of the box: x and z within half, nothing above the eye. */
  frustumPlanes() {
    const h = this.half;
    return new Float32Array([1, 0, 0, h, -1, 0, 0, h, 0, 0, 1, h, 0, 0, -1, h, 0, -1, 0, 0]);
  }
}

/**
 * The core's id and depth pass: the work items a Culler listed (its phase-1 lists, in the three raster buckets of the
 * main draw) drawn into a `width` x `height` target with two attachments, the id (`rg32uint`: work item + 1 and the
 * triangle in its cluster + 1, 0 = nothing) and the depth (`depth32float`). The pass owns its pipelines (made once: they
 * serve every scene of the device, since the layouts are shared), its two textures and the three small buffers that say
 * where each bucket's list starts. It does not own the Culler, the frame uniform or the readback: its user does.
 *
 *   const pass = new IdPass(device, shaders, { width: 1, height: 1, role: 'picker' });
 *   await pass.init(scene, frameLayout);
 *   pass.encode(encoder, { scene, culler, frameGroup, timed });  // after culler.encode(...), in the same encoder
 *   pass.copyIds(encoder, buffer, offset); pass.copyDepth(encoder, buffer, offset);
 */
export class IdPass {
  /**
   * @param {GPUDevice} device
   * @param {{ scene: string, probe: string }} shaders WGSL texts
   * @param {{ width: number, height: number, role?: string, depth?: { compare: string, clear: number }, label?: string }} options
   *   role: 'probe' or 'picker' (each has its own planted break for the cull modes of the buckets); depth: the compare
   *   function and the clear value (the core's reversed depth by default)
   */
  constructor(device, shaders, { width, height, role = 'picker', depth = REVERSED_DEPTH, label = role } = {}) {
    this.device = device;
    this.shaders = shaders;
    this.width = width;
    this.height = height;
    this.role = role;
    this.depthRule = depth;
    this.label = label;
    this.ready = false;
    this._lists = null; // [bucket] bind groups of the lists of one Culler
    this._listsFor = null;
  }

  /** Make the pipelines, the textures and the bucket buffers. The scene is only asked for its layouts and the number of pool pages (both shared by every scene of the device). */
  async init(scene, frameLayout) {
    const dev = this.device;
    const label = this.label;
    this.listLayout = dev.createBindGroupLayout({
      label: `${label} lists`,
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } },
      ],
    });
    const code = composeShader(this.shaders.scene, SECTIONS, { pages: scene.pages, extra: this.shaders.probe });
    const module = dev.createShaderModule({ label, code });
    const layout = dev.createPipelineLayout({ bindGroupLayouts: [scene.renderLayout, frameLayout, this.listLayout] });
    const rule = this.depthRule;
    const make = (bucket) => {
      // the buckets of the main draw: cull back faces with ccw front; with cw front (mirrored nodes); no culling (double sided)
      // planted breaks: every bucket culls back faces, ccw front (one for the probe's pass, one for the picker's)
      const broken = this.role === 'probe' ? isBroken('probe-culls-backfaces') : isBroken('pick-culls-backfaces');
      return dev.createRenderPipelineAsync({
        label: `${label} bucket ${bucket}`,
        layout,
        vertex: { module, entryPoint: 'vs' },
        fragment: { module, entryPoint: 'fs', targets: [{ format: ID_FORMAT }] },
        primitive: { topology: 'triangle-list', cullMode: bucket === 2 && !broken ? 'none' : 'back', frontFace: bucket === 1 && !broken ? 'cw' : 'ccw' },
        depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: rule.compare },
      });
    };
    this.pipelines = await Promise.all([0, 1, 2].map(make));
    this.bucketBuffers = [0, 1, 2].map((b) => dev.createBuffer({ label: `${label} bucket ${b}`, size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
    const size = [this.width, this.height];
    this.idTexture = dev.createTexture({ label: `${label} id`, size, format: ID_FORMAT, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    this.depthTexture = dev.createTexture({ label: `${label} depth`, size, format: DEPTH_FORMAT, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    this.idView = this.idTexture.createView();
    this.depthView = this.depthTexture.createView();
    this.ready = true;
  }

  /** The bind groups of the three lists of `culler`; made again when the Culler replaced its buffers. */
  _listGroups(culler) {
    const draws = culler.draws(1);
    if (this._lists && this._listsFor === draws.lists) return this._lists;
    this._lists = this.bucketBuffers.map((buffer, b) => {
      this.device.queue.writeBuffer(buffer, 0, new Uint32Array([b * draws.listCap, 0, 0, 0]));
      return this.device.createBindGroup({
        layout: this.listLayout,
        entries: [{ binding: 0, resource: { buffer: draws.lists } }, { binding: 1, resource: { buffer } }],
      });
    });
    this._listsFor = draws.lists;
    return this._lists;
  }

  /**
   * Record the draw of what `culler` listed (its phase-1 lists: the Culler's encode has run before this, in the same encoder).
   * @param {GPUCommandEncoder} enc
   * @param {{ scene: object, culler: object, frameGroup: GPUBindGroup, timed?: object }} o timed: `timestampWrites` for the pass, or none
   */
  encode(enc, { scene, culler, frameGroup, timed }) {
    const lists = this._listGroups(culler);
    const draws = culler.draws(1);
    const pass = enc.beginRenderPass({
      label: this.label,
      colorAttachments: [{ view: this.idView, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
      depthStencilAttachment: { view: this.depthView, depthClearValue: this.depthRule.clear, depthLoadOp: 'clear', depthStoreOp: 'store' },
      ...(timed ? { timestampWrites: timed } : {}),
    });
    pass.setBindGroup(0, scene.renderBindGroup());
    pass.setBindGroup(1, frameGroup);
    for (let b = 0; b < 3; b++) {
      pass.setPipeline(this.pipelines[b]);
      pass.setBindGroup(2, lists[b]);
      pass.drawIndirect(draws.args, b * 16);
    }
    pass.end();
  }

  /** Copy the depth texels to `buffer` at `offset` (a multiple of 4), rows `bytesPerRow` apart (a multiple of 256). */
  copyDepth(enc, buffer, offset = 0, bytesPerRow = ROW_BYTES) {
    enc.copyTextureToBuffer({ texture: this.depthTexture, aspect: 'depth-only' }, { buffer, offset, bytesPerRow }, [this.width, this.height]);
  }

  /** Copy the id texels (two u32 each: work item + 1, triangle + 1) to `buffer` at `offset` (a multiple of 8), rows `bytesPerRow` apart (a multiple of 256). */
  copyIds(enc, buffer, offset = 0, bytesPerRow = ROW_BYTES) {
    enc.copyTextureToBuffer({ texture: this.idTexture }, { buffer, offset, bytesPerRow }, [this.width, this.height]);
  }

  dispose() {
    this.ready = false;
    for (const t of [this.idTexture, this.depthTexture]) if (t) t.destroy();
    if (this.bucketBuffers) for (const b of this.bucketBuffers) b.destroy();
  }
}

/** The compare function, the clear value and which texel wins, for the depth of the probe. */
function depthRule() {
  // planted break: the compare is turned round, so that the farthest (lowest) surface wins
  if (isBroken('probe-depth-compare-flipped')) return { compare: 'less', clear: 1, nearest: Math.min, drawn: (d) => d < 1 };
  return { compare: 'greater', clear: 0, nearest: Math.max, drawn: (d) => d > 0 };
}

export class Probe {
  /**
   * @param {GPUDevice} device
   * @param {{ scene: string, cull: string, probe: string }} shaders WGSL texts
   * @param {{ timing?: object | null }} [options] timing: a timestamp ring over ['cull', 'draw'], or null
   */
  constructor(device, shaders, { timing = null } = {}) {
    this.device = device;
    this.shaders = shaders;
    this.timing = timing;
    this.culler = null;
    this.mainCuller = null;
    this.ready = false;
    this.busy = false;
    this.disposed = false;
    this.requests = 0;
    this.last = null; // the last answer: { y, found, roundTripMs, inFrustum, drawn }
    this.pass = null; // the IdPass (8 by 8 texels)
  }

  /** The id texture of the probe's pass (tests read it). */
  get idTexture() { return this.pass ? this.pass.idTexture : null; }

  /** The depth texture of the probe's pass. */
  get depthTexture() { return this.pass ? this.pass.depthTexture : null; }

  /**
   * @param {object} scene the core's Scene
   * @param {GPUBindGroupLayout} frameLayout the layout of the frame uniform
   * @param {{ mainCuller?: object }} [opts] mainCuller: the view's culler (only a planted break uses it)
   */
  async init(scene, frameLayout, { mainCuller = null } = {}) {
    const dev = this.device;
    this.mainCuller = mainCuller;
    this.ownCuller = new Culler(dev, this.shaders, { occlusion: false, role: 'probe' });
    // planted break: the probe culls with the view's own culler, so with its history
    this.culler = isBroken('probe-shares-main-culler') && mainCuller ? mainCuller : this.ownCuller;
    this.frameLayout = frameLayout;
    this.frameBuffer = dev.createBuffer({ label: 'probe frame uniform', size: FRAME_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.frameGroup = dev.createBindGroup({ layout: frameLayout, entries: [{ binding: 0, resource: { buffer: this.frameBuffer } }] });
    this._uniform = new ArrayBuffer(FRAME_UNIFORM_BYTES);
    const rule = depthRule();
    this.pass = new IdPass(dev, this.shaders, { width: PROBE_TEXELS, height: PROBE_TEXELS, role: 'probe', depth: rule, label: 'probe' });
    await Promise.all([this.pass.init(scene, frameLayout), this.ownCuller.init(scene, frameLayout)]);
    this.rule = rule;
    // the depth rows, then the cull's counters (in frustum, drawn in phase 1)
    this.staging = dev.createBuffer({ label: 'probe readback', size: DEPTH_BYTES + 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.ready = true;
  }

  /** A new file (or none): the cull's buffers for `numWork` work items. */
  configure(numWork) {
    if (this.ownCuller) this.ownCuller.configure(numWork);
  }

  /** The numbers of the last answers for the frame timer: GPU ms (cull plus draw) when the adapter times it, the round trip, the clusters. */
  stats() {
    const t = this.timing ? this.timing.latest : null;
    const gpuMs = t && typeof t.cull === 'number' && typeof t.draw === 'number' ? t.cull + t.draw : null;
    return {
      requests: this.requests,
      gpuMs,
      roundTripMs: this.last ? this.last.roundTripMs : null,
      clusters: this.last ? { inFrustum: this.last.inFrustum, drawn: this.last.drawn } : null,
      found: this.last ? this.last.found : null,
    };
  }

  /**
   * Look down from (x, top, z) and report the height of the highest surface within `range` metres below
   * `top` (under the 0.2 m by 0.2 m footprint). One request at a time (check `busy`).
   * @param {object} scene @param {{ x: number, z: number, top: number, range: number }} query
   * @returns {Promise<{ y: number | null, found: boolean, depth: number, roundTripMs: number, inFrustum: number, drawn: number } | null>}
   *   null when the scene is empty
   */
  async request(scene, { x, z, top, range }) {
    if (!this.ready) throw new Error('the probe is not initialised');
    if (this.busy) throw new Error('a probe is already in flight');
    const culler = this.culler;
    if (culler.numWork === 0) return null;
    this.busy = true;
    const dev = this.device;
    const t0 = performance.now();
    this.requests++;
    scene.flush(); // a node hidden a moment ago counts
    const view = new DownView({ x, z, top, range });
    packFrame(view, DEFAULT_LOOK, { width: PROBE_TEXELS, height: PROBE_TEXELS }, culler.uniformInfo(), this._uniform);
    dev.queue.writeBuffer(this.frameBuffer, 0, this._uniform);
    const enc = dev.createCommandEncoder({ label: 'probe' });
    if (this.timing) this.timing.begin();
    // planted break (probe-shares-main-culler): the view's culler runs its two phases, and rewrites its history
    if (culler.twoPhase) { culler.encodeFirst(enc, { scene, frameGroup: this.frameGroup }); culler.encodeSecond(enc, { scene, frameGroup: this.frameGroup }); }
    else culler.encode(enc, { scene, frameGroup: this.frameGroup, timing: this.timing });
    const timed = this.timing && this.timing.writes('draw', 'both');
    this.pass.encode(enc, { scene, culler, frameGroup: this.frameGroup, timed });
    this.pass.copyDepth(enc, this.staging, 0, ROW_BYTES);
    enc.copyBufferToBuffer(culler.buf.stats, 0, this.staging, DEPTH_BYTES, 16);
    if (this.timing) this.timing.resolve(enc);
    dev.queue.submit([enc.finish()]);
    if (this.timing) this.timing.collect();
    try {
      await this.staging.mapAsync(GPUMapMode.READ);
    } catch (e) {
      this.busy = false;
      if (this.disposed) return null;
      throw e;
    }
    const all = this.staging.getMappedRange().slice(0);
    this.staging.unmap();
    this.busy = false;
    const stats = new Uint32Array(all, DEPTH_BYTES, 4);
    const rows = new Float32Array(all, 0, DEPTH_BYTES / 4);
    const rule = this.rule;
    let depth = rule.clear;
    let found = false;
    for (let r = 0; r < PROBE_TEXELS; r++) {
      for (let c = 0; c < PROBE_TEXELS; c++) {
        const d = rows[r * (ROW_BYTES / 4) + c];
        if (rule.drawn(d)) { depth = found ? rule.nearest(depth, d) : d; found = true; }
      }
    }
    const answer = {
      y: found ? top + (depth - 1) * range : null,
      found,
      depth,
      roundTripMs: performance.now() - t0,
      inFrustum: stats[0],
      drawn: stats[1],
    };
    this.last = answer;
    return answer;
  }

  dispose() {
    this.disposed = true;
    this.ready = false;
    for (const t of [this.staging, this.frameBuffer]) if (t) t.destroy();
    if (this.pass) this.pass.dispose();
    if (this.ownCuller) this.ownCuller.dispose();
  }
}
