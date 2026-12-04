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

// Occlusion culling (draw-design section 1.3): the depth pyramid and the visibility history
// that make the cull two-phase.
//
// A frame with occlusion draws in two steps:
//   phase 1   the work items that were visible in the last frame (history), frustum and hidden
//             flags only, are drawn into the depth buffer;
//   pyramid   a min-depth pyramid is built from that depth (reversed-Z: smaller = farther, so the
//             minimum is the conservative value of a region);
//   phase 2   every work item is tested against the pyramid; the ones that pass are visible now,
//             the history is rewritten with them, and the ones that were not drawn in phase 1 are
//             drawn now, on top of what is already there.
// The picture is the same as without occlusion, pixel for pixel, except where two surfaces have
// exactly the same depth. Without occlusion the work item drawn first wins such a tie (the depth
// test is "greater", an equal depth fails); with occlusion every phase 2 item is drawn after every
// phase 1 item, so a work item that comes into view in phase 2 loses the tie to a phase 1 item
// that has a higher index, in the one frame in which it comes into view. The frame after, both are
// in the history and are drawn in index order again. The drawing is not changed for this.
// A frame with no history (the first after a load or a resize) draws nothing in phase 1, the
// pyramid is empty, and phase 2 draws every work item that is in view: a correct picture (ties
// included, they go in index order) at the price of a frame without occlusion.
//
// `Pyramid` is the texture and its build. `Occlusion` adds the two cull pipelines
// (src/core/wgsl/occlusion.wgsl), which src/core/cull.js runs in its own passes, and the rule for
// when the history starts empty. The history itself is one u32 per work item in the second half of
// the cull's `flags` buffer (a compute stage may bind only 8 storage buffers).
//
//   const occ = new Occlusion(device, shaders);
//   await occ.init(scene, frameLayout);
//   occ.configure();                              // a new file: no history
//   occ.resize(width, height, samples, depth);    // the depth texture changed: no history

import { composeShader } from './shadertext.js';
import { isBroken } from './testhooks.js';

export const PYRAMID_FORMAT = 'r32float';
const GROUP_SIZE = 8;

/**
 * Sizes of the pyramid levels for a depth buffer of `width` x `height`: level 0 is half the size
 * (rounded down, at least 1), every level is half of the one before, down to 1 x 1.
 * @returns {{ w: number, h: number }[]}
 */
export function pyramidSizes(width, height) {
  const out = [];
  let w = Math.max(1, width >> 1);
  let h = Math.max(1, height >> 1);
  for (;;) {
    out.push({ w, h });
    if (w === 1 && h === 1) return out;
    w = Math.max(1, w >> 1);
    h = Math.max(1, h >> 1);
  }
}

export class Pyramid {
  /** @param {GPUDevice} device @param {{ pyramid: string }} shaders WGSL texts */
  constructor(device, shaders) {
    this.device = device;
    this.shaders = shaders;
    this.texture = null;
    this.params = null;
    this.sizes = [];
    this.samples = 0;
    this.width = 0;
    this.height = 0;
  }

  async init() {
    const dev = this.device;
    const C = GPUShaderStage.COMPUTE;
    const out = { binding: 1, visibility: C, storageTexture: { access: 'write-only', format: PYRAMID_FORMAT } };
    const params = { binding: 2, visibility: C, buffer: { type: 'uniform' } };
    const layout = (src) => dev.createBindGroupLayout({ label: 'pyramid', entries: [src, out, params] });
    this.layouts = {
      fromDepthMs: layout({ binding: 0, visibility: C, texture: { sampleType: 'depth', multisampled: true } }),
      fromDepth: layout({ binding: 3, visibility: C, texture: { sampleType: 'depth' } }),
      fromLevel: layout({ binding: 4, visibility: C, texture: { sampleType: 'unfilterable-float' } }),
    };
    const module = dev.createShaderModule({ label: 'pyramid', code: this.shaders.pyramid });
    const make = (entry) => dev.createComputePipelineAsync({
      label: `pyramid ${entry}`,
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.layouts[entry]] }),
      compute: { module, entryPoint: entry },
    });
    const [fromDepthMs, fromDepth, fromLevel] = await Promise.all([make('fromDepthMs'), make('fromDepth'), make('fromLevel')]);
    this.pipelines = { fromDepthMs, fromDepth, fromLevel };
    this.params = dev.createBuffer({ label: 'pyramid params', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  /** The planted-break bits of pyramid.wgsl. */
  _breakBits() {
    let bits = 0;
    if (isBroken('pyramid-uses-max')) bits |= 1;
    if (isBroken('pyramid-odd-edge-dropped')) bits |= 2;
    if (isBroken('pyramid-first-sample-only')) bits |= 4;
    return bits;
  }

  /** (Re)make the pyramid for a depth texture of `width` x `height` with `samples` samples (1 or 4). */
  configure(width, height, samples, depthTexture) {
    const dev = this.device;
    if (this.texture) this.texture.destroy();
    this.width = width;
    this.height = height;
    this.samples = samples;
    this.sizes = pyramidSizes(width, height);
    this.texture = dev.createTexture({
      label: 'depth pyramid',
      size: [this.sizes[0].w, this.sizes[0].h],
      format: PYRAMID_FORMAT,
      mipLevelCount: this.sizes.length,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    this.levelViews = this.sizes.map((_, k) => this.texture.createView({ baseMipLevel: k, mipLevelCount: 1 }));
    this.view = this.texture.createView();
    dev.queue.writeBuffer(this.params, 0, new Uint32Array([this._breakBits(), 0, 0, 0]));
    const at = (layout, binding, src, level) => dev.createBindGroup({
      layout,
      entries: [{ binding, resource: src }, { binding: 1, resource: this.levelViews[level] }, { binding: 2, resource: { buffer: this.params } }],
    });
    const depthView = depthTexture.createView({ aspect: 'depth-only' });
    this.groups = this.sizes.map((_, k) => {
      if (k > 0) return at(this.layouts.fromLevel, 4, this.levelViews[k - 1], k);
      return samples > 1 ? at(this.layouts.fromDepthMs, 0, depthView, 0) : at(this.layouts.fromDepth, 3, depthView, 0);
    });
  }

  get ready() { return this.texture !== null; }

  /**
   * Record the build: level 0 in a pass of its own (timed as `pyramid0`), the other levels in a
   * second pass (`pyramid`), one dispatch per level. `timing` is the timestamp ring or null.
   */
  encode(enc, timing = null) {
    const split = (from, to, name) => {
      const writes = timing && timing.writes(name, 'both');
      const pass = enc.beginComputePass({ label: name, ...(writes ? { timestampWrites: writes } : {}) });
      for (let k = from; k < to; k++) {
        const s = this.sizes[k];
        const entry = k > 0 ? 'fromLevel' : this.samples > 1 ? 'fromDepthMs' : 'fromDepth';
        pass.setPipeline(this.pipelines[entry]);
        pass.setBindGroup(0, this.groups[k]);
        pass.dispatchWorkgroups(Math.ceil(s.w / GROUP_SIZE), Math.ceil(s.h / GROUP_SIZE));
      }
      pass.end();
    };
    split(0, 1, 'pyramid0');
    if (this.sizes.length > 1) split(1, this.sizes.length, 'pyramid');
  }

  /**
   * The levels as arrays (waits for the GPU). For tests.
   * @returns {Promise<{ w: number, h: number, data: Float32Array }[]>}
   */
  async readBack() {
    const dev = this.device;
    const rows = this.sizes.map((s) => Math.ceil((s.w * 4) / 256) * 256);
    const offsets = [];
    let total = 0;
    this.sizes.forEach((s, k) => { offsets.push(total); total += rows[k] * s.h; });
    const staging = dev.createBuffer({ size: total, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = dev.createCommandEncoder();
    this.sizes.forEach((s, k) => {
      enc.copyTextureToBuffer({ texture: this.texture, mipLevel: k }, { buffer: staging, offset: offsets[k], bytesPerRow: rows[k] }, [s.w, s.h]);
    });
    dev.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const all = new Uint8Array(staging.getMappedRange().slice(0));
    staging.unmap();
    staging.destroy();
    return this.sizes.map((s, k) => {
      const data = new Float32Array(s.w * s.h);
      for (let y = 0; y < s.h; y++) data.set(new Float32Array(all.buffer, offsets[k] + y * rows[k], s.w), y * s.w);
      return { w: s.w, h: s.h, data };
    });
  }

  dispose() {
    if (this.texture) this.texture.destroy();
    if (this.params) this.params.destroy();
    this.texture = null;
    this.params = null;
  }
}

export class Occlusion {
  /** @param {GPUDevice} device @param {{ scene: string, cull: string, occlusion: string, pyramid: string }} shaders WGSL texts */
  constructor(device, shaders) {
    this.device = device;
    this.shaders = shaders;
    this.pyramid = new Pyramid(device, shaders);
    this.historyDirty = false; // clear the history at the start of the next frame
    this.version = 0; // changes when the pyramid is replaced (bind groups must be rebuilt)
  }

  async init(scene, frameLayout) {
    const dev = this.device;
    const C = GPUShaderStage.COMPUTE;
    const rw = (binding) => ({ binding, visibility: C, buffer: { type: 'storage' } });
    /** Group 2 of both flag passes: flags (with the history), counts, stats (as cull.js) and the pyramid. */
    this.layout = dev.createBindGroupLayout({
      label: 'cull flag (occlusion)',
      entries: [rw(0), rw(1), rw(5), { binding: 6, visibility: C, texture: { sampleType: 'unfilterable-float' } }],
    });
    const code = composeShader(this.shaders.scene, ['types'], { extra: `${this.shaders.cull}\n${this.shaders.occlusion}` });
    const module = dev.createShaderModule({ label: 'cull occlusion', code });
    const make = (entry) => dev.createComputePipelineAsync({
      label: `cull ${entry}`,
      layout: dev.createPipelineLayout({ bindGroupLayouts: [scene.cullLayout, frameLayout, this.layout] }),
      compute: { module, entryPoint: entry },
    });
    const [first, second] = await Promise.all([make('flagFirst'), make('flagSecond'), this.pyramid.init()]);
    this.pipelines = { first, second };
  }

  /** A new file: the cull made new buffers, so the history is zeros. */
  configure() {
    this.historyDirty = false;
    this.version++;
  }

  /** The depth texture was made again (the target changed size): a new pyramid and no history. */
  resize(width, height, samples, depthTexture) {
    this.pyramid.configure(width, height, samples, depthTexture);
    if (!isBroken('occlusion-history-kept-on-resize')) this.historyDirty = true;
    this.version++;
  }

  get ready() { return this.pyramid.ready; }

  /** Clear the history when a resize asked for it. Call at the start of a frame's encoder. */
  beginFrame(enc, buf, listCap) {
    if (!this.historyDirty) return;
    enc.clearBuffer(buf.flags, listCap * 4, listCap * 4); // the second half of flags
    this.historyDirty = false;
  }

  /** The bind group (group 2) of the flag passes, on the cull's flags, counts and stats buffers. */
  group(buf) {
    const e = (binding, buffer) => ({ binding, resource: { buffer } });
    return this.device.createBindGroup({
      layout: this.layout,
      entries: [e(0, buf.flags), e(1, buf.counts), e(5, buf.stats), { binding: 6, resource: this.pyramid.view }],
    });
  }

  dispose() {
    this.pyramid.dispose();
  }
}
