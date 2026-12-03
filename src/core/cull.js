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

// The GPU cull (draw-design section 8). Each frame, three compute passes (src/core/wgsl/cull.wgsl)
// test every work item against the frustum and the hidden flags and write the survivors,
// in ascending work-item order (stable compaction), to one list per raster bucket, plus the
// indirect draw arguments. Renderers draw through `lists` and `args`: one drawIndirect per
// bucket, never one draw per primitive.
//
//   const culler = new Culler(device, shaders);
//   await culler.init(scene, frameLayout);
//   culler.configure(scene.numWork);
//   culler.encode(encoder, { scene, frameGroup, timing });
//   await culler.readBack();   // lists, counts and stats, for tests and the frame timer

import { composeShader } from './shadertext.js';
import { isBroken } from './testhooks.js';
import { checkStorageBuffer } from './limits.js';

/** Workgroups per dimension of a dispatch that every WebGPU device allows. */
export const MAX_DISPATCH = 65535;

export const BUCKETS = ['cull back, ccw front', 'cull back, cw front (mirrored)', 'no culling (double sided)'];

export class Culler {
  /** @param {GPUDevice} device @param {{ scene: string, cull: string }} shaders WGSL texts */
  constructor(device, shaders) {
    this.device = device;
    this.shaders = shaders;
    this.numWork = 0;
    this.numWorkgroups = 0;
    this.listCap = 0;
    this.dispatchWidth = MAX_DISPATCH; // workgroups per row of the 2D dispatch (tests make it small)
    this.countsSlackWords = 0; // extra words after the counts (tests look there for stray writes)
    this.version = 0; // changes when the buffers are replaced (bind groups must be rebuilt)
    this.frameIndex = 0;
    this.lastPoll = -Infinity; // time of the last counter request (performance.now)
    this.buf = null;
    this.stats = { inFrustum: 0, drawn: 0, total: 0 };
    this._pending = false;
    this._staging = null;
  }

  async init(scene, frameLayout) {
    const dev = this.device;
    const rw = (binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } });
    this.layouts = {
      flag: dev.createBindGroupLayout({ label: 'cull flag', entries: [rw(0), rw(1), rw(5)] }),
      scan: dev.createBindGroupLayout({ label: 'cull scan', entries: [rw(1), rw(2), rw(4)] }),
      compact: dev.createBindGroupLayout({ label: 'cull compact', entries: [rw(0), rw(2), rw(3)] }),
    };
    const code = composeShader(this.shaders.scene, ['types'], { extra: this.shaders.cull });
    const module = dev.createShaderModule({ label: 'cull', code });
    const make = (entry) => dev.createComputePipelineAsync({
      label: `cull ${entry}`,
      layout: dev.createPipelineLayout({ bindGroupLayouts: [scene.cullLayout, frameLayout, this.layouts[entry]] }),
      compute: { module, entryPoint: entry },
    });
    const [flag, scan, compact] = await Promise.all([make('flag'), make('scan'), make('compact')]);
    this.pipelines = { flag, scan, compact };
  }

  /** (Re)allocate the working buffers for `numWork` work items. */
  configure(numWork) {
    const dev = this.device;
    const numWorkgroups = Math.max(1, Math.ceil(numWork / 64));
    const listCap = Math.max(1, numWork);
    checkStorageBuffer(dev, 3 * listCap * 4, `the cull lists (${numWork} work items)`); // before the old buffers go
    checkStorageBuffer(dev, numWorkgroups * 16 + this.countsSlackWords * 4, `the cull counts (${numWork} work items)`);
    if (this.buf) for (const b of Object.values(this.buf)) b.destroy();
    this.numWork = numWork;
    this.numWorkgroups = numWorkgroups;
    this.listCap = listCap;
    const S = GPUBufferUsage.STORAGE;
    const make = (label, size, usage) => dev.createBuffer({ label, size: Math.max(16, size), usage });
    const buf = {
      flags: make('cull flags', this.listCap * 4, S | GPUBufferUsage.COPY_SRC),
      counts: make('cull counts', this.numWorkgroups * 16 + this.countsSlackWords * 4, S | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST),
      bases: make('cull bases', this.numWorkgroups * 16, S),
      lists: make('cull lists', 3 * this.listCap * 4, S | GPUBufferUsage.COPY_SRC),
      args: make('cull args', 48, S | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST),
      stats: make('cull stats', 16, S | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC),
    };
    this.buf = buf;
    const e = (layout, entries) => dev.createBindGroup({ layout, entries: entries.map(([binding, b]) => ({ binding, resource: { buffer: buf[b] } })) });
    this.groups = {
      flag: e(this.layouts.flag, [[0, 'flags'], [1, 'counts'], [5, 'stats']]),
      scan: e(this.layouts.scan, [[1, 'counts'], [2, 'bases'], [4, 'args']]),
      compact: e(this.layouts.compact, [[0, 'flags'], [2, 'bases'], [3, 'lists']]),
    };
    this.lastPoll = -Infinity;
    this.stats = { inFrustum: 0, drawn: 0, total: numWork };
    this.version++;
  }

  /**
   * The flags word of the frame uniform: bit 0 = reversed within a workgroup, bit 1 = no workgroup
   * guard, bit 2 = a scan that ignores chunks (all planted breaks only), then the dispatch width.
   */
  nextFlags() {
    const i = this.frameIndex++;
    let flags = 0;
    if (isBroken('cull-compaction-reversed')) flags |= 1;
    if (isBroken('cull-order-alternates') && (i & 1) === 1) flags |= 1;
    if (isBroken('cull-workgroup-guard-missing')) flags |= 2;
    if (isBroken('cull-scan-single-chunk')) flags |= 4;
    return flags | (this.dispatchWidth << 3);
  }

  /** Counts for the frame uniform. */
  uniformInfo() {
    return { numWork: this.numWork, numWorkgroups: this.numWorkgroups, listCap: this.listCap, flags: this.nextFlags() };
  }

  /**
   * Record the cull passes.
   * @param {{ scene: object, frameGroup: GPUBindGroup, timing?: object | null }} ctx
   */
  encode(enc, { scene, frameGroup, timing = null }) {
    enc.clearBuffer(this.buf.stats);
    if (this.numWork === 0) { enc.clearBuffer(this.buf.args); return; }
    const sceneGroup = scene.cullBindGroup();
    const wgX = Math.min(this.numWorkgroups, this.dispatchWidth);
    const wgY = Math.ceil(this.numWorkgroups / this.dispatchWidth);
    const run = (name, x, y, writes) => {
      const pass = enc.beginComputePass({ label: `cull ${name}`, ...(writes ? { timestampWrites: writes } : {}) });
      pass.setPipeline(this.pipelines[name]);
      pass.setBindGroup(0, sceneGroup);
      pass.setBindGroup(1, frameGroup);
      pass.setBindGroup(2, this.groups[name]);
      pass.dispatchWorkgroups(x, y);
      pass.end();
    };
    run('flag', wgX, wgY, timing && timing.writes('cull', 'begin'));
    run('scan', 1, 1, null);
    run('compact', wgX, wgY, timing && timing.writes('cull', 'end'));
  }

  /** Bind group entries for a renderer: the lists buffer and, for bucket b, the first list entry. */
  bucketBase(bucket) { return bucket * this.listCap; }

  /**
   * Read the lists, draw arguments and counters back (waits for the GPU).
   * @returns {Promise<{ counts: number[], lists: Uint32Array[], inFrustum: number, drawn: number, args: Uint32Array }>}
   */
  async readBack() {
    const dev = this.device;
    const listBytes = 3 * this.listCap * 4;
    const staging = dev.createBuffer({ size: 48 + 16 + listBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = dev.createCommandEncoder();
    enc.copyBufferToBuffer(this.buf.args, 0, staging, 0, 48);
    enc.copyBufferToBuffer(this.buf.stats, 0, staging, 48, 16);
    enc.copyBufferToBuffer(this.buf.lists, 0, staging, 64, listBytes);
    dev.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const all = new Uint32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    staging.destroy();
    const args = all.slice(0, 12);
    const counts = [args[1], args[5], args[9]];
    const lists = counts.map((n, b) => all.slice(16 + b * this.listCap, 16 + b * this.listCap + n));
    return { counts, lists, inFrustum: all[12], drawn: all[13], args };
  }

  /** Ask for the counters without stalling: at most one request in flight; the result lands in `this.stats`. */
  pollStats(encoder) {
    if (this._pending || this.numWork === 0) return;
    this._pending = true;
    this._staging ||= this.device.createBuffer({ label: 'cull stats readback', size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const staging = this._staging;
    encoder.copyBufferToBuffer(this.buf.stats, 0, staging, 0, 16);
    this._after = () => {
      staging.mapAsync(GPUMapMode.READ).then(() => {
        const v = new Uint32Array(staging.getMappedRange().slice(0));
        staging.unmap();
        this.stats = { inFrustum: v[0], drawn: v[1], total: this.numWork };
        this._pending = false;
      }, () => { this._pending = false; });
    };
  }

  /** Call right after the submit that holds a `pollStats` copy. */
  afterSubmit() {
    if (this._after) { const f = this._after; this._after = null; f(); }
  }

  dispose() {
    if (this.buf) for (const b of Object.values(this.buf)) b.destroy();
    if (this._staging) this._staging.destroy();
    this.buf = null;
    this._staging = null;
  }
}
