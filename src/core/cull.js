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
// With occlusion (src/core/occlusion.js) the cull runs twice in a frame, each time as those three
// passes: phase 1 over the work items that were visible in the last frame, then, after the
// renderer drew them and the depth pyramid was built, phase 2 over all of them. Each phase has
// its own lists and arguments (`lists`, `args` and `lists2`, `args2`); the draws never use a
// first instance, so no optional device feature is needed.
//
// Vertex reuse (option `indexed`, off by default; team/notes/vertex-reuse-design.md): after each phase's compact an index pass of its own
// (timed `index`, `index2`) lays the indices of the listed work items end to end in the scene's index stream (work item * 384 + the
// cluster's canonical slot, from the table built at load), and writes the indexed draw arguments. `draws(phase).index` is
// `{ buffer, args, offset(bucket) }` when a renderer may draw indexed (`setIndexBuffer(buffer, 'uint32')`,
// `drawIndexedIndirect(args, offset(b))`), else null and it draws as before. The stream is one buffer per scene, shared by every Culler
// of the scene; each index pass makes its Culler the stream's last writer, and only the last writer's `draws().index` is not null:
// a Culler's draws are encoded before the next Culler's cull (shadow cascades: cull and draw one map, then the next). The index kernels are
// compiled, and the stream and table made, only when the scene is loaded with the table (`sceneOptions.canonTable`, the page option ?reuse=1).
//
//   const culler = new Culler(device, shaders, { occlusion: true });
//   await culler.init(scene, frameLayout);
//   culler.configure(scene.numWork);
//   culler.resize(width, height, samples, depthTexture);      // with occlusion
//   culler.encode(encoder, { scene, frameGroup, timing });    // no occlusion
//   culler.encodeFirst(...); culler.buildPyramid(...); culler.encodeSecond(...);   // with it
//   await culler.readBack();   // lists, counts and stats, for tests and the frame timer

import { composeShader } from './shadertext.js';
import { isBroken } from './testhooks.js';
import { checkStorageBuffer } from './limits.js';
import { Occlusion } from './occlusion.js';

/** Workgroups per dimension of a dispatch that every WebGPU device allows. */
export const MAX_DISPATCH = 65535;

const NO_OPTIONS = Object.freeze({});

export const BUCKETS = ['cull back, ccw front', 'cull back, cw front (mirrored)', 'no culling (double sided)'];

const INDEXED_ARGS_BYTES = 5 * 4; // one drawIndexedIndirect record
const INDEXED_PHASE_BYTES = BUCKETS.length * INDEXED_ARGS_BYTES;

export class Culler {
  /**
   * @param {GPUDevice} device
   * @param {{ scene: string, cull: string, occlusion?: string, pyramid?: string }} shaders WGSL texts
   * @param {{ occlusion?: boolean, role?: string, timingPrefix?: string }} [options] occlusion: two-phase culling against
   *   a depth pyramid (default true); role: 'probe' for the ground probe's culler (only a planted break looks at it);
   *   timingPrefix: put in front of the name of every pass this Culler times (`shadow0.` gives `shadow0.cull`), so that the
   *   times of a Culler made through `makeCuller` never replace the view's. Every other key is an option of the Culler
   *   (`this.options`): the frame sets the view's each frame from `renderer.cullOptions()`, and a made Culler gets the ones its
   *   maker gave (`makeCuller(o)`, `setOptions`). The routing bit of the material buckets (job J7b) is one of them.
   */
  constructor(device, shaders, { occlusion = true, role = 'view', timingPrefix = '', ...options } = {}) {
    this.device = device;
    this.role = role;
    this.timingPrefix = timingPrefix;
    this.options = options;
    this.shaders = shaders;
    this.occ = occlusion ? new Occlusion(device, shaders) : null;
    this.numWork = 0;
    this.numWorkgroups = 0;
    this.listCap = 0;
    this.dispatchWidth = MAX_DISPATCH; // workgroups per row of the 2D dispatch (tests make it small)
    this.countsSlackWords = 0; // extra words after the counts (tests look there for stray writes)
    this.version = 0; // changes when the buffers are replaced (bind groups must be rebuilt)
    this.frameIndex = 0;
    this.lastPoll = -Infinity; // time of the last counter request (performance.now)
    this.buf = null;
    this.ixBuf = null; // the index pass's own buffers (indexed args, dispatch size, per-phase info), made on the first indexed frame and kept through `configure`
    this._ixGroups = [null, null]; // bind groups of the index pass per phase, keyed on the buffers they hold
    this._ixReady = [false, false]; // per phase: this frame's index pass (or its clearing) wrote the indexed args
    this._ixScene = null; // the scene whose stream the last index pass wrote
    this.stats = { inFrustum: 0, drawn: 0, phase1: 0, phase2: 0, visible: 0, total: 0 };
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
    this._cullModule = module;
    this._cullHasTable = scene.shared && scene.shared.canonTable === true;
    // The index pass (`indexArgs`, `expand`) is compiled on the first `indexed` request (`_indexKernels`), so a Culler that never asks (the probe,
    // the picker) builds neither. Planted break: they are compiled here for every Culler of a scene that has the table.
    this.ixLayouts = null;
    this.pipelines = { flag, scan, compact, indexArgs: null, expand: null };
    if ((this._cullHasTable && isBroken('reuse-index-kernels-eager')) || isBroken('reuse-pipelines-always')) this._indexKernels();
    if (this.occ) await this.occ.init(scene, frameLayout);
  }

  /**
   * Compile the index pass on the first `indexed` request of this Culler: the layouts and the two kernels (`indexArgs` writes the indirect dispatch's
   * buffer, `expand` reads the indexed args and never holds that buffer: a buffer used as an indirect dispatch must not be writable storage in the same
   * dispatch; four and five storage buffers, the cull layout of the scene is not used). Made once; compiled in the frame that first asks.
   */
  _indexKernels() {
    if (this.pipelines.indexArgs) return;
    const dev = this.device;
    const rw = (binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } });
    const ro = (binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } });
    const uniform = (binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } });
    this.ixLayouts = {
      indexArgs: dev.createBindGroupLayout({ label: 'index args', entries: [ro(10), ro(11), rw(12), rw(13), uniform(14)] }),
      expand: dev.createBindGroupLayout({ label: 'index expand', entries: [ro(15), ro(16), ro(17), ro(18), rw(19), uniform(14)] }),
    };
    const make = (entry) => dev.createComputePipeline({
      label: `cull ${entry}`,
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.ixLayouts[entry]] }),
      compute: { module: this._cullModule, entryPoint: entry },
    });
    this.pipelines.indexArgs = make('indexArgs');
    this.pipelines.expand = make('expand');
  }

  /** The options for the frames that follow (replaces the ones before; none: `{}`). Read by `nextFlags`, so they act in the frame whose uniform is packed next. */
  setOptions(options) { this.options = options || NO_OPTIONS; }

  /** The timing the passes of this Culler write to: its own passes under their prefixed names (planted break: the view's names). */
  _timing(timing) {
    const prefix = isBroken('timing-names-collide') ? '' : this.timingPrefix;
    if (!timing || !prefix) return timing;
    if (!this._named || this._named.of !== timing || this._named.prefix !== prefix) {
      this._named = { of: timing, prefix, timing: { writes: (name, which) => timing.writes(prefix + name, which) } };
    }
    return this._named.timing;
  }

  /** True when this frame culls in two phases: occlusion is on, a file is loaded and the pyramid exists. */
  get twoPhase() { return this.occ !== null && this.numWork > 0 && this.occ.ready; }

  /** The depth texture was made again: a new pyramid, and no history. */
  resize(width, height, samples, depthTexture) {
    if (this.occ) this.occ.resize(width, height, samples, depthTexture);
  }

  /** (Re)allocate the working buffers for `numWork` work items. */
  configure(numWork) {
    const dev = this.device;
    const numWorkgroups = Math.max(1, Math.ceil(numWork / 64));
    const listCap = Math.max(1, numWork);
    checkStorageBuffer(dev, 3 * listCap * 4, `the cull lists (${numWork} work items)`); // before the old buffers go
    checkStorageBuffer(dev, numWorkgroups * 16 + this.countsSlackWords * 4, `the cull counts (${numWork} work items)`);
    // planted break: the history of the file that was open before survives the load (it is kept just that long)
    const keep = this.occ && this.buf && isBroken('occlusion-history-kept-on-reload') ? this.buf.flags : null;
    const keepCap = this.listCap;
    if (this.buf) for (const b of Object.values(this.buf)) if (b !== keep) b.destroy();
    this.numWork = numWork;
    this.numWorkgroups = numWorkgroups;
    this.listCap = listCap;
    const S = GPUBufferUsage.STORAGE;
    const make = (label, size, usage) => dev.createBuffer({ label, size: Math.max(16, size), usage });
    const buf = {
      // one word per work item for this frame's bucket; with occlusion a second half holds the visibility history
      flags: make('cull flags', this.listCap * 4 * (this.occ ? 2 : 1), S | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST),
      counts: make('cull counts', this.numWorkgroups * 16 + this.countsSlackWords * 4, S | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST),
      bases: make('cull bases', this.numWorkgroups * 16, S),
      lists: make('cull lists', 3 * this.listCap * 4, S | GPUBufferUsage.COPY_SRC),
      args: make('cull args', 48, S | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST),
      stats: make('cull stats', 16, S | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC),
    };
    if (this.occ) { // phase 2 has lists and arguments of its own
      buf.lists2 = make('cull lists 2', 3 * this.listCap * 4, S | GPUBufferUsage.COPY_SRC);
      buf.args2 = make('cull args 2', 48, S | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
    }
    this.buf = buf;
    const e = (layout, entries) => dev.createBindGroup({ layout, entries: entries.map(([binding, b]) => ({ binding, resource: { buffer: buf[b] } })) });
    this.groups = {
      flag: e(this.layouts.flag, [[0, 'flags'], [1, 'counts'], [5, 'stats']]),
      scan: e(this.layouts.scan, [[1, 'counts'], [2, 'bases'], [4, 'args']]),
      compact: e(this.layouts.compact, [[0, 'flags'], [2, 'bases'], [3, 'lists']]),
    };
    if (this.occ) {
      this.groups2 = {
        scan: e(this.layouts.scan, [[1, 'counts'], [2, 'bases'], [4, 'args2']]),
        compact: e(this.layouts.compact, [[0, 'flags'], [2, 'bases'], [3, 'lists2']]),
      };
      this.occ.configure();
      this._occGroup = null;
    }
    if (keep) {
      const enc = dev.createCommandEncoder();
      enc.copyBufferToBuffer(keep, keepCap * 4, buf.flags, listCap * 4, Math.min(keepCap, listCap) * 4);
      dev.queue.submit([enc.finish()]);
      keep.destroy();
    }
    this._ixGroups = [null, null]; // they hold the lists and arguments just replaced
    this._ixReady = [false, false];
    this._ixScene = null;
    this.lastPoll = -Infinity;
    this.stats = { inFrustum: 0, drawn: 0, phase1: 0, phase2: 0, visible: 0, total: numWork };
    this.version++;
  }

  /**
   * The flags word of the frame uniform: bit 0 = reversed within a workgroup, bit 1 = no workgroup
   * guard, bit 2 = a scan that ignores chunks, then the dispatch width from bit 3, and bits 24 to 26
   * for the occlusion phases, the buckets and the occlusion test (bits 24 to 30; all planted breaks
 * only; see cull.wgsl).
   */
  nextFlags() {
    const i = this.frameIndex++;
    let flags = 0;
    if (isBroken('cull-compaction-reversed')) flags |= 1;
    if (isBroken('cull-order-alternates') && (i & 1) === 1) flags |= 1;
    if (isBroken('cull-workgroup-guard-missing')) flags |= 2;
    if (isBroken('cull-scan-single-chunk')) flags |= 4;
    if (isBroken('occlusion-history-not-updated')) flags |= 1 << 24;
    if (isBroken('occlusion-phase1-ignores-hidden')) flags |= 1 << 25;
    if (isBroken('cull-buckets-collapsed')) flags |= 1 << 26;
    if (isBroken('occlusion-near-plane-ignored')) flags |= 1 << 27;
    if (isBroken('occlusion-level-too-fine')) flags |= 1 << 28;
    if (this.role === 'probe' && isBroken('probe-ignores-hidden')) flags |= 1 << 29;
    if (this.role === 'probe' && isBroken('probe-id-not-written')) flags |= 1 << 30;
    return flags | (this.dispatchWidth << 3);
  }

  /** Counts for the frame uniform. */
  uniformInfo() {
    return { numWork: this.numWork, numWorkgroups: this.numWorkgroups, listCap: this.listCap, flags: this.nextFlags() };
  }

  /**
   * Record the cull passes (no occlusion): every work item, one phase.
   * @param {{ scene: object, frameGroup: GPUBindGroup, timing?: object | null }} ctx
   */
  encode(enc, ctx) {
    enc.clearBuffer(this.buf.stats);
    this._resetIndexReady();
    if (this.numWork === 0) { enc.clearBuffer(this.buf.args); this._clearIndexArgs(enc, 0, 2); return; } // no work: both phases' records go
    this._phase(enc, ctx, this.pipelines.flag, this.groups, 'cull');
    if (!isBroken('reuse-one-phase-missing')) this._indexPass(enc, ctx, 0, this.buf.args, this.buf.lists, 'index'); // planted break: the one-phase path has no index pass
  }

  /** Phase 1 (occlusion): the work items that were visible in the last frame. Record before the first draw. */
  encodeFirst(enc, ctx) {
    enc.clearBuffer(this.buf.stats);
    this._resetIndexReady();
    this.occ.beginFrame(enc, this.buf, this.listCap);
    this._phase(enc, ctx, this.occ.pipelines.first, { ...this.groups, flag: this._occGroupFor() }, 'cull');
    this._indexPass(enc, ctx, 0, this.buf.args, this.buf.lists, 'index');
  }

  /** The depth pyramid, from the depth the first draw wrote. */
  buildPyramid(enc, timing = null) {
    this.occ.pyramid.encode(enc, this._timing(timing));
  }

  /** Phase 2 (occlusion): every work item against the pyramid; the lists hold the ones that were not drawn in phase 1. */
  encodeSecond(enc, ctx) {
    this._ixReady[1] = false;
    if (isBroken('occlusion-phase2-skipped')) { enc.clearBuffer(this.buf.args2); this._clearIndexArgs(enc, 1, 2); return; }
    this._phase(enc, ctx, this.occ.pipelines.second, { ...this.groups2, flag: this._occGroupFor() }, 'cull2');
    this._indexPass(enc, ctx, 1, this.buf.args2, this.buf.lists2, 'index2');
  }

  /** A new frame: no phase has an index pass yet (a frame that does not make one, because the option is off, must not offer last frame's). */
  _resetIndexReady() {
    if (!isBroken('reuse-ready-not-reset')) this._ixReady = [false, false]; // planted break: the flags of the last frame stay
  }

  /** Clear the indexed arguments of the phases [from, to) (0 is phase 1): every path that clears `args` clears these too, or last frame's records would draw over this frame's stream. */
  _clearIndexArgs(enc, from, to) {
    if (!this.ixBuf || isBroken('reuse-args-stale')) return; // planted break: they keep what the last indexed frame wrote
    enc.clearBuffer(this.ixBuf.iargs, from * INDEXED_PHASE_BYTES, (to - from) * INDEXED_PHASE_BYTES);
  }

  /**
   * The index pass of `phase` (0, or 1 after the second cull): when the option `indexed` is on and the scene has a table and room for a stream,
   * the phase's indexed draw arguments and its part of the stream, and this Culler becomes the stream's last writer.
   * @param {GPUBuffer} args the phase's cull arguments, `lists` its lists
   */
  _indexPass(enc, { scene, timing = null }, phase, args, lists, name) {
    const r = this.options.indexed && this._cullHasTable ? scene.indexStream() : null;
    if (!r) return;
    this._indexKernels();
    const dev = this.device;
    const L = this.ixLayouts;
    if (!this.ixBuf) {
      const S = GPUBufferUsage.STORAGE;
      this.ixBuf = {
        iargs: dev.createBuffer({ label: 'cull indexed args', size: 2 * INDEXED_PHASE_BYTES + 8, usage: S | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST }),
        dispatch: dev.createBuffer({ label: 'cull index dispatch', size: 16, usage: S | GPUBufferUsage.INDIRECT }),
        info: [0, 1].map((p) => dev.createBuffer({ label: `cull index info ${p + 1}`, size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })),
        infoKey: ['', ''],
      };
    }
    const ix = this.ixBuf;
    // phase, list capacity, dispatch width and the planted-break bits of cull.wgsl (written when they change)
    const bits = (isBroken('reuse-stream-unpacked') ? 1 : 0) | (isBroken('reuse-phase2-overwrites') ? 2 : 0) | (isBroken('reuse-expand-dispatch-1d') ? 4 : 0);
    const infoKey = `${this.listCap}:${this.dispatchWidth}:${bits}`;
    if (ix.infoKey[phase] !== infoKey) {
      dev.queue.writeBuffer(ix.info[phase], 0, new Uint32Array([phase, this.listCap, (this.dispatchWidth & 0xffff) | (bits << 16), 0]));
      ix.infoKey[phase] = infoKey;
    }
    // bind groups: keyed on every buffer they hold (the lists and arguments change with `configure`, the table and stream with the scene)
    const held = [scene.tables.work.buffer, r.canon, r.stream, lists, args, this.buf.args];
    let g = this._ixGroups[phase];
    if (!g || g.held.some((b, i) => b !== held[i])) {
      const e = (entries) => entries.map(([binding, buffer]) => ({ binding, resource: { buffer } }));
      g = {
        held,
        args: dev.createBindGroup({ layout: L.indexArgs, entries: e([[10, args], [11, this.buf.args], [12, ix.iargs], [13, ix.dispatch], [14, ix.info[phase]]]) }),
        expand: dev.createBindGroup({ layout: L.expand, entries: e([[15, held[0]], [16, r.canon], [17, lists], [18, ix.iargs], [19, r.stream], [14, ix.info[phase]]]) }),
      };
      this._ixGroups[phase] = g;
    }
    const writes = timing && this._timing(timing).writes(name, 'both');
    const pass = enc.beginComputePass({ label: `cull ${name}`, ...(writes ? { timestampWrites: writes } : {}) });
    pass.setPipeline(this.pipelines.indexArgs);
    pass.setBindGroup(0, g.args);
    pass.dispatchWorkgroups(1);
    pass.setPipeline(this.pipelines.expand);
    pass.setBindGroup(0, g.expand);
    pass.dispatchWorkgroupsIndirect(ix.dispatch, 0);
    pass.end();
    // The stamp is the scene's, not a phase's: another Culler that wrote the stream since this one's first index pass has overwritten the start of the
    // range of phase 1 (a made Culler between the view's two cull phases), so phase 1's indices are no longer this Culler's, whatever is stamped now.
    if (phase === 1 && r.writer !== this && !isBroken('reuse-phase1-stamp-ignored')) this._ixReady[0] = false; // planted break: phase 1 stays offered
    r.writer = this;
    this._ixScene = scene;
    this._ixReady[phase] = true;
  }

  /** What a renderer needs to draw `phase` (0 or 1) indexed, or null (no pass this frame, another Culler wrote the stream last, no stream). */
  _indexDraw(phase) {
    const r = this._ixScene && this._ixScene.reuse;
    if (!r || !r.stream || !this._ixReady[phase] || !this.ixBuf) return null;
    if (r.writer !== this && !isBroken('reuse-stream-stamp-ignored')) return null; // planted break: whoever wrote last, the draw is taken to be this Culler's
    return { buffer: r.stream, args: this.ixBuf.iargs, offset: (bucket) => (phase * BUCKETS.length + bucket) * INDEXED_ARGS_BYTES };
  }

  _occGroupFor() {
    const key = `${this.version}:${this.occ.version}`;
    if (!this._occGroup || this._occGroup.key !== key) this._occGroup = { key, group: this.occ.group(this.buf) };
    return this._occGroup.group;
  }

  /**
   * flag, scan and compact over all work items, as three dispatches of one pass (a dispatch sees the
   * writes of the one before); `name` is the timestamp name.
   */
  _phase(enc, { scene, frameGroup, timing = null }, flagPipeline, groups, name) {
    const wgX = Math.min(this.numWorkgroups, this.dispatchWidth);
    const wgY = Math.ceil(this.numWorkgroups / this.dispatchWidth);
    const writes = timing && this._timing(timing).writes(name, 'both');
    const pass = enc.beginComputePass({ label: `cull ${name}`, ...(writes ? { timestampWrites: writes } : {}) });
    pass.setBindGroup(0, scene.cullBindGroup());
    pass.setBindGroup(1, frameGroup);
    const run = (pipeline, group, x, y) => {
      pass.setPipeline(pipeline);
      pass.setBindGroup(2, group);
      pass.dispatchWorkgroups(x, y);
    };
    run(flagPipeline, groups.flag, wgX, wgY);
    run(this.pipelines.scan, groups.scan, 1, 1);
    run(this.pipelines.compact, groups.compact, wgX, wgY);
    pass.end();
  }

  /** Bind group entries for a renderer: the lists buffer and, for bucket b, the first list entry. */
  bucketBase(bucket) { return bucket * this.listCap; }

  /**
   * What a renderer draws for a phase (1: the only one without occlusion, or the first; 2: the second): lists, arguments, list capacity, and
   * `index`: null (draw with `args`, non-indexed, as before) or, with the option `indexed`, `{ buffer, args, offset(bucket) }` to draw indexed.
   */
  draws(phase) {
    if (phase === 2) return { lists: this.buf.lists2, args: this.buf.args2, listCap: this.listCap, index: this._indexDraw(1) };
    return { lists: this.buf.lists, args: this.buf.args, listCap: this.listCap, index: this._indexDraw(0) };
  }

  /**
   * The indexed draw arguments and the index stream as arrays (waits for the GPU), for tests: `args` holds 5 words per (phase, bucket), `stream` the
   * scene's whole stream; null before an index pass has run.
   * @returns {Promise<{ args: Uint32Array, stream: Uint32Array } | null>}
   */
  async readIndex() {
    const r = this._ixScene && this._ixScene.reuse;
    if (!r || !r.stream || !this.ixBuf) return null;
    const dev = this.device;
    const argBytes = 2 * INDEXED_PHASE_BYTES;
    const staging = dev.createBuffer({ size: argBytes + r.stream.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = dev.createCommandEncoder();
    enc.copyBufferToBuffer(this.ixBuf.iargs, 0, staging, 0, argBytes);
    enc.copyBufferToBuffer(r.stream, 0, staging, argBytes, r.stream.size);
    dev.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const all = new Uint32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    staging.destroy();
    return { args: all.slice(0, argBytes / 4), stream: all.slice(argBytes / 4) };
  }

  /**
   * Read the lists, draw arguments and counters back (waits for the GPU). `lists` and `counts`
   * hold both phases, the first phase's entries before the second's; `phases` has them apart.
   * @returns {Promise<{ counts: number[], lists: Uint32Array[], inFrustum: number, drawn: number, visible: number,
   *   args: Uint32Array, phases: { counts: number[], lists: Uint32Array[], drawn: number }[] }>}
   */
  async readBack() {
    const dev = this.device;
    const sets = this.occ ? 2 : 1;
    const listWords = 3 * this.listCap;
    // words: [args 12][args2 12][stats 4][lists][lists2]
    const staging = dev.createBuffer({ size: (28 + sets * listWords) * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = dev.createCommandEncoder();
    enc.copyBufferToBuffer(this.buf.args, 0, staging, 0, 48);
    if (this.occ) enc.copyBufferToBuffer(this.buf.args2, 0, staging, 48, 48);
    enc.copyBufferToBuffer(this.buf.stats, 0, staging, 96, 16);
    enc.copyBufferToBuffer(this.buf.lists, 0, staging, 112, listWords * 4);
    if (this.occ) enc.copyBufferToBuffer(this.buf.lists2, 0, staging, 112 + listWords * 4, listWords * 4);
    dev.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const all = new Uint32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    staging.destroy();
    const phases = [];
    for (let k = 0; k < 2; k++) {
      const args = all.slice(k * 12, k * 12 + 12);
      const counts = k < sets ? [args[1], args[5], args[9]] : [0, 0, 0];
      const lists = counts.map((n, b) => all.slice(28 + k * listWords + b * this.listCap, 28 + k * listWords + b * this.listCap + n));
      phases.push({ counts, lists, drawn: counts[0] + counts[1] + counts[2] });
    }
    const counts = [0, 1, 2].map((b) => phases[0].counts[b] + phases[1].counts[b]);
    const lists = [0, 1, 2].map((b) => {
      const joined = new Uint32Array(counts[b]);
      joined.set(phases[0].lists[b], 0);
      joined.set(phases[1].lists[b], phases[0].counts[b]);
      return joined;
    });
    return { counts, lists, inFrustum: all[24], drawn: phases[0].drawn + phases[1].drawn, visible: all[27], args: all.slice(0, 12), phases };
  }

  /** The visibility history, one word per work item: 1 = visible in the last frame (waits for the GPU). For tests. */
  async readHistory() {
    const dev = this.device;
    const bytes = Math.max(4, this.numWork * 4);
    const staging = dev.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = dev.createCommandEncoder();
    enc.copyBufferToBuffer(this.buf.flags, this.listCap * 4, staging, 0, bytes);
    dev.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const out = new Uint32Array(staging.getMappedRange().slice(0)).subarray(0, this.numWork);
    staging.unmap();
    staging.destroy();
    return out;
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
        this.stats = { inFrustum: v[0], drawn: v[1] + v[2], phase1: v[1], phase2: v[2], visible: v[3], total: this.numWork };
        this._pending = false;
      }, () => { this._pending = false; });
    };
  }

  /** Call right after the submit that holds a `pollStats` copy. */
  afterSubmit() {
    if (this._after) { const f = this._after; this._after = null; f(); }
  }

  dispose() {
    if (this.ixBuf) { this.ixBuf.iargs.destroy(); this.ixBuf.dispatch.destroy(); for (const b of this.ixBuf.info) b.destroy(); this.ixBuf = null; }
    if (this.buf) for (const b of Object.values(this.buf)) b.destroy();
    if (this._staging) this._staging.destroy();
    if (this.occ) this.occ.dispose();
    this.buf = null;
    this._staging = null;
  }
}
