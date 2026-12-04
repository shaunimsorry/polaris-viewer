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

// The scene core: slot tables, the geometry pool and the loading of a model into them.
// A file is applied as "a diff against an empty scene": it allocates slots and pool ranges,
// fills the tables on the CPU, writes them once, and runs the cluster bounds pass. The same
// tables take later edits (free lists and range allocators) but only show/hide is exposed
// in stage 1.
//
// GPU layout (draw-design section 9): geometry pool pages and the tables nodes, prims, items,
// materials, clusters and work, bound read-only in group 0 for the vertex stage, and as a
// second group for the cull pass. The GLB's BIN goes into the pool as it is; only what the
// GPU cannot read in place is converted on the CPU (8-bit indices, triangle strips and fans,
// unaligned, sparse or non-float data).
//
// Vertex attributes other than POSITION (normal, tangent, texture coordinates, colour, joints, weights) are read in
// place the same way. The prims table holds, after the prim records, attribute rows: a prim record's `attrSlot` is
// the slot of its first row, `fmt` bits 8..15 its attribute count and bits 16..20 the presence mask of the five common
// attributes (whose records come first); a row is a slot with two 16-byte records (semantic and set, format, pool page,
// byte offset, byte stride). The layout is documented in the `attrs` section of
// src/core/wgsl/scene.wgsl, which reads it.

import { GeometryPool } from './pool.js';
import { SlotTable } from './tables.js';
import { buildGraph, coreBox, totals } from './scenegraph.js';
import { fileCameras } from './camera.js';
import { readAccessor, readAccessorFloat } from './gltf.js';
import { ClusterBounds, CLUSTER_TRIANGLES, CLUSTER_SLOTS, CANON_ROW_BYTES, clusterCount } from './clusters.js';
export { section, poolSection, composeShader } from './shadertext.js';
import { binBytes, binReady, binDone } from './binstream.js';
import { isBroken } from './testhooks.js';
import { checkStorageBuffer, storageBufferLimit } from './limits.js';

// TEST_* bits are for planted breaks only (tests/attrs.test.js): src/core/scene.js sets them under the test harness and
// never otherwise, and worldNormal in scene.wgsl reads them. They sit at the top of the word, away from the flags above.
export const NODE_FLAG = { VISIBLE: 1, MIRRORED: 2, SELECTED: 4, HIGHLIGHT: 8, COLOUR: 16, TEST_PLAIN_NORMAL: 1 << 30, TEST_NO_MIRROR_SIGN: 0x80000000 };
export const STRIDES = { nodes: 64, prims: 32, items: 16, materials: 64, clusters: 48, work: 8 };
const TABLE_BINDING = { nodes: 4, prims: 5, items: 6, materials: 7, clusters: 8, work: 9 };
const SLICE = 64 * 1024 * 1024;
const STREAM_SLICE = 32 * 1024 * 1024; // a BIN that is still being read goes up in pieces, each as soon as it is in
const STREAM_ENTRY_BYTES = CLUSTER_SLOTS * 4; // the index stream (vertex reuse) holds 384 u32 indices per work item
const MAX_INDEXED_WORK = Math.floor(0xffffffff / CLUSTER_SLOTS); // the largest index, numWork * 384 - 1, must stay below 0xffffffff (the restart value)
const NO_ATTR = 0xffffffff;
const MAX_ATTRS = 255; // `fmt` bits 8..15
const FMT_TEST_TIGHT = 0x80000000; // test-only bit of `fmt` (FMT_TEST_TIGHT_FAST in scene.wgsl): set by a planted break, never in production
const MASK_ORDER = ['1:0', '2:0', '3:0', '3:1', '4:0']; // NORMAL, TANGENT, TEXCOORD_0, TEXCOORD_1, COLOR_0: the bits 0..4 of the presence mask (`fmt` bits 16..20)
/** The place of an attribute among the five of the presence mask (its bit), or MASK_ORDER.length for any other. */
const maskRank = (a) => { const k = MASK_ORDER.indexOf(`${a.sem}:${a.set}`); return k < 0 ? MASK_ORDER.length : k; };
const ATTRIBUTE_NAME = /^(NORMAL|TANGENT)$|^(TEXCOORD|COLOR)_(0|[1-9]\d*)$/; // the attributes that are read
const SEMANTICS = { NORMAL: 1, TANGENT: 2, TEXCOORD: 3, COLOR: 4 }; // the ids of the `attrs` section (5 and 6 are kept for JOINTS and WEIGHTS: no job reads them yet)
/** maskRank of an attribute by its glTF name (MASK_ORDER.length for a name that is not read). */
const nameRank = (name) => { const m = ATTRIBUTE_NAME.exec(name); return m ? maskRank({ sem: SEMANTICS[m[1] || m[2]], set: m[3] === undefined ? 0 : Number(m[3]) }) : MASK_ORDER.length; };
const SKIN_NOTE = 'JOINTS_n and WEIGHTS_n attributes are not read (no skinning yet)';
// glTF component type -> the code of an attribute record (0 float, 1 u8, 2 s8, 3 u16, 4 s16, 5 u32)
const COMPONENT_CODE = { 5126: 0, 5121: 1, 5120: 2, 5123: 3, 5122: 4, 5125: 5 };

/** Thrown by `untouchable` when a plan reads BIN bytes. */
const TOUCHED = new Error('the plan needs the BIN bytes');
/** Stands in for the BIN while a plan is made without the bytes: any use of it throws TOUCHED. */
const untouchable = new Proxy(Object.create(null), { get() { throw TOUCHED; }, has() { throw TOUCHED; } });

// ------------------------------------------------------------------------ helpers

const align16 = (n) => Math.ceil(n / 16) * 16;

/** A typed array as bytes. */
const bytesOf = (a) => new Uint8Array(a.buffer, a.byteOffset, a.byteLength);

/** Triangle list (vertex index values) of a strip or fan; `at(k)` gives vertex number k. */
function trianglesOf(mode, count, at) {
  const n = count - 2;
  const out = new Uint32Array(Math.max(0, n) * 3);
  for (let i = 0; i < n; i++) {
    if (mode === 5) {
      out[i * 3] = at(i);
      out[i * 3 + 1] = at(i % 2 === 0 ? i + 1 : i + 2);
      out[i * 3 + 2] = at(i % 2 === 0 ? i + 2 : i + 1);
    } else {
      out[i * 3] = at(i + 1);
      out[i * 3 + 1] = at(i + 2);
      out[i * 3 + 2] = at(0);
    }
  }
  return out;
}

/**
 * Cut the BIN into chunks that each fit one pool page, at bufferView boundaries. One chunk
 * when the whole BIN fits. Chunk starts are rounded down to 16 so that offsets in a chunk and
 * in its page agree modulo 16.
 */
export function planChunks(model, binLength, pageBytes) {
  if (binLength <= pageBytes) return [{ start: 0, end: binLength }];
  const views = model.bufferViews.filter((v) => model.buffers[v.buffer].glb).sort((a, b) => a.byteOffset - b.byteOffset);
  const chunks = [];
  let cur = null;
  for (const v of views) {
    const s = Math.floor(v.byteOffset / 16) * 16;
    const e = v.byteOffset + v.byteLength;
    if (e - s > pageBytes) throw new Error(`bufferView ${v.index} is ${v.byteLength} bytes; one geometry page holds ${pageBytes}`);
    if (cur && e - cur.start <= pageBytes) cur.end = Math.max(cur.end, e);
    else { cur = { start: s, end: e }; chunks.push(cur); }
  }
  return chunks;
}

/** The float copy of accessor `index`, read once per planning and shared by every primitive that uses the accessor. */
function convertOnce(model, converted, index, bin) {
  if (!converted.has(index)) converted.set(index, readAccessorFloat(model, index, bin));
  return converted.get(index);
}

// ------------------------------------------------------------------------- Scene

/**
 * What every scene of one device shares: the layouts, the compiled bounds pass and the dummy buffer. One object is
 * made for the first scene and handed on, as it is, to every scene made beside it (a reload builds the next version of
 * the file into a second scene), so a device-level field added here reaches all of them and no scene copies fields by
 * hand. `owner` is the scene that frees it.
 */
export class SharedResources {
  /** @param {GPUDevice} device @param {{ shaders: { scene: string, bounds: string }, pageBytes?: number, maxPages?: number }} opts */
  constructor(device, opts = {}) {
    const lim = device.limits || {};
    const vertexStorage = lim.maxStorageBuffersInVertexStage ?? lim.maxStorageBuffersPerShaderStage ?? 8;
    // vertex stage: pool pages + 6 tables + the cull's list (group 2) must fit
    if (vertexStorage < 8) throw new Error(`this GPU allows ${vertexStorage} storage buffers in the vertex stage; the viewer needs 8`);
    this.device = device;
    this.pages = Math.max(1, Math.min(opts.maxPages || 4, vertexStorage - 7));
    this.pageBytes = opts.pageBytes;
    this.shaders = opts.shaders;
    // The canonical table (vertex reuse) is built at load only when asked for (`sceneOptions.canonTable: true`): by default a load makes no table and no
    // stream, costs no memory or time for them, and the Cullers draw non-indexed. Planted break: the table is built by default.
    this.canonTable = opts.canonTable === true || isBroken('reuse-table-default-on');
    this.onReuseOff = typeof opts.onReuseOff === 'function' ? opts.onReuseOff : null; // told, once per load, why a file is drawn non-indexed with the table on
    this.dummy = device.createBuffer({ label: 'pool dummy', size: 16, usage: GPUBufferUsage.STORAGE });
    this.bounds = new ClusterBounds(device, opts.shaders, { canon: this.canonTable });
    this.owner = null;
    const ro = (binding, visibility) => ({ binding, visibility, buffer: { type: 'read-only-storage' } });
    const renderEntries = [];
    for (let i = 0; i < this.pages; i++) renderEntries.push(ro(i, GPUShaderStage.VERTEX));
    for (const name of Object.keys(TABLE_BINDING)) renderEntries.push(ro(TABLE_BINDING[name], GPUShaderStage.VERTEX));
    /** Group 0 of render pipelines. */
    this.renderLayout = device.createBindGroupLayout({ label: 'scene (render)', entries: renderEntries });
    /** Group 0 of the cull passes: work, clusters, items, nodes, materials at bindings 0..4. */
    // (a compute stage keeps to 8 storage buffers: this layout's 5 and the 3 of a flag pass's own group. The canonical table and the index
    // stream are not here: the index pass has a layout of its own, in cull.js. Planted break: the table is a sixth entry, as the design first had it.)
    this.cullLayout = device.createBindGroupLayout({
      label: 'scene (cull)',
      entries: [0, 1, 2, 3, 4, ...(isBroken('reuse-layout-over-budget') ? [5] : [])].map((b) => ro(b, GPUShaderStage.COMPUTE)),
    });
  }

  dispose() {
    this.dummy.destroy();
    this.bounds.dispose();
  }
}

export class Scene {
  /**
   * @param {GPUDevice} device
   * @param {{ shaders: { scene: string, bounds: string }, pageBytes?: number, maxPages?: number }} opts
   * @param {SharedResources} [shared] the first scene's shared resources, for a scene made beside it (see `sibling`)
   */
  constructor(device, opts = {}, shared = null) {
    this.device = device;
    this.shared = shared || new SharedResources(device, opts);
    if (!this.shared.owner) this.shared.owner = this; // a scene made beside another one is not the owner until it is handed over to
    this._createStorage();
  }

  // the shared pieces, under the names the rest of the engine uses
  get pages() { return this.shared.pages; }
  get pageBytes() { return this.shared.pageBytes; }
  get shaders() { return this.shared.shaders; }
  get dummy() { return this.shared.dummy; }
  get bounds() { return this.shared.bounds; }
  get renderLayout() { return this.shared.renderLayout; }
  get cullLayout() { return this.shared.cullLayout; }

  /**
   * An empty scene that shares this one's resources (layouts, pipelines, dummy buffer), to load the next version of
   * the file into while this one is still drawn. Hand it over with `handOver` once it is the one drawn.
   */
  sibling() {
    if (isBroken('sibling-copies-shared-fields')) { // planted break: the sibling gets a copy of the fields known today, not the shared object
      const { device, pages, pageBytes, shaders, dummy, bounds, renderLayout, cullLayout, owner } = this.shared;
      return new Scene(device, {}, { device, pages, pageBytes, shaders, dummy, bounds, renderLayout, cullLayout, owner, dispose() {} });
    }
    return new Scene(this.device, {}, this.shared);
  }

  /** `next` replaces this scene: it takes over the shared resources, whose last owner destroys them in `dispose`. */
  handOver(next) {
    if (this.shared.owner === this) this.shared.owner = next;
  }

  _createStorage() {
    this.pool = new GeometryPool(this.device, { pageBytes: this.pageBytes, maxPages: this.pages });
    this.tables = {};
    try {
      for (const name of Object.keys(STRIDES)) this.tables[name] = new SlotTable(this.device, { name, stride: STRIDES[name] });
    } catch (e) { // a table that could not be made (no memory): the ones made before it are freed, not lost
      for (const t of Object.values(this.tables)) t.dispose();
      throw e;
    }
    this.graph = null;
    this.model = null;
    this.info = null;
    this.nodeSlot = null;
    this.primSlots = [];
    /**
     * Vertex reuse: `canon` is the canonical slot table (768 bytes per cluster slot, built at load), `stream` the index stream (1,536 bytes per
     * work item, made at load beside the table; one for the scene, written by every indexed Culler in turn), `writer` the Culler whose index
     * pass wrote it last (a Culler's `draws().index` is null when the writer is another). Null: no table (turned off, or it did not fit), the scene
     * is drawn non-indexed.
     */
    this.reuse = null;
    this._groups = { key: '', render: null, cull: null };
  }

  /** Throw away the loaded file (tables and pool) and start empty again; layouts and pipelines stay. */
  reset() {
    if (!isBroken('reset-keeps-buffers')) {
      for (const t of Object.values(this.tables)) t.dispose();
      this.pool.dispose();
    }
    const kept = isBroken('reuse-table-kept') ? this.reuse : null; // planted break: the table (and the stream) of the file that was open stays
    if (!kept) this._disposeReuse();
    this._createStorage();
    if (kept) this.reuse = kept;
  }

  /** Free the canonical table and the index stream. */
  _disposeReuse() {
    const r = this.reuse;
    if (!r) return;
    r.canon.destroy();
    if (r.stream) r.stream.destroy();
    this.reuse = null;
  }

  /** Compile what loading needs (the bounds pipeline). Call once before `load`. */
  async init() { await this.bounds.init(this.pages); }

  /** Page buffers padded to `n` entries with a dummy buffer, for a bind group of `n` pool bindings. */
  poolBuffers(n = this.pages) {
    const out = [];
    for (let i = 0; i < n; i++) out.push(i < this.pool.pages.length ? this.pool.pages[i].buffer : this.dummy);
    return out;
  }

  _versionKey() {
    return `${this.pool.version}|${Object.values(this.tables).map((t) => t.version).join(',')}`;
  }

  _groupsFresh() {
    const key = this._versionKey();
    if (this._groups.key === key) return this._groups;
    const t = this.tables;
    const buf = (b) => ({ buffer: b });
    const render = [];
    this.poolBuffers().forEach((b, i) => render.push({ binding: i, resource: buf(b) }));
    for (const name of Object.keys(TABLE_BINDING)) render.push({ binding: TABLE_BINDING[name], resource: buf(t[name].buffer) });
    this._groups = {
      key,
      render: this.device.createBindGroup({ label: 'scene (render)', layout: this.renderLayout, entries: render }),
      cull: this.device.createBindGroup({
        label: 'scene (cull)',
        layout: this.cullLayout,
        entries: ['work', 'clusters', 'items', 'nodes', 'materials', ...(isBroken('reuse-layout-over-budget') ? ['work'] : [])].map((name, i) => ({ binding: i, resource: buf(t[name].buffer) })),
      }),
    };
    return this._groups;
  }

  renderBindGroup() { return this._groupsFresh().render; }
  cullBindGroup() { return this._groupsFresh().cull; }

  /** Number of work items (what the cull walks). */
  get numWork() { return this.info ? this.info.work : 0; }

  /** Write every table's dirty ranges. */
  flush() {
    let bytes = 0;
    for (const t of Object.values(this.tables)) bytes += t.flush();
    return bytes;
  }

  /** Show or hide a node (and, by default, everything below it). @returns {number} nodes changed */
  setVisible(nodeIndex, visible, { subtree = true } = {}) {
    if (isBroken('hidden-flag-ignored')) return 0;
    const stack = [nodeIndex];
    let n = 0;
    while (stack.length) {
      const i = stack.pop();
      const slot = this.nodeSlot[i];
      if (slot >= 0) {
        const at = slot * (STRIDES.nodes / 4) + 12;
        const f = this.tables.nodes.u32[at];
        this.tables.nodes.u32[at] = visible ? f | NODE_FLAG.VISIBLE : f & ~NODE_FLAG.VISIBLE;
        this.tables.nodes.mark(slot);
        n++;
      }
      if (subtree) for (const c of this.model.nodes[i].children) stack.push(c);
    }
    return n;
  }

  /**
   * Apply a loaded model to the (empty) scene.
   * @param {object} model from buildModel
   * @param {Uint8Array | null} bin the BIN chunk bytes
   * @param {{ onPhase?: (name: string, ms: number) => void }} [opts]
   * @returns {Promise<object>} the scene info (counts, core box, cameras, skipped shapes)
   */
  async load(model, bin, opts = {}) {
    const mark = (name, t0) => { if (opts.onPhase) opts.onPhase(name, performance.now() - t0); };
    const T = this.tables;
    let t0 = performance.now();
    this.model = model;
    const graph = buildGraph(model);
    this.graph = graph;

    // ---- primitives that can be drawn, one record per (mesh, primitive) used by a live node
    const stream = bin && typeof bin.ready === 'function' ? bin : null; // a BIN still being read (src/core/binstream.js)
    const usedMeshes = new Set();
    for (const i of graph.order) if (model.nodes[i].mesh >= 0) usedMeshes.add(model.nodes[i].mesh);
    const planAll = (planBin) => {
      const skipped = [];
      const primKey = new Map();
      const plans = []; // one per prim slot
      const converted = new Map(); // accessor index -> its float copy, made once however many primitives use the accessor
      for (const m of usedMeshes) {
        model.meshes[m].primitives.forEach((p, k) => {
          const plan = this._planPrimitive(model, planBin, p, m, k, skipped, converted);
          if (plan === null) return;
          primKey.set(`${m}:${k}`, plans.length);
          plans.push(plan);
        });
      }
      return { skipped, primKey, plans };
    };
    let planned;
    if (stream) {
      // Plan without the bytes. A primitive that has to be read or converted on the CPU touches them, and
      // then the whole BIN is waited for and the plan made again; the usual file never does, so the
      // upload below starts while the rest is still being read.
      try {
        planned = planAll(isBroken('binstream-plans-early') ? stream.bytes : untouchable); // planted break: the plan reads bytes that are not there yet
      } catch (e) {
        if (e !== TOUCHED) throw e;
        await stream.done;
        planned = planAll(stream.bytes);
      }
    } else planned = planAll(bin);
    const { skipped, primKey, plans } = planned;
    bin = binBytes(bin);

    // ---- the pool: the BIN as it is, then converted data
    const binLength = bin ? bin.length : 0;
    const chunks = binLength > 0 ? planChunks(model, binLength, this.pool.pageBytes) : [];
    let convBytes = 0;
    const counted = new Set(); // a copy shared by several primitives is counted, and placed, once
    for (const p of plans) {
      for (const d of [p.posData, p.idxData, ...p.attrs.map((a) => a.data)]) {
        if (d && !counted.has(d)) { counted.add(d); convBytes += align16(d.byteLength); }
      }
    }
    const chunkBytes = chunks.reduce((n, c) => n + align16(c.end - Math.floor(c.start / 16) * 16), 0);
    if (chunks.length === 1 && this.pool.pages.length === 0 && chunkBytes + convBytes <= this.pool.pageBytes) {
      // everything in one page, with a little room; the room never makes the page bigger than a page can be
      const want = chunkBytes + convBytes + 4096;
      this.pool.addPage(isBroken('pool-first-page-unclamped') ? want : Math.min(want, this.pool.pageBytes));
    }
    for (const c of chunks) {
      const start = Math.floor(c.start / 16) * 16;
      c.alloc = this.pool.alloc(c.end - start);
      c.start = start;
    }
    const where = (binOffset) => { // the chunk holding a BIN byte offset -> { page, byte } of that offset in the pool
      for (const c of chunks) if (binOffset >= c.start && binOffset < c.end) return { page: c.alloc.page, byte: c.alloc.offset + (isBroken('pool-chunk-offset-ignored') ? 0 : binOffset - c.start) };
      throw new Error(`BIN offset ${binOffset} is outside every pool chunk`);
    };
    let convLeft = convBytes; // converted bytes not yet placed: a new page for them is made that big
    const placedAt = new Map(); // converted data -> the range it was placed in
    const place = (data) => { // converted data: its own range, padded to a multiple of 4 bytes for writeBuffer
      if (placedAt.has(data) && !isBroken('attr-convert-per-prim')) return placedAt.get(data); // planted break: every primitive gets its own copy
      const r = this.pool.alloc(data.byteLength, convLeft);
      placedAt.set(data, r);
      convLeft -= align16(data.byteLength);
      const bytes = new Uint8Array(Math.ceil(data.byteLength / 4) * 4);
      bytes.set(bytesOf(data));
      this.pool.write(r.page, r.offset, bytes);
      return r;
    };
    mark('plan', t0);

    t0 = performance.now();
    // upload the BIN in slices; wait now and then so staging memory stays bounded
    let sinceWait = 0;
    const slice = stream ? STREAM_SLICE : SLICE;
    for (const c of chunks) {
      for (let at = c.start; at < c.end; at += slice) {
        const end = Math.min(c.end, at + slice);
        await binReady(stream, Math.min(end, bin.length)); // a slice goes up when it has been read
        const part = bin.subarray(at, Math.min(end, bin.length));
        const padded = part.byteLength % 4 === 0 ? part : (() => { const p = new Uint8Array(Math.ceil(part.byteLength / 4) * 4); p.set(part); return p; })();
        this.pool.write(c.alloc.page, c.alloc.offset + (at - c.start), padded);
        if (++sinceWait >= 2) { await this.device.queue.onSubmittedWorkDone(); sinceWait = 0; }
      }
    }
    await binDone(stream); // all of it has been read (the slices above covered it, unless the BIN has bytes no chunk holds)
    await this.device.queue.onSubmittedWorkDone();
    mark('binUpload', t0);
    t0 = performance.now();

    // ---- prim records
    let attrRows = 0; // attribute rows (two records each) after the prim records
    for (const p of plans) attrRows += Math.ceil(p.attrs.length / 2);
    const primSlot0 = T.prims.alloc((plans.length || 1) + attrRows);
    let rowSlot = primSlot0 + (plans.length || 1);
    const rowPacked = isBroken('attr-row-offset'); // planted break: every attribute row of a primitive goes to its first slot
    plans.forEach((p, s) => {
      let posPage; let posByte; let posStride;
      if (p.posData) { const r = place(p.posData); posPage = r.page; posByte = r.offset; posStride = 3; }
      else { const w = where(p.posOffset); posPage = w.page; posByte = w.byte; posStride = p.posStrideBytes / 4; }
      let idxPage = 0; let idxByte = 0; let kind = 0;
      if (p.idxData) { const r = place(p.idxData); idxPage = r.page; idxByte = r.offset; kind = p.idxData.BYTES_PER_ELEMENT === 2 ? 1 : 2; }
      else if (p.idxOffset >= 0) { const w = where(p.idxOffset); idxPage = w.page; idxByte = w.byte; kind = p.idxComponent === 5123 ? 1 : 2; }
      const u = T.prims.u32;
      const at = (primSlot0 + s) * 8;
      u[at] = (posPage & 0xffff) | (idxPage << 16);
      u[at + 1] = posByte / 4;
      u[at + 2] = posStride;
      u[at + 3] = idxByte;
      u[at + 4] = p.count;
      let mask = 0;
      for (const a of p.attrs) { const k = MASK_ORDER.indexOf(`${a.sem}:${a.set}`); if (k >= 0) mask |= 1 << k; }
      if (isBroken('attr-mask-mismatch')) mask &= ~4; // planted break: the mask does not have TEXCOORD_0
      u[at + 5] = (kind | (p.mode << 2) | (p.attrs.length << 8) | (mask << 16) | (isBroken('attr-fastpath-stride') ? FMT_TEST_TIGHT : 0)) >>> 0; // planted break: the fast path takes every float attribute to be tightly packed
      u[at + 6] = p.attrs.length > 0 ? rowSlot : NO_ATTR;
      u[at + 7] = p.material;
      p.slot = primSlot0 + s;
      p.attrs.forEach((a, i) => {
        let page; let byte; let stride;
        if (a.data) { const r = place(a.data); page = r.page; byte = r.offset; stride = isBroken('attr-converted-stride') ? 16 : a.ncomp * 4; } // planted break: converted data taken to be vec4
        else { const w = where(a.binOffset); page = w.page; byte = w.byte; stride = isBroken('attr-stride-ignored') ? a.elementBytes : a.strideBytes; } // planted break: the view's stride is not used
        const rec = (rowPacked ? rowSlot : rowSlot + (i >> 1)) * 8 + (i & 1) * 4;
        u[rec] = a.sem | (a.set << 8) | (a.code << 16) | ((a.norm && !isBroken('attr-unorm-scale') ? 1 : 0) << 19) | (a.ncomp << 20); // planted break: normalized integers are not scaled
        u[rec + 1] = page;
        u[rec + 2] = byte;
        u[rec + 3] = stride;
      });
      rowSlot += Math.ceil(p.attrs.length / 2);
    });
    T.prims.mark(primSlot0, (plans.length || 1) + attrRows);
    this.primSlots = plans.map((p) => p.slot);
    const prim = (m, k) => plans[primKey.get(`${m}:${k}`)];

    // ---- materials: one slot per glTF material plus a default
    const nMat = model.materials.length + 1;
    const mat0 = T.materials.alloc(nMat);
    for (let i = 0; i < nMat; i++) {
      const m = i < model.materials.length ? model.materials[i] : null;
      const f = T.materials.f32;
      const u = T.materials.u32;
      const at = (mat0 + i) * 16;
      const base = m ? m.pbrMetallicRoughness.baseColorFactor : [0.8, 0.8, 0.8, 1];
      f.set(base, at);
      f[at + 4] = m ? m.pbrMetallicRoughness.metallicFactor : 0;
      f[at + 5] = m ? m.pbrMetallicRoughness.roughnessFactor : 1;
      f[at + 6] = m ? m.alphaCutoff : 0.5;
      f[at + 7] = m && m.normalTexture ? m.normalTexture.scale : 1;
      if (m) f.set(m.emissiveFactor, at + 8);
      const alphaMode = m ? ['OPAQUE', 'MASK', 'BLEND'].indexOf(m.alphaMode) : 0;
      u[at + 11] = (m && m.doubleSided && !isBroken('double-sided-flag-not-set') ? 1 : 0) | (alphaMode << 1);
      u[at + 12] = u[at + 13] = u[at + 14] = 0xffffffff; // texture slots: none (reserved for the pbr renderer)
    }
    const defaultMaterial = mat0 + model.materials.length;

    // ---- nodes: one slot per live node
    const node0 = T.nodes.alloc(graph.order.length || 1);
    this.nodeSlot = new Int32Array(model.nodes.length).fill(-1);
    graph.order.forEach((i, k) => {
      const slot = node0 + k;
      this.nodeSlot[i] = slot;
      const m = graph.world.subarray(16 * i, 16 * i + 16);
      const f = T.nodes.f32;
      const at = slot * 16;
      f.set([m[0], m[4], m[8], m[12], m[1], m[5], m[9], m[13], m[2], m[6], m[10], m[14]], at);
      T.nodes.u32[at + 12] = NODE_FLAG.VISIBLE | (graph.mirrored[i] && !isBroken('mirror-flag-not-set') ? NODE_FLAG.MIRRORED : 0)
        | (isBroken('normal-plain-matrix') ? NODE_FLAG.TEST_PLAIN_NORMAL : 0) | (isBroken('normal-mirror-sign') ? NODE_FLAG.TEST_NO_MIRROR_SIGN : 0); // planted breaks of worldNormal (scene.wgsl)
      T.nodes.u32[at + 13] = slot;
    });

    // ---- items: one per (live mesh node, drawable primitive)
    const itemList = [];
    for (const i of graph.order) {
      const mesh = model.nodes[i].mesh;
      if (mesh < 0) continue;
      model.meshes[mesh].primitives.forEach((p, k) => {
        if (primKey.has(`${mesh}:${k}`)) itemList.push({ node: i, plan: prim(mesh, k) });
      });
    }
    const item0 = itemList.length ? T.items.alloc(itemList.length) : 0;
    itemList.forEach(({ node, plan }, k) => {
      const at = (item0 + k) * 4;
      const u = T.items.u32;
      u[at] = this.nodeSlot[node];
      u[at + 1] = plan.slot;
      u[at + 2] = plan.material >= 0 ? mat0 + plan.material : defaultMaterial;
      u[at + 3] = 1;
    });
    // prim records keep the glTF material index until here; the item holds the slot
    plans.forEach((p) => { T.prims.u32[p.slot * 8 + 7] = p.material >= 0 ? mat0 + p.material : defaultMaterial; });

    mark('tables', t0);
    // ---- upload: tables, then wait for the GPU
    t0 = performance.now();
    this.flush();
    await this.device.queue.onSubmittedWorkDone();
    mark('upload', t0);

    // ---- clusters and work items
    t0 = performance.now();
    let nClusters = 0;
    for (const p of plans) nClusters += clusterCount(p.triangles);
    const cl0 = nClusters ? T.clusters.alloc(nClusters) : 0;
    let at = cl0;
    for (const p of plans) {
      p.cluster0 = at;
      p.clusters = clusterCount(p.triangles);
      for (let j = 0; j < p.clusters; j++, at++) {
        const w = at * 12;
        T.clusters.u32[w + 3] = j * CLUSTER_TRIANGLES * 3;
        T.clusters.u32[w + 7] = Math.min(CLUSTER_TRIANGLES, p.triangles - j * CLUSTER_TRIANGLES);
        T.clusters.u32[w + 8] = p.slot;
      }
    }
    let nWork = 0;
    for (const { plan } of itemList) nWork += plan.clusters;
    const work0 = nWork ? T.work.alloc(nWork) : 0;
    let wk = work0;
    itemList.forEach(({ plan }, k) => {
      for (let j = 0; j < plan.clusters; j++, wk++) {
        T.work.u32[wk * 2] = plan.cluster0 + j;
        T.work.u32[wk * 2 + 1] = item0 + k;
      }
    });
    this.flush();
    if (nClusters) {
      await this._planReuse(cl0 + nClusters, nWork);
      await this.bounds.run(this, cl0, nClusters, this.reuse ? this.reuse.canon : null); // the boxes and the canonical table, one submit
    }
    mark('clusters', t0);

    const box = coreBox(model, graph);
    const tot = totals(model, graph);
    this.info = {
      nodes: graph.order.length,
      items: itemList.length,
      prims: plans.length,
      attrRows, // attribute rows after the prim records: the prims table's used slots are prims + attrRows
      materials: nMat,
      clusters: nClusters,
      work: nWork,
      triangles: itemList.reduce((n, { plan }) => n + plan.triangles, 0),
      uniqueTriangles: plans.reduce((n, p) => n + p.triangles, 0),
      firstCluster: cl0,
      firstWork: work0,
      firstItem: item0,
      firstNode: node0,
      pool: { pages: this.pool.pages.length, bytes: this.pool.totalBytes, used: this.pool.usedBytes },
      box,
      cameras: fileCameras(model, graph),
      skipped,
      totals: tot,
    };
    return this.info;
  }

  /**
   * Vertex reuse: make the canonical table for cluster slots [0, `slots`) and the index stream of `numWork` work items when both fit a storage
   * binding and the largest index stays below the restart value. When they do not, or when the GPU runs out of memory making them (an
   * out-of-memory scope of its own, inside the load's), there is no table (`reuse` stays null) and the scene is drawn non-indexed: this never throws.
   * A table that is already there (an earlier load into this scene) is replaced.
   */
  async _planReuse(slots, numWork) {
    this._disposeReuse();
    if (this.shared.canonTable !== true && !isBroken('reuse-table-option-ignored')) return; // planted break: the option to build no table is not read
    const canonBytes = slots * CANON_ROW_BYTES;
    const streamBytes = numWork * STREAM_ENTRY_BYTES;
    if (isBroken('reuse-guard-throws')) { // planted break: a table or stream that does not fit fails the load
      checkStorageBuffer(this.device, canonBytes, `the canonical slot table (${slots} clusters)`);
      checkStorageBuffer(this.device, streamBytes, `the index stream (${numWork} work items)`);
    }
    const limit = storageBufferLimit(this.device);
    if (canonBytes > limit || streamBytes > limit || numWork > this._maxIndexedWork()) {
      this._reuseOff(canonBytes > limit || streamBytes > limit ? 'its table or stream does not fit a storage buffer' : 'it has too many work items');
      return;
    }
    // Both buffers are made inside a scope of their own: a buffer the GPU had no memory for is invalid, and a stream that is invalid would blank every
    // later frame (the index pass would make the frame's encoder invalid). The scene then goes without reuse; the load goes on.
    const dev = this.device;
    let canon = null;
    let stream = null;
    let failed = false;
    dev.pushErrorScope('out-of-memory');
    try {
      canon = dev.createBuffer({ label: 'canonical slot table', size: Math.max(16, canonBytes), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      if (numWork > 0 && !isBroken('reuse-stream-lazy') && !isBroken('reuse-stream-outside-scope')) stream = this._makeStream(streamBytes); // planted break: the stream waits for the first indexed frame, outside any scope
    } catch { failed = true; }
    const error = await dev.popErrorScope();
    if (numWork > 0 && !stream && isBroken('reuse-stream-outside-scope')) stream = this._makeStream(streamBytes); // planted break: the stream is made after the scope is closed
    if ((error || failed) && !isBroken('reuse-oom-kept')) { // planted break: the error is looked at and ignored
      if (canon) canon.destroy();
      if (stream) stream.destroy();
      this._reuseOff('the GPU ran out of memory making its table and stream');
      return;
    }
    this.reuse = { canon, slots, stream, writer: null };
  }

  /** One notice line when a file falls back to non-indexed drawing (planted break: silent). */
  _reuseOff(reason) {
    if (this.shared.onReuseOff && !isBroken('reuse-fallback-silent')) this.shared.onReuseOff(`Vertex reuse is off for this file: ${reason}.`);
  }

  /** The most work items an index stream can hold: the largest index, numWork * 384 - 1, stays below the restart value (planted break: no limit). */
  _maxIndexedWork() { return isBroken('reuse-restart-guard-off') ? Infinity : MAX_INDEXED_WORK; }

  _makeStream(bytes) {
    return this.device.createBuffer({ label: 'index stream', size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDEX | GPUBufferUsage.COPY_SRC });
  }

  /**
   * An edit that adds clusters (draw-design section 5.3): `count` cluster records from slot `first` are in the table (flushed). Their boxes and their rows of the
   * canonical table are computed, the table growing first when it does not reach them. Waits for the GPU.
   */
  async addClusters(first, count) {
    const end = first + count;
    const r = this.reuse;
    if (r && end > r.slots) {
      const bytes = end * CANON_ROW_BYTES;
      if (bytes > storageBufferLimit(this.device) && !isBroken('reuse-table-grown-past-limit')) this._disposeReuse(); // no longer fits: the scene is drawn non-indexed from here (planted break: the table is grown anyway)
      else {
        const grown = this.device.createBuffer({ label: 'canonical slot table', size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
        const enc = this.device.createCommandEncoder();
        enc.copyBufferToBuffer(r.canon, 0, grown, 0, r.slots * CANON_ROW_BYTES);
        this.device.queue.submit([enc.finish()]);
        r.canon.destroy();
        r.canon = grown;
        r.slots = end;
      }
    }
    const table = this.reuse && !isBroken('reuse-edit-no-table') ? this.reuse.canon : null; // planted break: the new clusters get no row
    await this.bounds.run(this, first, count, table);
  }

  /**
   * The canonical table and the index stream, for a Culler's index pass: `{ canon, stream }`, or null when this scene is drawn non-indexed (no table, no
   * work, or the stream is too small or does not fit). The stream is made at load (`_planReuse`) and never made here.
   */
  indexStream() {
    const r = this.reuse;
    const numWork = this.numWork;
    if (!r || numWork === 0 || !r.stream) return null;
    const bytes = numWork * STREAM_ENTRY_BYTES;
    if (numWork > this._maxIndexedWork() || bytes > storageBufferLimit(this.device)) return null;
    if (r.stream.size < bytes) { // a job that grows `info.work` must remake the stream itself inside an out-of-memory scope (and reset `r.writer`); here the frame draws non-indexed
      if (!isBroken('reuse-stream-remade-midframe')) return null; // planted break: the stream is destroyed and made here, outside any scope, under an encoder that holds it
      r.stream.destroy();
      r.stream = this._makeStream(bytes);
      r.writer = null;
    }
    return r;
  }

  /** Decide how one primitive reaches the GPU: read in place from the BIN, or converted on the CPU. */
  _planPrimitive(model, bin, p, mesh, k, skipped, converted) {
    const where = `mesh ${mesh} primitive ${k}`;
    if (p.mode < 4) { skipped.push(`${where}: ${['points', 'lines', 'line loops', 'line strips'][p.mode]} are not drawn yet`); return null; }
    if (p.attributes.POSITION === undefined) { skipped.push(`${where}: no POSITION`); return null; }
    if (p.usableCount === 0) { skipped.push(`${where}: no complete triangle`); return null; }
    const pos = model.accessors[p.attributes.POSITION];
    const inBin = (a) => a.bufferView >= 0 && a.sparse === null && a.aligned && model.buffers[model.bufferViews[a.bufferView].buffer].glb;
    const plan = { mode: 4, material: p.material, posData: null, posOffset: 0, posStrideBytes: 0, idxData: null, idxOffset: -1, idxComponent: 0, count: 0, triangles: 0, attrs: [] };
    if (inBin(pos) && pos.componentType === 5126 && bin) {
      plan.posOffset = pos.bufferOffset;
      plan.posStrideBytes = pos.byteStride;
    } else {
      plan.posData = convertOnce(model, converted, pos.index, bin);
    }
    plan.attrs = this._planAttributes(model, bin, p, inBin, skipped, where, converted);
    let indexOf = (i) => i; // vertex number of index number i
    let raw = null;
    if (p.indices >= 0) {
      const acc = model.accessors[p.indices];
      const direct = inBin(acc) && acc.byteStride === acc.componentSize && (acc.componentType === 5123 || acc.componentType === 5125) && bin;
      if (direct && p.mode === 4) {
        plan.idxOffset = acc.bufferOffset;
        plan.idxComponent = acc.componentType;
      } else {
        raw = readAccessor(model, acc.index, bin);
        indexOf = (i) => raw[i];
      }
    }
    const n = p.usableCount;
    if (p.mode === 4) {
      plan.count = n;
      plan.triangles = n / 3;
      if (raw) plan.idxData = raw.BYTES_PER_ELEMENT === 4 ? Uint32Array.from(raw.subarray(0, n)) : Uint16Array.from(raw.subarray(0, n));
    } else {
      plan.idxData = trianglesOf(p.mode, n, indexOf); // strips and fans become triangle lists
      plan.count = plan.idxData.length;
      plan.triangles = plan.idxData.length / 3;
    }
    plan.mode = 4;
    return plan;
  }

  /**
   * The attributes of a primitive other than POSITION that the GPU can be asked for: read in place from the BIN
   * (`binOffset`, `strideBytes`) when the accessor allows it, else converted to float on the CPU (`data`, which needs
   * the bytes, made once per accessor). NORMAL, TANGENT, TEXCOORD_n and COLOR_n are read. JOINTS_n and WEIGHTS_n are not
   * until a skinning job needs them (so they never make a streamed load wait for the whole BIN), morph targets are not,
   * and neither are application-specific attributes. Every attribute left out is named in `skipped`.
   */
  _planAttributes(model, bin, p, inBin, skipped, where, converted) {
    const out = [];
    const drop = (text) => { if (!isBroken('attr-drop-silent')) skipped.push(text); }; // planted break: attributes are left out without a word
    // the five attributes of the presence mask come first, in the order of MASK_ORDER (so do their records), the others after them in the file's order: a
    // primitive that lists more than MAX_ATTRS attributes loses the last of the others, never NORMAL
    const names = Object.keys(p.attributes);
    // planted breaks: the records stay in the file's order while the mask still says where they are (order-unsorted); the cap is applied in the
    // file's order, so NORMAL is dropped when 255 other attributes are listed before it, and what is kept is sorted after (cap-before-sort)
    if (!isBroken('attr-order-unsorted') && !isBroken('attr-cap-before-sort')) names.sort((x, y) => nameRank(x) - nameRank(y)); // Array.prototype.sort is stable
    for (const name of names) {
      if (name === 'POSITION') continue;
      if (/^(JOINTS|WEIGHTS)_(0|[1-9]\d*)$/.test(name)) { // one note for the file, however many primitives have them
        if (!skipped.includes(SKIN_NOTE)) drop(SKIN_NOTE);
        continue;
      }
      const m = ATTRIBUTE_NAME.exec(name);
      if (!m) { drop(`${where}: attribute ${name} is not read (not NORMAL, TANGENT, TEXCOORD_n or COLOR_n)`); continue; }
      const setNumber = m[3] === undefined ? 0 : Number(m[3]);
      if (setNumber > 255) { drop(`${where}: attribute ${name} is not read (set numbers go up to 255)`); continue; }
      if (out.length >= MAX_ATTRS) { drop(`${where}: attribute ${name} is not read (a primitive keeps ${MAX_ATTRS} attributes)`); continue; }
      const acc = model.accessors[p.attributes[name]];
      if (acc.numComponents > 4 || COMPONENT_CODE[acc.componentType] === undefined) { drop(`${where}: attribute ${name} is not read (${acc.type} of component type ${acc.componentType})`); continue; }
      const sem = SEMANTICS[m[1] || m[2]];
      const a = { sem, set: setNumber, ncomp: acc.numComponents, norm: acc.normalized, code: 0, binOffset: 0, strideBytes: 0, elementBytes: 0, data: null };
      if (inBin(acc) && bin) {
        a.code = COMPONENT_CODE[acc.componentType];
        a.binOffset = acc.bufferOffset;
        a.strideBytes = acc.byteStride;
        a.elementBytes = acc.elementSize;
      } else {
        a.data = convertOnce(model, converted, acc.index, bin); // normalized integers come out scaled, so the record says float
        a.norm = false;
      }
      out.push(a);
    }
    if (isBroken('attr-normal-invented') && !out.some((a) => a.sem === SEMANTICS.NORMAL)) { // planted break: a file without NORMAL gets one (of zeros)
      out.push({ sem: SEMANTICS.NORMAL, set: 0, ncomp: 3, norm: false, code: 0, binOffset: 0, strideBytes: 0, elementBytes: 0, data: new Float32Array(3 * p.vertexCount) });
    }
    if (isBroken('attr-cap-before-sort')) out.sort((x, y) => maskRank(x) - maskRank(y)); // planted break: sorted after the cap
    return out;
  }

  /** Free the tables and the pool of this scene (what a reload leaves behind), and nothing shared. */
  disposeStorage() {
    for (const t of Object.values(this.tables)) t.dispose();
    this.pool.dispose();
    if (!isBroken('reuse-table-kept')) this._disposeReuse(); // planted break: the table of a scene that is gone stays (see also `reset`)
  }

  dispose() {
    this.disposeStorage();
    if (this.shared.owner !== this) return;
    this.shared.dispose();
  }
}
