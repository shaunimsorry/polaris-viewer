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

// The selection outline (view modes design, sections 6.1 and 6.2): a core pass after the renderer's last pass (`frame.addPass`), so it
// is there in every view mode and Flat's own passes are untouched. It costs nothing while nothing is selected: the pass encodes no
// command, and does not ask for the depth.
//
//   1. The work items of the selected objects (and of everything below a selected group) are listed on the CPU, from the per-item work
//      ranges of the scene, without a cull: the list is made again only when the selection or the scene changes.
//   2. They are drawn, vertex-pulled by the same `clusterVertex` as the picture, into a one-sample r8unorm mask, with a manual depth test
//      against sample 0 of the stored depth: the level written says active or other, in front or behind (src/core/wgsl/outline.wgsl).
//   3. A full-screen pass draws a line 2 pixels wide round the mask over the picture: light orange for the active object (the one
//      selected last), darker for the others, and fainter where the object is behind something.
//
//   const outline = createOutline(frame, selection);   // the pass is added at once; it draws once its pipelines are compiled (`await outline.ready`)
//   outline.stats();                                   // { workItems, truncated, gpuMs: { mask, edge } }
//   outline.dispose();                                 // takes the pass out and frees what it made
//
// A selection whose objects have more than MAX_OUTLINE_WORK work items (a group that is most of a huge scene) is outlined only in part
// (the active object in full, the others from the start of the list); `stats().truncated` says so.

import { composeShader, section } from './shadertext.js';
import { keyIndex } from './selection.js';
import { boxOfNodes, subtreeOf } from './objects.js';
import { isBroken } from './testhooks.js';

/** The most work items one outline draws. */
export const MAX_OUTLINE_WORK = 1 << 17;
export const MASK_FORMAT = 'r8unorm';
const SECTIONS = ['types', 'frame', 'pool', 'pull', 'bindings', 'vertex'];
const PARAM_FLAG_SKIP_DEPTH = 1; // outline.wgsl OUTLINE_SKIP_DEPTH

const RANGES = new WeakMap(); // a scene's node slot array -> { itemBase, firstItem, itemCount, workStart }

/**
 * Where each item's work items are: items are in the order of their nodes' slots' items, and a work item belongs to one item, the work
 * items of an item side by side, items in the same order. `firstItem[slot]` and `itemCount[slot]` give a node's items (table slots of the
 * items table), `workStart[item - itemBase]` the first work item of an item and `workStart[item - itemBase + 1]` the one after its last.
 * Made once per load.
 */
export function workRanges(scene) {
  const hit = RANGES.get(scene.nodeSlot);
  if (hit && hit.info === scene.info) return hit;
  const T = scene.tables;
  const info = scene.info;
  const slots = T.nodes.capacity;
  const firstItem = new Int32Array(slots).fill(-1);
  const itemCount = new Int32Array(slots);
  const itemBase = info.firstItem;
  const workStart = new Int32Array(info.items + 1);
  for (let i = itemBase; i < itemBase + info.items; i++) {
    const s = T.items.u32[i * 4];
    if (firstItem[s] < 0) firstItem[s] = i;
    itemCount[s]++;
  }
  const w0 = info.firstWork;
  for (let w = w0; w < w0 + info.work; w++) workStart[T.work.u32[w * 2 + 1] - itemBase + 1]++;
  workStart[0] = w0;
  for (let k = 1; k <= info.items; k++) workStart[k] += workStart[k - 1];
  const out = { info, itemBase, firstItem, itemCount, workStart };
  RANGES.set(scene.nodeSlot, out);
  return out;
}

/**
 * The work items to outline for the nodes (glTF node indices) `others` and `active`: `others` first, then `active`, each node once (a node
 * below a selected node is part of it). Nodes with nothing drawn add nothing.
 * @returns {{ list: Uint32Array, activeFrom: number, total: number, box: { min: number[], max: number[] } | null }} `total` is the number before the cap;
 *   `box` is the world box of everything listed (null when no mesh has bounds)
 */
export function outlineWork(scene, others, active) {
  const none = { list: new Uint32Array(0), activeFrom: 0, total: 0, box: null };
  if (!scene.info || !scene.nodeSlot || scene.info.work === 0) return none;
  const r = workRanges(scene);
  const seen = isBroken('outline-draws-nodes-twice') ? null : new Uint8Array(scene.model.nodes.length); // planted break: a node reached twice is listed twice
  const activeNodes = active === null ? [] : subtreeOf(scene, active, [], seen);
  const otherNodes = [];
  for (const n of others) subtreeOf(scene, n, otherNodes, seen);
  const span = (nodes) => {
    const out = []; // [first work item, one past the last] of each node's items together (they are side by side)
    let total = 0;
    for (const n of nodes) {
      const slot = scene.nodeSlot[n];
      if (slot < 0 || r.itemCount[slot] === 0) continue;
      const a = r.firstItem[slot] - r.itemBase;
      const lo = r.workStart[a];
      const hi = r.workStart[a + r.itemCount[slot]];
      if (hi > lo) { out.push(lo, hi); total += hi - lo; }
    }
    return { out, total };
  };
  const o = span(otherNodes);
  const a = span(activeNodes);
  const total = o.total + a.total;
  const activeCount = Math.min(a.total, MAX_OUTLINE_WORK);
  const otherCount = Math.min(o.total, MAX_OUTLINE_WORK - activeCount);
  const list = new Uint32Array(otherCount + activeCount);
  let at = 0;
  const fill = (ranges, limit) => {
    let left = limit;
    for (let k = 0; k < ranges.length && left > 0; k += 2) {
      const hi = Math.min(ranges[k + 1], ranges[k] + left);
      for (let w = ranges[k]; w < hi; w++) list[at++] = w;
      left -= hi - ranges[k];
    }
  };
  fill(o.out, otherCount);
  fill(a.out, activeCount);
  const boxes = [boxOfNodes(scene, otherNodes), boxOfNodes(scene, activeNodes)].filter((b) => b !== null);
  const box = boxes.length === 0 ? null : {
    min: [0, 1, 2].map((c) => Math.min(...boxes.map((b) => b.min[c]))),
    max: [0, 1, 2].map((c) => Math.max(...boxes.map((b) => b.max[c]))),
  };
  return { list, activeFrom: otherCount, total, box };
}

/** How far (pixels) the line reaches beyond the mask, and the margin the scissor rectangle keeps beyond the box (the box is projected from 8 corners in f32). */
const LINE_REACH = 2;
const SCISSOR_MARGIN = 4;

/**
 * The rectangle of the picture that the world box `box` can cover, widened by the reach of the line, in pixels, or null when the whole picture must
 * be looked at (no box, or a corner of it is at or behind the eye's plane, where the box has no bounded shadow on the screen).
 * @param {{ min: number[], max: number[] } | null} box @param {object} camera the view's Camera @param {{ width: number, height: number }} size
 */
export function screenRect(box, camera, size) {
  if (!box || !camera || isBroken('outline-scissor-ignored')) return null; // planted break: no scissor (the picture is the same, the cost is not)
  const aspect = size.width / size.height;
  const m = camera.projection(aspect);
  const eye = camera.eye;
  let x0 = Infinity; let y0 = Infinity; let x1 = -Infinity; let y1 = -Infinity;
  for (let k = 0; k < 8; k++) {
    const v = [(k & 1 ? box.max[0] : box.min[0]) - eye[0], (k & 2 ? box.max[1] : box.min[1]) - eye[1], (k & 4 ? box.max[2] : box.min[2]) - eye[2]];
    const w = m[3] * v[0] + m[7] * v[1] + m[11] * v[2];
    if (!(w > 1e-6)) return null;
    const x = (m[0] * v[0] + m[4] * v[1] + m[8] * v[2]) / w;
    const y = (m[1] * v[0] + m[5] * v[1] + m[9] * v[2]) / w;
    x0 = Math.min(x0, x); x1 = Math.max(x1, x);
    y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  const reach = LINE_REACH + SCISSOR_MARGIN;
  const px0 = Math.floor((x0 + 1) / 2 * size.width) - reach;
  const px1 = Math.ceil((x1 + 1) / 2 * size.width) + reach;
  const py0 = Math.floor((1 - y1) / 2 * size.height) - reach;
  const py1 = Math.ceil((1 - y0) / 2 * size.height) + reach;
  const x = Math.max(0, px0);
  const y = Math.max(0, py0);
  const w = Math.min(size.width, px1) - x;
  const h = Math.min(size.height, py1) - y;
  if (!(w > 0) || !(h > 0)) return { x: 0, y: 0, width: 1, height: 1 }; // the box is off the picture: nothing to look at (a scissor needs at least a pixel)
  return { x, y, width: w, height: h };
}

export class Outline {
  /**
   * @param {object} frame the Frame @param {object} selection the selection set (src/core/selection.js)
   */
  constructor(frame, selection) {
    this.frame = frame;
    this.selection = selection;
    this.device = frame.device;
    this.disposed = false;
    this.isReady = false;
    this._cache = null; // { key, scene, nodeSlot, list, activeFrom, total, buildMs }
    this._listBuffer = null;
    this._listBytes = 0;
    this._listKey = null;
    this._mask = null; // { width, height, texture, view }
    this._group2 = null;
    this._group2View = null;
    this._group2Buffer = null;
    this._edgeGroup = null;
    this._frames = 0; // frames this pass has drawn
    this.ready = this._init();
    this._remove = frame.addPass({ name: 'outline', needsDepth: () => this.needsDepth(), encode: (enc, draw) => this.encode(enc, draw) });
  }

  async _init() {
    const frame = this.frame;
    const dev = this.device;
    const scene = frame.scene;
    const shaders = frame.shaders;
    const multisampled = frame.msaa > 1;
    const text = shaders.outline.replace(/\r\n/g, '\n');
    const maskCode = composeShader(shaders.scene, SECTIONS, {
      pages: scene.pages,
      extra: section(text, 'mask').replaceAll('DEPTH_TEXTURE', multisampled ? 'texture_depth_multisampled_2d' : 'texture_depth_2d'),
    });
    const edgeCode = section(text, 'edge');
    this.groupLayout = dev.createBindGroupLayout({
      label: 'outline mask',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth', multisampled } },
      ],
    });
    this.edgeLayout = dev.createBindGroupLayout({
      label: 'outline edge',
      entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } }],
    });
    const maskModule = dev.createShaderModule({ label: 'outline mask', code: maskCode });
    const edgeModule = dev.createShaderModule({ label: 'outline edge', code: edgeCode });
    const max = { operation: 'max', srcFactor: 'one', dstFactor: 'one' };
    const over = { operation: 'add', srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' };
    const keep = { operation: 'add', srcFactor: 'zero', dstFactor: 'one' }; // the target's alpha stays
    [this.maskPipeline, this.edgePipeline] = await Promise.all([
      dev.createRenderPipelineAsync({
        label: 'outline mask',
        layout: dev.createPipelineLayout({ bindGroupLayouts: [scene.renderLayout, frame.frameLayout, this.groupLayout] }),
        vertex: { module: maskModule, entryPoint: 'vs' },
        fragment: { module: maskModule, entryPoint: 'fs', targets: [{ format: MASK_FORMAT, blend: { color: max, alpha: max } }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      }),
      dev.createRenderPipelineAsync({
        label: 'outline edge',
        layout: dev.createPipelineLayout({ bindGroupLayouts: [this.edgeLayout] }),
        vertex: { module: edgeModule, entryPoint: 'vs' },
        fragment: { module: edgeModule, entryPoint: 'fs', targets: [{ format: frame.format, blend: { color: over, alpha: keep } }] },
        primitive: { topology: 'triangle-list' },
      }),
    ]);
    if (this.disposed) return;
    this.params = dev.createBuffer({ label: 'outline params', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this._paramWords = new Uint32Array(4);
    this.isReady = true;
    this.frame.invalidate(); // a selection made while the pipelines compiled gets its outline
  }

  /** The work items to draw for the selection of now: made again only when the selection or the scene changed. */
  _work() {
    const frame = this.frame;
    const scene = frame.scene;
    const r = frame.revisions;
    const key = `${r.selection}:${r.scene}`;
    const c = this._cache;
    if (c && c.key === key && c.scene === scene && c.nodeSlot === scene.nodeSlot && c.info === scene.info) return c;
    const t0 = performance.now();
    let work = { list: new Uint32Array(0), activeFrom: 0, total: 0, box: null };
    if (scene.info && this.selection.size > 0) {
      const r2 = this.selection.resolve(scene);
      const activeKey = this.selection.active;
      const activeNode = activeKey === null ? undefined : keyIndex(scene).get(activeKey);
      const others = r2.nodes.filter((n) => n !== activeNode);
      work = outlineWork(scene, others, activeNode === undefined ? null : activeNode);
    }
    this._cache = { key, scene, nodeSlot: scene.nodeSlot, info: scene.info, ...work, buildMs: performance.now() - t0 };
    return this._cache;
  }

  /** Does the pass read the depth the renderer drew? Only while something is outlined. */
  needsDepth() {
    return this.isReady && !this.disposed && this._work().list.length > 0;
  }

  _ensureList(work) {
    const dev = this.device;
    const bytes = Math.max(16, work.list.byteLength);
    if (!this._listBuffer || bytes > this._listBytes) {
      if (this._listBuffer) this._listBuffer.destroy();
      this._listBytes = Math.max(bytes, 4096);
      this._listBuffer = dev.createBuffer({ label: 'outline list', size: this._listBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      this._listKey = null;
    }
    if (this._listKey !== work) {
      dev.queue.writeBuffer(this._listBuffer, 0, work.list);
      this._listKey = work;
    }
  }

  _ensureMask(size) {
    const m = this._mask;
    if (m && m.width === size.width && m.height === size.height) return;
    if (m) m.texture.destroy();
    const texture = this.device.createTexture({ label: 'outline mask', size: [size.width, size.height], format: MASK_FORMAT, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    this._mask = { width: size.width, height: size.height, texture, view: texture.createView() };
    this._edgeGroup = this.device.createBindGroup({ layout: this.edgeLayout, entries: [{ binding: 0, resource: this._mask.view }] });
  }

  /** Record the two passes into `enc` (the frame's encoder), after the renderer's last pass. */
  encode(enc, draw) {
    if (!this.isReady || this.disposed) return;
    const work = this._work();
    const n = work.list.length;
    if (n === 0) return;
    this._ensureList(work);
    this._ensureMask(draw.size);
    const dev = this.device;
    this._paramWords[0] = work.activeFrom;
    this._paramWords[1] = isBroken('outline-ignores-depth') ? PARAM_FLAG_SKIP_DEPTH : 0; // planted break: every fragment counts as in front
    dev.queue.writeBuffer(this.params, 0, this._paramWords);
    if (this._group2View !== draw.depthView || this._group2Buffer !== this._listBuffer) { // the depth was made again (a resize), or the list grew
      this._group2 = dev.createBindGroup({
        layout: this.groupLayout,
        entries: [
          { binding: 0, resource: { buffer: this._listBuffer } },
          { binding: 1, resource: { buffer: this.params } },
          { binding: 2, resource: draw.depthView },
        ],
      });
      this._group2View = draw.depthView;
      this._group2Buffer = this._listBuffer;
    }
    const timing = draw.timing;
    const maskTimed = timing ? timing.writes('outline.mask', 'both') : undefined;
    const mask = enc.beginRenderPass({
      label: 'outline mask',
      colorAttachments: [{ view: this._mask.view, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
      ...(maskTimed ? { timestampWrites: maskTimed } : {}),
    });
    mask.setPipeline(this.maskPipeline);
    mask.setBindGroup(0, draw.sceneGroup);
    mask.setBindGroup(1, draw.frameGroup);
    mask.setBindGroup(2, this._group2);
    mask.draw(3 * 128, n); // CLUSTER_TRIS triangles per work item
    mask.end();
    const edgeTimed = timing ? timing.writes('outline.edge', 'both') : undefined;
    const edge = enc.beginRenderPass({
      label: 'outline edge',
      colorAttachments: [{ view: draw.targetView, loadOp: 'load', storeOp: 'store' }],
      ...(edgeTimed ? { timestampWrites: edgeTimed } : {}),
    });
    edge.setPipeline(this.edgePipeline);
    edge.setBindGroup(0, this._edgeGroup);
    const r = screenRect(work.box, draw.camera, draw.size);
    if (r) edge.setScissorRect(r.x, r.y, r.width, r.height); // the line is only round the objects: the pixels outside their box are not looked at
    edge.draw(3);
    edge.end();
    this._frames++;
  }

  /** The numbers: work items drawn, whether the cap cut the list, GPU ms of each pass (when the adapter times them), frames drawn, the last list's build ms. */
  stats() {
    const c = this._cache;
    const t = this.frame.timing ? this.frame.timing.latest : null;
    const ms = (k) => (t && typeof t[k] === 'number' ? t[k] : null);
    return {
      workItems: c ? c.list.length : 0,
      truncated: c ? c.total > c.list.length : false,
      buildMs: c ? c.buildMs : null,
      gpuMs: { mask: ms('outline.mask'), edge: ms('outline.edge') },
      frames: this._frames,
    };
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    this.isReady = false;
    if (this._remove) this._remove();
    for (const b of [this._listBuffer, this.params]) if (b) b.destroy();
    if (this._mask) this._mask.texture.destroy();
    this._listBuffer = this.params = this._mask = this._group2 = this._edgeGroup = null;
  }
}

/**
 * Add the selection outline to `frame`. `outline.ready` resolves when it can draw.
 * @param {object} frame @param {object} selection @returns {Outline}
 */
export function createOutline(frame, selection) {
  return new Outline(frame, selection);
}
