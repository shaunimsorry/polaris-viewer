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

// The Debug renderer: Flat's draw (the cull's lists, one drawIndirect per raster bucket, MSAA as the frame asks, the
// same two phases with occlusion) with a fragment that colours the surface by what it is: its cluster, its object (the node's
// slot in the nodes table), its material, its world normal, the occlusion phase that drew it, or its distance from the eye.
// The view is read at every frame from `opts.view()` and written to a small uniform, so changing it needs no pipeline and
// no target: the page asks the frame for one more picture.
//
// It has the interface of every renderer (src/render/flat/index.js): the same context, the same frame record, the same
// pass names for the timing ('draw', 'draw2'), no targets of its own, no toggles. It does not change what is culled.
// The colour functions are written twice, here and in debug.wgsl; the picture tests compare the two.
//
// Vertex reuse (`createDebugRenderer({ reuse: true })`, the page option ?reuse=1): as in Flat (src/render/flat/index.js), the view's Culler makes the index
// stream and, when `f.draws.index` is not null, the buckets are drawn indexed through a second set of pipelines whose constant INDEXED is true. Every id
// the views write belongs to the work item, so a vertex shared by several triangles gives the same picture.

import { composeShader } from '../../core/shadertext.js';
import { isBroken } from '../../core/testhooks.js';

/** This renderer's own WGSL files, `{ name: absolute URL }`, for `loadShaders`. */
export const DEBUG_WGSL = { debug: new URL('./debug.wgsl', import.meta.url).href };

const SECTIONS = ['types', 'frame', 'shade', 'pool', 'pull', 'bindings', 'vertex'];

/** The views, in the order of the page's list: `{ name, label, code }`, `code` being the number the shader switches on. */
export const DEBUG_VIEWS = Object.freeze([
  { name: 'clusters', label: 'Clusters', code: 0 },
  { name: 'objects', label: 'Objects', code: 1 },
  { name: 'materials', label: 'Materials', code: 2 },
  { name: 'normals', label: 'World normals', code: 3 },
  { name: 'phase', label: 'Occlusion phase', code: 4 },
  { name: 'depth', label: 'Depth bands', code: 5 },
].map(Object.freeze));

/** What the shader is told for a view. The codes 6, 7 and 9 are the planted breaks of the views (debug.wgsl). */
function viewCode(name) {
  const v = DEBUG_VIEWS.find((x) => x.name === name) || DEBUG_VIEWS[0];
  if (isBroken('debug-view-ignored')) return 1; // planted break: every view is the objects view
  if (v.name === 'objects' && isBroken('debug-object-hash')) return 7; // planted break: objects are coloured by the work item drawn, not by the node
  if (v.name === 'depth' && isBroken('debug-depth-bands')) return 6; // planted break: bands of 1 m at every distance
  if (v.name === 'normals' && isBroken('debug-normal-not-facing')) return 9; // planted break: the normal is not turned to the viewer
  return v.code;
}

/** The colour of occlusion phase 1 (drawn from last frame's visible set), phase 2 (found this frame) and of a frame with one phase, as bytes. */
export const PHASE_COLOURS = Object.freeze({ first: [51, 140, 255], second: [255, 153, 26], only: [153, 153, 153] });

/** The 32-bit hash the shader uses (lowbias32); one-to-one. */
export function hash32(x) {
  let h = x >>> 0;
  h = (h ^ (h >>> 16)) >>> 0;
  h = Math.imul(h, 0x7feb352d) >>> 0;
  h = (h ^ (h >>> 15)) >>> 0;
  h = Math.imul(h, 0x846ca68b) >>> 0;
  return (h ^ (h >>> 16)) >>> 0;
}

/** The colour (bytes) the clusters, objects and materials views give id `id`: the same text as `hashColour` in debug.wgsl. */
export function hashColour(id) {
  const h = hash32((id + 0x9e3779b9) >>> 0);
  const lift = (b) => 51 + Math.floor((b * 204) / 255);
  return [lift(h & 255), lift((h >>> 8) & 255), lift((h >>> 16) & 255)];
}

/** The colour (bytes, unrounded by the GPU: within one level) of the depth view at `d` metres from the eye: `depthBand` in debug.wgsl. */
export function depthBandColour(d) {
  let hue = [1, 0.35, 0.25];
  let step = 1;
  if (d >= 100) { hue = [0.3, 0.5, 1]; step = 100; } else if (d >= 10) { hue = [0.3, 0.9, 0.35]; step = 10; }
  const shade = Math.floor(d / step) % 2 === 0 ? 1 : 0.55;
  return hue.map((c) => Math.round(255 * c * shade));
}

/**
 * @param {{ view?: () => string }} [opts] `view()` names the view to draw (one of `DEBUG_VIEWS`), asked at every frame
 */
export function createDebugRenderer(opts = {}) {
  const reuse = opts.reuse === true;
  const wanted = typeof opts.view === 'function' ? opts.view : () => DEBUG_VIEWS[0].name;
  let ctx = null;
  let pipelines = [];
  let indexedPipelines = []; // the same three, INDEXED: only with the option `reuse`
  let wasIndexed = false; // planted break: the choice of pipeline is remembered
  let firstIndex = null; // planted break: the first pass's indexed draw, used again in the second
  let listLayout = null;
  let bucketBuffers = []; // [phase][bucket]: the first entry of the bucket's list, the view and the phase, as a uniform
  let groups = [null, null]; // [phase][bucket]: bind groups of the lists
  let groupLists = [null, null]; // the buffer each phase's groups were made for
  let written = [null, null]; // what each phase's uniforms hold: 'listCap view phase'

  async function init(c) {
    ctx = c;
    const dev = c.device;
    listLayout = dev.createBindGroupLayout({
      label: 'debug lists',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      ],
    });
    let own = c.shaders.debug;
    if (isBroken('indexed-slot-decode-wrong')) { // planted break: the slot is taken modulo the triangles of a cluster, not its three vertices each
      if (!own.includes('slot = vi % DRAW_SLOTS;')) throw new Error('planted break cannot find the slot decode in the shader text');
      own = own.replace('slot = vi % DRAW_SLOTS;', 'slot = vi % CLUSTER_TRIS;');
    }
    const code = composeShader(c.shaders.scene, SECTIONS, { pages: c.pages, extra: own });
    const module = dev.createShaderModule({ label: 'debug', code });
    const layout = dev.createPipelineLayout({ bindGroupLayouts: [c.sceneLayout, c.frameLayout, listLayout] });
    const make = (indexed) => Promise.all([0, 1, 2].map((bucket) => dev.createRenderPipelineAsync({
      label: `debug${indexed ? ' indexed' : ''} bucket ${bucket}`,
      layout,
      vertex: { module, entryPoint: 'vs', constants: { INDEXED: indexed ? 1 : 0 } },
      fragment: { module, entryPoint: 'fs', targets: [{ format: c.colorFormat }] },
      primitive: { topology: 'triangle-list', cullMode: bucket === 2 ? 'none' : 'back', frontFace: bucket === 1 ? 'cw' : 'ccw' },
      depthStencil: { format: c.depth.format, depthWriteEnabled: true, depthCompare: c.depth.compare },
      multisample: { count: c.msaa },
    })));
    [pipelines, indexedPipelines] = await Promise.all([make(false), reuse ? make(true) : []]);
    bucketBuffers = [0, 1].map((phase) => [0, 1, 2].map((b) => dev.createBuffer({ label: `debug bucket ${b} of phase ${phase + 1}`, size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })));
  }

  /** The bind groups of a phase's three lists; made again when the cull replaced its buffers. */
  function listGroups(phase, draws) {
    if (groupLists[phase] === draws.lists && groups[phase]) return groups[phase];
    groups[phase] = bucketBuffers[phase].map((buffer, b) => ctx.device.createBindGroup({
      layout: listLayout,
      entries: [{ binding: 0, resource: { buffer: draws.lists } }, { binding: 1, resource: { buffer } }],
    }));
    groupLists[phase] = draws.lists;
    written[phase] = null; // the list capacity may have changed too
    return groups[phase];
  }

  /** Write the view and the phase into the uniforms of a phase when they are not what they hold. */
  function writeUniforms(phase, draws, view, phaseCode) {
    const key = `${draws.listCap} ${view} ${phaseCode}`;
    if (written[phase] === key) return;
    bucketBuffers[phase].forEach((buffer, b) => ctx.device.queue.writeBuffer(buffer, 0, new Uint32Array([b * draws.listCap, view, phaseCode, 0])));
    written[phase] = key;
  }

  function render(f) {
    const first = f.pass === 'first';
    const second = f.pass === 'second';
    const timed = f.timing && f.timing.writes(second ? 'draw2' : 'draw', 'both');
    const pass = f.encoder.beginRenderPass({
      label: `debug ${f.pass}`,
      colorAttachments: [{
        view: f.colorView,
        // the first pass of two does not resolve: the colour stays in the multisampled texture for the second
        resolveTarget: first ? undefined : (f.resolveView || undefined),
        clearValue: f.clearColour,
        loadOp: second ? 'load' : 'clear',
        storeOp: first || !f.resolveView ? 'store' : 'discard',
      }],
      // the depth of the first pass is read by the pyramid build and by the second pass; the last pass keeps it only when the frame asks
      depthStencilAttachment: { view: f.depthView, depthClearValue: f.depthClear, depthLoadOp: second ? 'load' : 'clear', depthStoreOp: first || f.keepDepth ? 'store' : 'discard' },
      ...(timed ? { timestampWrites: timed } : {}),
    });
    if (f.culler.numWork > 0) {
      const phaseIndex = second ? 1 : 0;
      const lists = listGroups(phaseIndex, f.draws);
      const phaseCode = f.pass === 'only' ? 2 : isBroken('debug-phase-swapped') ? 1 - phaseIndex : phaseIndex; // planted break: phase 1 and phase 2 swap colours
      writeUniforms(phaseIndex, f.draws, viewCode(wanted()), phaseCode);
      // indexed where the Culler made this phase's stream; decided at every pass, from what it offers now
      if (!second) firstIndex = f.draws.index;
      const ix = reuse ? (second && isBroken('indexed-phase1-lists') ? firstIndex : f.draws.index) : null; // planted break: the second pass draws the first's indexed arguments
      const indexedNow = ix !== null;
      if (indexedNow) wasIndexed = true;
      const set = (isBroken('indexed-flag-stale') ? wasIndexed : indexedNow) ? indexedPipelines : pipelines; // planted break: once drawn indexed, always the indexed pipelines
      pass.setBindGroup(0, f.sceneGroup);
      pass.setBindGroup(1, f.frameGroup);
      if (ix) pass.setIndexBuffer(ix.buffer, 'uint32');
      const buckets = isBroken('debug-skips-bucket') ? 1 : 3; // planted break: the mirrored and double-sided buckets are not drawn, so Debug shows less than Flat
      for (let b = 0; b < buckets; b++) {
        pass.setPipeline(set[b]);
        pass.setBindGroup(2, lists[b]);
        if (ix) pass.drawIndexedIndirect(ix.args, ix.offset(b)); else pass.drawIndirect(f.draws.args, b * 16);
      }
    }
    pass.end();
  }

  return {
    name: 'debug',
    init,
    ready: () => true, // its pipelines are compiled when `init` resolves
    resize() {},
    setToggles() {},
    keepDepth: () => false,
    ...(reuse ? { cullOptions: () => ({ indexed: true }) } : {}), // without the option the renderer has none: the view's Culler is asked for nothing
    prepare() {},
    render,
    finish() {},
    progress: () => 1, // a raster renderer is always complete
    dispose() { for (const phase of bucketBuffers) for (const b of phase) b.destroy(); bucketBuffers = []; groups = [null, null]; groupLists = [null, null]; written = [null, null]; },
  };
}
