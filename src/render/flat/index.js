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

// Renderer 1: forward flat shading through the GPU cull (draw-design section 8).
// After the cull, one drawIndirect per raster bucket draws the visible clusters with vertex
// pulling: cull back faces with ccw front, cull back faces with cw front (mirrored nodes), no
// culling (double sided materials). MSAA as the engine asks (4 by default). Normals come from
// the screen derivatives of the camera-relative position; light is one sun plus a sky term.
//
// With occlusion the frame draws twice into the same targets: pass 'first' clears, keeps the
// colour and the depth (the pyramid is built from it) and does not resolve; pass 'second' loads
// both, draws what phase 2 found, resolves, and drops the depth. Without occlusion there is one
// pass, 'only'. Each pass draws the lists of its phase (`frame.draws`).
//
// The renderer interface (view modes design, section 8.2; the frame calls the methods in this order):
//   name, init(ctx), ready(), resize(w, h), setToggles(t), keepDepth(), prepare(f), render(f), finish(f), progress(), dispose()
// plus `cullOptions()` (optional: options for the view's Culler, applied before each frame's uniform is packed; Flat's is `{ indexed: true }` with
// the option `reuse`, none otherwise) and
// `sceneChanged({ structure })`, called on every renderer when a scene is loaded or swapped in: DEPRECATED, kept for tests/reload.test.js;
// a renderer that needs to know listens to `ctx.on('swap')` instead.
// ctx:   { device, sceneLayout, frameLayout, colorFormat, depth: { format, compare }, msaa, shaders: { scene, flat }, pages, ... }
// f:     { encoder, colorView, resolveView, depthView, depthClear, clearColour, sceneGroup, frameGroup, culler, timing, keepDepth,
//          pass: 'only' | 'first' | 'second', draws: { lists, args, listCap, index } }
//
// Vertex reuse (`createFlatRenderer({ reuse: true })`, the page option ?reuse=1; team/notes/vertex-reuse-design.md): the view's Culler makes the index
// stream and, when `f.draws.index` is not null, each bucket is drawn with `drawIndexedIndirect` through a second set of pipelines whose pipeline
// constant INDEXED is true (flat.wgsl). The constant is the pipeline's, not a uniform, so no state can make a non-indexed draw read list positions as
// indices; the choice is made again from `f.draws.index` at every pass. When it is null (the scene has no table, a guard tripped) the draw is today's.
// Without the option nothing is compiled or asked for.
// Flat has no targets of its own, no toggles and nothing to do before or after its passes; it asks for the depth to be kept
// only through `f.keepDepth`, which the frame sets when a pass after the renderer (or a post pass) reads the depth.

import { composeShader } from '../../core/shadertext.js';
import { isBroken } from '../../core/testhooks.js';

/** This renderer's own WGSL files, `{ name: absolute URL }`, for `loadShaders`. */
export const FLAT_WGSL = { flat: new URL('./flat.wgsl', import.meta.url).href };

const SECTIONS = ['types', 'frame', 'shade', 'pool', 'pull', 'bindings', 'vertex'];

/** Text with `from` replaced by `to`; a planted break must change the text, so a `from` that is not there is an error. */
function patch(text, from, to) {
  if (!text.includes(from)) throw new Error(`planted break cannot find "${from}" in the shader text`);
  return text.replace(from, to);
}

/** The clear colour, one 8-bit level off in every channel (planted break of the pinned pictures). */
const oneLevelOff = (c) => ({ r: c.r < 0.5 ? c.r + 1 / 255 : c.r - 1 / 255, g: c.g < 0.5 ? c.g + 1 / 255 : c.g - 1 / 255, b: c.b < 0.5 ? c.b + 1 / 255 : c.b - 1 / 255, a: c.a });

/** @param {{ reuse?: boolean }} [opts] reuse: draw indexed through the Culler's index stream where it offers one (compiles the indexed pipelines too) */
export function createFlatRenderer({ reuse = false } = {}) {
  let ctx = null;
  let pipelines = [];
  let indexedPipelines = []; // the same three, INDEXED: only with the option `reuse`
  let wasIndexed = false; // planted break: the choice of pipeline is remembered
  let firstIndex = null; // planted break: the first pass's indexed draw, used again in the second
  let listLayout = null;
  let bucketBuffers = []; // [phase][bucket]: the first entry of the bucket's list, as a uniform
  let groups = [null, null]; // [phase][bucket]: bind groups of the lists
  let groupLists = [null, null]; // the buffer each phase's groups were made for

  async function init(c) {
    ctx = c;
    const dev = c.device;
    listLayout = dev.createBindGroupLayout({
      label: 'flat lists',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } },
      ],
    });
    let own = c.shaders.flat;
    if (isBroken('indexed-slot-decode-wrong')) own = patch(own, 'slot = vi % DRAW_SLOTS;', 'slot = vi % CLUSTER_TRIS;'); // planted break: the slot is taken modulo the triangles of a cluster, not its three vertices each
    const code = composeShader(c.shaders.scene, SECTIONS, { pages: c.pages, extra: own });
    const module = dev.createShaderModule({ label: 'flat', code });
    const layout = dev.createPipelineLayout({ bindGroupLayouts: [c.sceneLayout, c.frameLayout, listLayout] });
    const make = (indexed) => Promise.all([0, 1, 2].map((bucket) => dev.createRenderPipelineAsync({
      label: `flat${indexed ? ' indexed' : ''} bucket ${bucket}`,
      layout,
      vertex: { module, entryPoint: 'vs', constants: { INDEXED: indexed ? 1 : 0 } },
      fragment: { module, entryPoint: 'fs', targets: [{ format: c.colorFormat }] },
      primitive: { topology: 'triangle-list', cullMode: bucket === 2 ? 'none' : 'back', frontFace: bucket === 1 ? 'cw' : 'ccw' },
      depthStencil: { format: c.depth.format, depthWriteEnabled: true, depthCompare: c.depth.compare },
      multisample: { count: c.msaa },
    })));
    [pipelines, indexedPipelines] = await Promise.all([make(false), reuse ? make(true) : []]);
    bucketBuffers = [0, 1].map((phase) => [0, 1, 2].map((b) => dev.createBuffer({ label: `flat bucket ${b} of phase ${phase + 1}`, size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })));
  }

  /** The bind groups of a phase's three lists; made again when the cull replaced its buffers. */
  function listGroups(phase, draws) {
    if (groupLists[phase] === draws.lists && groups[phase]) return groups[phase];
    groups[phase] = bucketBuffers[phase].map((buffer, b) => {
      ctx.device.queue.writeBuffer(buffer, 0, new Uint32Array([b * draws.listCap, 0, 0, 0]));
      return ctx.device.createBindGroup({
        layout: listLayout,
        entries: [{ binding: 0, resource: { buffer: draws.lists } }, { binding: 1, resource: { buffer } }],
      });
    });
    groupLists[phase] = draws.lists;
    return groups[phase];
  }

  function render(f) {
    const first = f.pass === 'first';
    const second = f.pass === 'second';
    const timed = f.timing && f.timing.writes(second ? 'draw2' : 'draw', 'both');
    const pass = f.encoder.beginRenderPass({
      label: `flat ${f.pass}`,
      colorAttachments: [{
        view: f.colorView,
        // the first pass of two does not resolve: the colour stays in the multisampled texture for the second
        resolveTarget: first ? undefined : (f.resolveView || undefined),
        clearValue: isBroken('pin-clear-one-level') ? oneLevelOff(f.clearColour) : f.clearColour, // planted break: the background is one level off
        loadOp: second ? 'load' : 'clear',
        storeOp: first || !f.resolveView ? 'store' : 'discard',
      }],
      // the depth of the first pass is read by the pyramid build and by the second pass; the last pass keeps it only when the frame asks
      depthStencilAttachment: { view: f.depthView, depthClearValue: f.depthClear, depthLoadOp: second ? 'load' : 'clear', depthStoreOp: first || f.keepDepth ? 'store' : 'discard' },
      ...(timed ? { timestampWrites: timed } : {}),
    });
    if (f.culler.numWork > 0) {
      const lists = listGroups(second ? 1 : 0, f.draws);
      // indexed where the Culler made this phase's stream; decided at every pass, from what it offers now
      if (first) firstIndex = f.draws.index;
      const ix = reuse ? (second && isBroken('indexed-phase1-lists') ? firstIndex : f.draws.index) : null; // planted break: the second pass draws the first's indexed arguments
      const indexedNow = ix !== null;
      if (indexedNow) wasIndexed = true;
      const set = (isBroken('indexed-flag-stale') ? wasIndexed : indexedNow) ? indexedPipelines : pipelines; // planted break: once drawn indexed, always the indexed pipelines
      pass.setBindGroup(0, f.sceneGroup);
      pass.setBindGroup(1, f.frameGroup);
      if (ix) pass.setIndexBuffer(ix.buffer, 'uint32');
      for (let b = 0; b < 3; b++) {
        pass.setPipeline(set[b]);
        pass.setBindGroup(2, lists[b]);
        if (ix) pass.drawIndexedIndirect(ix.args, ix.offset(b)); else pass.drawIndirect(f.draws.args, b * 16);
      }
    }
    pass.end();
  }

  return {
    name: 'flat',
    init,
    ready: () => true, // its pipelines are compiled when `init` resolves
    resize() {},
    setToggles() {},
    keepDepth: () => false,
    sceneChanged() {},
    ...(reuse ? { cullOptions: () => ({ indexed: true }) } : {}), // without the option the renderer has none: the view's Culler is asked for nothing
    prepare() {},
    render,
    finish() {},
    progress: () => 1, // a raster renderer is always complete
    dispose() { for (const phase of bucketBuffers) for (const b of phase) b.destroy(); bucketBuffers = []; groups = [null, null]; groupLists = [null, null]; },
  };
}
