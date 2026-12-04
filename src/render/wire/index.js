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

// Wire mode (view modes design, sections 1.1 and 3.7), in two renderers that differ in one WGSL override:
//   createWireRenderer()      name 'wire'      hidden-line: the fill is the background colour, only the edges of the faces that are
//                                              seen are drawn (the faces write depth, so edges behind them are hidden)
//   createWireFlatRenderer()  name 'wireflat'  wire over flat: the fill is Flat's shading, the edges are drawn over it
// Both draw what Flat draws: the view's one Culler, the same cull state per bucket (back faces culled, mirrored nodes and
// double-sided materials as Flat does them), the same occlusion history, the same two-pass frame. The edge is `wireEdge()` of
// src/core/wgsl/edges.wgsl, and so is the ink (`wireInk`: dark on a light fill, light on a dark one); this renderer only supplies the fill. The wire overlay toggle means nothing here (the
// mode is already wire): `setToggles` ignores it.
//
// The renderer interface (view modes design, section 8.2): see src/render/flat/index.js, whose passes and targets these share.
// Register with `renderers: { flat, wire: createWireRenderer, wireflat: createWireFlatRenderer }` and give `loadShaders` the
// list `WIRE_WGSL` (tests/lib/engine.js `makeFrame({ wgsl: [WIRE_WGSL] })` does).

import { composeShader } from '../../core/shadertext.js';
import { isBroken } from '../../core/testhooks.js';

/** This renderer's own WGSL files, `{ name: absolute URL }`, for `loadShaders`. */
export const WIRE_WGSL = { wire: new URL('./wire.wgsl', import.meta.url).href };

const SECTIONS = ['types', 'frame', 'shade', 'pool', 'pull', 'bindings', 'vertex'];

/** The width of a line in pixels (a shared edge; a silhouette edge shows half of it). */
export const WIRE_WIDTH_PX = 1.5;

/** Text with `from` replaced by `to`; a planted break must change the text, so a `from` that is not there is an error. */
function patch(text, from, to) {
  if (!text.includes(from)) throw new Error(`planted break cannot find "${from}" in the shader text`);
  return text.replace(from, to);
}

function makeWireRenderer(overFlat) {
  let ctx = null;
  let pipelines = [];
  let listLayout = null;
  let bucketBuffers = []; // [phase][bucket]: the first entry of the bucket's list, as a uniform
  let groups = [null, null]; // [phase][bucket]: bind groups of the lists
  let groupLists = [null, null]; // the buffer each phase's groups were made for
  let params = null; // the fill and the width, written every frame
  const paramData = new Float32Array(8);

  async function init(c) {
    ctx = c;
    const dev = c.device;
    listLayout = dev.createBindGroupLayout({
      label: 'wire lists',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      ],
    });
    let edges = c.shaders.edges;
    let own = c.shaders.wire;
    if (isBroken('wire-bary-corner-swapped')) edges = patch(edges, 'f32(k == 2u)', 'f32(k == 1u)'); // planted break: two corners get the same coordinate
    if (isBroken('wire-width-not-fwidth')) edges = patch(edges, 'bary / max(g, vec3f(1e-9))', 'bary * 60.0'); // planted break: the width is in triangle units, not pixels
    if (isBroken('wire-width-twice')) edges = patch(edges, 'clamp(0.5 * widthPx + 0.5 - nearest', 'clamp(widthPx + 0.5 - nearest'); // planted break: a line is twice as wide (the half-width of a strip taken as the width)
    if (isBroken('wire-no-fade')) edges = patch(edges, 'return line * fade;', 'return line;'); // planted break: a triangle smaller than the line is all ink (no fade by the size on the screen)
    if (isBroken('wire-ink-not-contrast')) edges = patch(edges, 'select(0.04, 0.95, luma <= 0.4)', 'select(0.95, 0.04, luma <= 0.4)'); // planted break: light ink on a light fill, dark ink on a dark one
    if (isBroken('wire-fill-not-flat')) own = patch(own, 'fill = shadeFlat(i.rel, i.colour);', 'fill = i.colour;'); // planted break: the fill is the unlit base colour
    const code = composeShader(c.shaders.scene, SECTIONS, { pages: c.pages, extra: `${edges}\n${own}` });
    const module = dev.createShaderModule({ label: overFlat ? 'wire over flat' : 'wire', code });
    const layout = dev.createPipelineLayout({ bindGroupLayouts: [c.sceneLayout, c.frameLayout, listLayout] });
    pipelines = await Promise.all([0, 1, 2].map((bucket) => dev.createRenderPipelineAsync({
      label: `${overFlat ? 'wire over flat' : 'wire'} bucket ${bucket}`,
      layout,
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format: c.colorFormat }], constants: { OVER_FLAT: overFlat ? 1 : 0 } },
      primitive: { topology: 'triangle-list', cullMode: bucket === 2 ? 'none' : 'back', frontFace: bucket === 1 ? 'cw' : 'ccw' },
      depthStencil: { format: c.depth.format, depthWriteEnabled: true, depthCompare: isBroken('wire-no-depth-test') ? 'always' : c.depth.compare }, // planted break: what lies behind a face shows through it
      multisample: { count: c.msaa },
    })));
    bucketBuffers = [0, 1].map((phase) => [0, 1, 2].map((b) => dev.createBuffer({ label: `wire bucket ${b} of phase ${phase + 1}`, size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })));
    params = dev.createBuffer({ label: 'wire params', size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  /** The bind groups of a phase's three lists; made again when the cull replaced its buffers. */
  function listGroups(phase, draws) {
    if (groupLists[phase] === draws.lists && groups[phase]) return groups[phase];
    groups[phase] = bucketBuffers[phase].map((buffer, b) => {
      ctx.device.queue.writeBuffer(buffer, 0, new Uint32Array([b * draws.listCap, 0, 0, 0]));
      return ctx.device.createBindGroup({
        layout: listLayout,
        entries: [{ binding: 0, resource: { buffer: draws.lists } }, { binding: 1, resource: { buffer } }, { binding: 2, resource: { buffer: params } }],
      });
    });
    groupLists[phase] = draws.lists;
    return groups[phase];
  }

  /** Before the view's cull: this frame's fill (the colour the clear leaves, so hidden-line's fill is the background to the bit) and the width. The ink is `wireInk` of the fill, in the shader. */
  function prepare(f) {
    const bg = f.clearColour;
    paramData.set([bg.r, bg.g, bg.b, 1, WIRE_WIDTH_PX, 0, 0, 0]);
    ctx.device.queue.writeBuffer(params, 0, paramData);
  }

  function render(f) {
    const first = f.pass === 'first';
    const second = f.pass === 'second';
    const timed = f.timing && f.timing.writes(second ? 'draw2' : 'draw', 'both');
    const pass = f.encoder.beginRenderPass({
      label: `${overFlat ? 'wire over flat' : 'wire'} ${f.pass}`,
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
      const lists = listGroups(second ? 1 : 0, f.draws);
      pass.setBindGroup(0, f.sceneGroup);
      pass.setBindGroup(1, f.frameGroup);
      for (let b = 0; b < 3; b++) {
        if (b === 2 && isBroken('wire-skips-bucket')) continue; // planted break: the double-sided bucket is not drawn
        pass.setPipeline(pipelines[b]);
        pass.setBindGroup(2, lists[b]);
        pass.drawIndirect(f.draws.args, b * 16);
      }
    }
    pass.end();
  }

  return {
    name: overFlat ? 'wireflat' : 'wire',
    init,
    ready: () => true, // its pipelines are compiled when `init` resolves
    resize() {},
    setToggles() {}, // Wire is already wire: the overlay toggle (and the others) mean nothing here
    keepDepth: () => false,
    sceneChanged() {},
    prepare,
    render,
    finish() {},
    progress: () => 1, // a raster renderer is always complete
    dispose() {
      for (const phase of bucketBuffers) for (const b of phase) b.destroy();
      if (params) params.destroy();
      bucketBuffers = [];
      params = null;
      groups = [null, null];
      groupLists = [null, null];
    },
  };
}

/** Hidden-line wire: the background colour for a fill, edges of the faces that are seen. */
export function createWireRenderer() { return makeWireRenderer(false); }

/** Wire over flat: Flat's shading for a fill, the edges drawn on it. */
export function createWireFlatRenderer() { return makeWireRenderer(true); }
