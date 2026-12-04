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
// plus `cullOptions()` (optional: options for the view's Culler, applied before each frame's uniform is packed; Flat has none) and
// `sceneChanged({ structure })`, called on every renderer when a scene is loaded or swapped in: DEPRECATED, kept for tests/reload.test.js;
// a renderer that needs to know listens to `ctx.on('swap')` instead.
// ctx:   { device, sceneLayout, frameLayout, colorFormat, depth: { format, compare }, msaa, shaders: { scene, flat }, pages, ... }
// f:     { encoder, colorView, resolveView, depthView, depthClear, clearColour, sceneGroup, frameGroup, culler, timing, keepDepth,
//          pass: 'only' | 'first' | 'second', draws: { lists, args, listCap } }
// Flat has no targets of its own, no toggles and nothing to do before or after its passes; it asks for the depth to be kept
// only through `f.keepDepth`, which the frame sets when a pass after the renderer (or a post pass) reads the depth.

import { composeShader } from '../../core/shadertext.js';
import { isBroken } from '../../core/testhooks.js';

/** This renderer's own WGSL files, `{ name: absolute URL }`, for `loadShaders`. */
export const FLAT_WGSL = { flat: new URL('./flat.wgsl', import.meta.url).href };

const SECTIONS = ['types', 'frame', 'shade', 'pool', 'pull', 'bindings', 'vertex'];

/** The clear colour, one 8-bit level off in every channel (planted break of the pinned pictures). */
const oneLevelOff = (c) => ({ r: c.r < 0.5 ? c.r + 1 / 255 : c.r - 1 / 255, g: c.g < 0.5 ? c.g + 1 / 255 : c.g - 1 / 255, b: c.b < 0.5 ? c.b + 1 / 255 : c.b - 1 / 255, a: c.a });

export function createFlatRenderer() {
  let ctx = null;
  let pipelines = [];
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
    const code = composeShader(c.shaders.scene, SECTIONS, { pages: c.pages, extra: c.shaders.flat });
    const module = dev.createShaderModule({ label: 'flat', code });
    const layout = dev.createPipelineLayout({ bindGroupLayouts: [c.sceneLayout, c.frameLayout, listLayout] });
    pipelines = await Promise.all([0, 1, 2].map((bucket) => dev.createRenderPipelineAsync({
      label: `flat bucket ${bucket}`,
      layout,
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format: c.colorFormat }] },
      primitive: { topology: 'triangle-list', cullMode: bucket === 2 ? 'none' : 'back', frontFace: bucket === 1 ? 'cw' : 'ccw' },
      depthStencil: { format: c.depth.format, depthWriteEnabled: true, depthCompare: c.depth.compare },
      multisample: { count: c.msaa },
    })));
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
      pass.setBindGroup(0, f.sceneGroup);
      pass.setBindGroup(1, f.frameGroup);
      for (let b = 0; b < 3; b++) {
        pass.setPipeline(pipelines[b]);
        pass.setBindGroup(2, lists[b]);
        pass.drawIndirect(f.draws.args, b * 16);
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
    prepare() {},
    render,
    finish() {},
    progress: () => 1, // a raster renderer is always complete
    dispose() { for (const phase of bucketBuffers) for (const b of phase) b.destroy(); bucketBuffers = []; groups = [null, null]; groupLists = [null, null]; },
  };
}
