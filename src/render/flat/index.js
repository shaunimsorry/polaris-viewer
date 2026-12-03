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
// The Renderer interface (architecture note section 1):
//   name, init(ctx), sceneChanged(), render(frame), progress(), dispose()
// ctx:   { device, sceneLayout, frameLayout, colorFormat, depth: { format, compare }, msaa, shaders: { scene, flat }, pages }
// frame: { encoder, colorView, resolveView, depthView, depthClear, clearColour, sceneGroup, frameGroup, culler, timing }

import { composeShader } from '../../core/shadertext.js';

const SECTIONS = ['types', 'frame', 'shade', 'pool', 'pull', 'bindings', 'vertex'];

export function createFlatRenderer() {
  let ctx = null;
  let pipelines = [];
  let listLayout = null;
  let bucketBuffers = [];
  let groups = null;
  let groupsVersion = -1;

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
    bucketBuffers = [0, 1, 2].map((b) => dev.createBuffer({ label: `flat bucket ${b}`, size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
  }

  function listGroups(culler) {
    if (groupsVersion === culler.version && groups) return groups;
    groups = bucketBuffers.map((buffer, b) => {
      ctx.device.queue.writeBuffer(buffer, 0, new Uint32Array([culler.bucketBase(b), 0, 0, 0]));
      return ctx.device.createBindGroup({
        layout: listLayout,
        entries: [{ binding: 0, resource: { buffer: culler.buf.lists } }, { binding: 1, resource: { buffer } }],
      });
    });
    groupsVersion = culler.version;
    return groups;
  }

  function render(f) {
    const pass = f.encoder.beginRenderPass({
      label: 'flat',
      colorAttachments: [{
        view: f.colorView,
        resolveTarget: f.resolveView || undefined,
        clearValue: f.clearColour,
        loadOp: 'clear',
        storeOp: f.resolveView ? 'discard' : 'store',
      }],
      depthStencilAttachment: { view: f.depthView, depthClearValue: f.depthClear, depthLoadOp: 'clear', depthStoreOp: 'discard' },
      ...(f.timing && f.timing.writes('draw', 'both') ? { timestampWrites: f.timing.writes('draw', 'both') } : {}),
    });
    if (f.culler.numWork > 0) {
      const lists = listGroups(f.culler);
      pass.setBindGroup(0, f.sceneGroup);
      pass.setBindGroup(1, f.frameGroup);
      for (let b = 0; b < 3; b++) {
        pass.setPipeline(pipelines[b]);
        pass.setBindGroup(2, lists[b]);
        pass.drawIndirect(f.culler.buf.args, b * 16);
      }
    }
    pass.end();
  }

  return {
    name: 'flat',
    init,
    sceneChanged() {},
    render,
    progress: () => 1, // a raster renderer is always complete
    dispose() { for (const b of bucketBuffers) b.destroy(); bucketBuffers = []; groups = null; },
  };
}
