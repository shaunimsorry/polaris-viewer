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

// The test oracle: a small, direct way to draw a model, one drawIndexed per primitive and
// node, with its own CPU reading of the geometry, its own world matrices and its own choice
// of face culling. It shares only the frame uniform and the shading functions with the
// viewer (scene.wgsl sections `types`, `frame`, `shade`), so a picture that matches it
// shows that clusters, the GPU cull, the buckets and vertex pulling draw the same triangles.

import { composeShader } from '../../src/core/shadertext.js';
import { depthConvention, backgroundColour, packFrame, FRAME_UNIFORM_BYTES } from '../../src/core/camera.js';
import { nodeLocalMatrix, readAccessor, readAccessorFloat, sceneRoots } from '../../src/core/gltf.js';

const REF_WGSL = `
struct Draw { r0: vec4f, r1: vec4f, r2: vec4f, colour: vec4f }
@group(0) @binding(0) var<uniform> draw: Draw;
struct VOut { @builtin(position) pos: vec4f, @location(0) rel: vec3f }
@vertex fn vs(@location(0) p: vec3f) -> VOut {
  let q = vec4f(p, 1.0);
  let world = vec3f(dot(draw.r0, q), dot(draw.r1, q), dot(draw.r2, q));
  var o: VOut;
  o.rel = world - frame.eyeHi.xyz - frame.eyeLo.xyz;
  o.pos = frame.vp * vec4f(o.rel, 1.0);
  return o;
}
@fragment fn fs(i: VOut) -> @location(0) vec4f { return vec4f(shadeFlat(i.rel, draw.colour.rgb), 1.0); }
`;

function mul(a, b) { // column-major 4x4
  const o = new Float64Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    let s = 0;
    for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
    o[c * 4 + r] = s;
  }
  return o;
}

/** Triangle list (vertex numbers) of a primitive, from the glTF rules for each mode. */
function triangleList(model, bin, p) {
  const vertexOf = p.indices >= 0 ? Array.from(readAccessor(model, p.indices, bin)) : Array.from({ length: p.vertexCount }, (_, i) => i);
  const n = p.usableCount;
  const out = [];
  if (p.mode === 4) for (let i = 0; i + 2 < n; i += 3) out.push(vertexOf[i], vertexOf[i + 1], vertexOf[i + 2]);
  else if (p.mode === 5) {
    for (let i = 0; i + 2 < n; i++) {
      if (i % 2 === 0) out.push(vertexOf[i], vertexOf[i + 1], vertexOf[i + 2]);
      else out.push(vertexOf[i], vertexOf[i + 2], vertexOf[i + 1]);
    }
  } else if (p.mode === 6) {
    for (let i = 0; i + 2 < n; i++) out.push(vertexOf[i + 1], vertexOf[i + 2], vertexOf[0]);
  }
  return out;
}

/**
 * Draw `model` into `target` ({ width, height, texture }) the plain way, with the camera and look of `frame`.
 * @param {Set<number>} [hidden] node indices that are not drawn (and nothing below them)
 */
export function referenceDraw(device, shaders, model, bin, frame, target, hidden = new Set()) {
  const depth = depthConvention();
  const size = { width: target.width, height: target.height };
  const module = device.createShaderModule({ code: composeShader(shaders.scene, ['types', 'frame', 'shade'], { extra: REF_WGSL }) });
  const frameLayout = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } }] });
  const drawLayout = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } }] });
  const layout = device.createPipelineLayout({ bindGroupLayouts: [drawLayout, frameLayout] });
  const pipeline = (cullMode, frontFace) => device.createRenderPipeline({
    layout,
    vertex: { module, entryPoint: 'vs', buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }] },
    fragment: { module, entryPoint: 'fs', targets: [{ format: target.format }] },
    primitive: { topology: 'triangle-list', cullMode, frontFace },
    depthStencil: { format: depth.format, depthWriteEnabled: true, depthCompare: depth.compare },
    multisample: { count: 4 },
  });
  const pipes = { normal: pipeline('back', 'ccw'), mirrored: pipeline('back', 'cw'), both: pipeline('none', 'ccw') };

  const frameBuf = device.createBuffer({ size: FRAME_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(frameBuf, 0, packFrame(frame.camera, frame.look, size, { numWork: 0, numWorkgroups: 0, listCap: 0, orderMode: 0 }));
  const frameGroup = device.createBindGroup({ layout: frameLayout, entries: [{ binding: 0, resource: { buffer: frameBuf } }] });

  const msaa = device.createTexture({ size: [size.width, size.height], format: target.format, sampleCount: 4, usage: GPUTextureUsage.RENDER_ATTACHMENT });
  const depthTex = device.createTexture({ size: [size.width, size.height], format: depth.format, sampleCount: 4, usage: GPUTextureUsage.RENDER_ATTACHMENT });
  const bg = backgroundColour(frame.look);
  const enc = device.createCommandEncoder();
  const pass = enc.beginRenderPass({
    colorAttachments: [{ view: msaa.createView(), resolveTarget: target.view(), clearValue: { r: bg[0], g: bg[1], b: bg[2], a: 1 }, loadOp: 'clear', storeOp: 'discard' }],
    depthStencilAttachment: { view: depthTex.createView(), depthClearValue: depth.clear, depthLoadOp: 'clear', depthStoreOp: 'discard' },
  });
  pass.setBindGroup(1, frameGroup);

  const temp = [frameBuf, msaa, depthTex];
  const meshCache = new Map();
  const walk = (i, parentWorld) => {
    if (hidden.has(i)) return;
    const node = model.nodes[i];
    const world = parentWorld ? mul(parentWorld, nodeLocalMatrix(node)) : nodeLocalMatrix(node);
    const det = world[0] * (world[5] * world[10] - world[9] * world[6]) - world[4] * (world[1] * world[10] - world[9] * world[2]) + world[8] * (world[1] * world[6] - world[5] * world[2]);
    if (node.mesh >= 0) {
      model.meshes[node.mesh].primitives.forEach((p, k) => {
        if (p.mode < 4 || p.attributes.POSITION === undefined || p.usableCount === 0) return;
        const key = `${node.mesh}:${k}`;
        let geo = meshCache.get(key);
        if (!geo) {
          const positions = readAccessorFloat(model, p.attributes.POSITION, bin);
          const idx = Uint32Array.from(triangleList(model, bin, p));
          const vb = device.createBuffer({ size: positions.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
          device.queue.writeBuffer(vb, 0, positions);
          const ib = device.createBuffer({ size: Math.max(16, idx.byteLength), usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
          device.queue.writeBuffer(ib, 0, idx);
          geo = { vb, ib, count: idx.length };
          meshCache.set(key, geo);
          temp.push(vb, ib);
        }
        const material = p.material >= 0 ? model.materials[p.material] : null;
        const colour = material ? material.pbrMetallicRoughness.baseColorFactor : [0.8, 0.8, 0.8, 1];
        const data = new Float32Array([
          world[0], world[4], world[8], world[12],
          world[1], world[5], world[9], world[13],
          world[2], world[6], world[10], world[14],
          colour[0], colour[1], colour[2], 1,
        ].map(Math.fround));
        const ub = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(ub, 0, data);
        temp.push(ub);
        pass.setPipeline(material && material.doubleSided ? pipes.both : det < 0 ? pipes.mirrored : pipes.normal);
        pass.setBindGroup(0, device.createBindGroup({ layout: drawLayout, entries: [{ binding: 0, resource: { buffer: ub } }] }));
        pass.setVertexBuffer(0, geo.vb);
        pass.setIndexBuffer(geo.ib, 'uint32');
        pass.drawIndexed(geo.count);
      });
    }
    for (const c of node.children) walk(c, world);
  };
  for (const r of sceneRoots(model)) walk(r, null);
  pass.end();
  device.queue.submit([enc.finish()]);
  return { destroy: () => temp.forEach((b) => b.destroy()) };
}
