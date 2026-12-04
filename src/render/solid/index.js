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

// Solid mode (job J2b; view modes design, sections 1.1 and 3.1): Flat's draws, lit from the file's normals where it has them.
//   createSolidRenderer()   name 'solid'
// What it draws is what Flat draws: the view's one Culler (no `cullOptions`), the same cull state per bucket (back faces culled,
// mirrored nodes and double-sided materials as Flat does them), the same occlusion history, the same two-pass frame. What differs is
// the shading, in solid.wgsl: the world normal of a vertex from NORMAL (interpolated, renormalised, turned to face the viewer on a
// double-sided face) with Flat's own sun and sky terms; a primitive without NORMAL gets Flat's colour to the bit.
// The wire overlay is `wireEdge()` / `wireInk()` of src/core/wgsl/edges.wgsl; `setToggles({ wire })` switches it. It is a toggle, not a
// mode, but not a uniform flag either (design 1.2 proposed one): the overlay's barycentric corner is one more interpolant, and on the
// built-in GPU, where the vertex stage is the limit, three interpolants are a measurable part of the frame (brief 31). So the module is
// made twice, the lines of solid.wgsl that end in `// @wire` kept in one and stripped from the other, both sets of pipelines are
// compiled in `init`, and the toggle picks the set. Switching costs nothing.
//
// Vertex reuse (`createSolidRenderer({ reuse: true })`, the page option ?reuse=1): as in Flat (src/render/flat/index.js), the view's Culler makes the index
// stream and, when `f.draws.index` is not null, the buckets are drawn indexed through a set of pipelines whose constant INDEXED is true, on the module without
// the overlay's lines. The overlay's pipelines stay non-indexed (their `wireBary(vi)` is the corner of the triangle, which a shared vertex does not have), so
// while the overlay is on the Culler is not asked for a stream at all and the draw is today's, in cost and in corners.
//
// Per-scene state: none. The scene's tables reach the draw through `f.sceneGroup`, the lists through `f.draws`; the bind groups of the
// lists are made again whenever the cull replaced its buffers (a new scene gets a new Culler), so nothing here is rebuilt on 'reset'
// or 'swap' and the renderer does not subscribe to them.
//
// The renderer interface (view modes design, section 8.2): see src/render/flat/index.js, whose passes and targets this shares.
// Register with `renderers: { flat, solid: createSolidRenderer }` and give `loadShaders` the list `SOLID_WGSL` (tests/lib/engine.js
// `makeFrame({ wgsl: [SOLID_WGSL] })` does).

import { composeShader } from '../../core/shadertext.js';
import { isBroken } from '../../core/testhooks.js';

/** This renderer's own WGSL files, `{ name: absolute URL }`, for `loadShaders`. */
export const SOLID_WGSL = { solid: new URL('./solid.wgsl', import.meta.url).href };

/** A line of solid.wgsl that belongs to the overlay: `// @wire` at the end of the line, or followed by a colon (a note). Any other mention of the marker is text. */
const WIRE_MARK = /\/\/ @wire(:|\s*$)/;

const SECTIONS = ['types', 'frame', 'shade', 'pool', 'pull', 'bindings', 'attrs', 'vertex'];

/** The width of a wire overlay line in pixels (the same as Wire mode's: a shared edge; a silhouette edge shows half of it). */
export const SOLID_WIRE_WIDTH_PX = 1.5;

/** Text with `from` replaced by `to`; a planted break must change the text, so a `from` that is not there is an error. */
function patch(text, from, to) {
  if (!text.includes(from)) throw new Error(`planted break cannot find "${from}" in the shader text`);
  return text.replace(from, to);
}

/** @param {{ reuse?: boolean }} [opts] reuse: draw indexed through the Culler's index stream where it offers one, while the overlay is off (compiles the indexed pipelines too) */
export function createSolidRenderer({ reuse = false } = {}) {
  let ctx = null;
  let pipelines = []; // [overlay on][bucket]
  let indexedPipelines = []; // [bucket]: the overlay-off pipelines with INDEXED, only with the option `reuse`
  let wasIndexed = false; // planted break: the choice of pipeline is remembered
  let firstIndex = null; // planted break: the first pass's indexed draw, used again in the second
  let listLayout = null;
  let bucketBuffers = []; // [phase][bucket]: the first entry of the bucket's list, as a uniform
  let groups = [null, null]; // [phase][bucket]: bind groups of the lists
  let groupLists = [null, null]; // the buffer each phase's groups were made for
  let groupCaps = [0, 0]; // and the list capacity their bucket uniforms were written for
  let params = null; // the line width of the overlay, written every frame
  let wire = false;
  const paramData = new Float32Array(4);

  async function init(c) {
    ctx = c;
    const dev = c.device;
    listLayout = dev.createBindGroupLayout({
      label: 'solid lists',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      ],
    });
    let own = c.shaders.solid;
    if (isBroken('normal-not-normalised')) own = patch(own, 'n = i.wn * inverseSqrt(len2);', 'n = i.wn;'); // planted break: the interpolated normal is not made a unit vector again
    if (isBroken('solid-missing-normal-not-flat')) own = patch(own, 'if (len > 0.0) { n = n / len; } else { n = vec3f(0.0, 1.0, 0.0); }', 'n = vec3f(0.0, 1.0, 0.0);'); // planted break: without a normal the surface faces up, not Flat's derivative normal
    if (isBroken('solid-backface-normal')) own = patch(own, 'if (!front) { n = -n; }', ''); // planted break: the back of a double-sided face keeps the front's normal
    if (isBroken('solid-flip-by-view')) own = patch(own, 'if (!front) { n = -n; }', 'if (dot(n, i.rel) > 0.0) { n = -n; }'); // planted break: the stored normal is turned by Flat's rule (towards the viewer, whichever way the face is wound) and not by the side of the face that is seen
    if (isBroken('indexed-slot-decode-wrong')) own = patch(own, 'slot = vi % DRAW_SLOTS;', 'slot = vi % CLUSTER_TRIS;'); // planted break: the slot is taken modulo the triangles of a cluster, not its three vertices each
    if (isBroken('solid-mirror-facing')) own = patch(own, 'if (DOUBLE && (nd.flags & NODE_MIRRORED) != 0u) { o.wn = -o.wn; }', ''); // planted break: a mirrored double-sided node is turned the wrong way
    const layout = dev.createPipelineLayout({ bindGroupLayouts: [c.sceneLayout, c.frameLayout, listLayout] });
    const make = (withWire, indexed = false) => {
      const text = own.split('\n').filter((line) => withWire || !WIRE_MARK.test(line)).join('\n'); // lines are CRLF or LF: `\s*$` takes the \r
      const code = composeShader(c.shaders.scene, SECTIONS, { pages: c.pages, extra: `${c.shaders.edges}\n${text}` });
      const module = dev.createShaderModule({ label: withWire ? 'solid with wire overlay' : 'solid', code });
      return Promise.all([0, 1, 2].map((bucket) => dev.createRenderPipelineAsync({
        label: `solid${withWire ? ' wire' : ''}${indexed ? ' indexed' : ''} bucket ${bucket}`,
        layout,
        vertex: { module, entryPoint: 'vs', constants: { DOUBLE: bucket === 2 ? 1 : 0, INDEXED: indexed ? 1 : 0 } },
        fragment: { module, entryPoint: 'fs', targets: [{ format: c.colorFormat }] },
        primitive: { topology: 'triangle-list', cullMode: bucket === 2 ? 'none' : 'back', frontFace: bucket === 1 ? 'cw' : 'ccw' },
        depthStencil: { format: c.depth.format, depthWriteEnabled: true, depthCompare: c.depth.compare },
        multisample: { count: c.msaa },
      })));
    };
    const made = await Promise.all([make(false), make(true), reuse ? make(false, true) : []]);
    pipelines = [made[0], made[1]]; // [overlay off, overlay on][bucket]
    indexedPipelines = made[2];
    bucketBuffers = [0, 1].map((phase) => [0, 1, 2].map((b) => dev.createBuffer({ label: `solid bucket ${b} of phase ${phase + 1}`, size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })));
    params = dev.createBuffer({ label: 'solid params', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  /** The bind groups of a phase's three lists; made again when the cull replaced its buffers or changed its capacity. */
  function listGroups(phase, draws) {
    if (groups[phase] && isBroken('solid-keeps-list-groups')) return groups[phase]; // planted break: the groups of the file shown before stay, on the buffers the cull has freed
    if (groupLists[phase] === draws.lists && groupCaps[phase] === draws.listCap && groups[phase]) return groups[phase];
    groups[phase] = bucketBuffers[phase].map((buffer, b) => {
      ctx.device.queue.writeBuffer(buffer, 0, new Uint32Array([b * draws.listCap, 0, 0, 0]));
      return ctx.device.createBindGroup({
        layout: listLayout,
        entries: [{ binding: 0, resource: { buffer: draws.lists } }, { binding: 1, resource: { buffer } }, { binding: 2, resource: { buffer: params } }],
      });
    });
    groupLists[phase] = draws.lists;
    groupCaps[phase] = draws.listCap;
    return groups[phase];
  }

  /** The toggles: only the wire overlay means anything here. */
  function setToggles(t) {
    wire = !!(t && t.wire) && !isBroken('solid-wire-overlay-missing'); // planted break: the overlay toggle does nothing
  }

  /** Before the view's cull: this frame's line width (the ink is `wireInk` of the colour, in the shader). */
  function prepare() {
    paramData.set([SOLID_WIRE_WIDTH_PX, 0, 0, 0]);
    ctx.device.queue.writeBuffer(params, 0, paramData);
  }

  function render(f) {
    const first = f.pass === 'first';
    const second = f.pass === 'second';
    const timed = f.timing && f.timing.writes(second ? 'draw2' : 'draw', 'both');
    const pass = f.encoder.beginRenderPass({
      label: `solid ${f.pass}`,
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
      // indexed where the Culler made this phase's stream and the overlay is off; decided at every pass, from what it offers now
      if (first) firstIndex = f.draws.index;
      const offered = second && isBroken('indexed-phase1-lists') ? firstIndex : f.draws.index; // planted break: the second pass draws the first's indexed arguments
      const ix = reuse && (!wire || isBroken('solid-overlay-indexed')) ? offered : null; // planted break: the overlay's draw is indexed too (its pipelines are not)
      const indexedNow = ix !== null;
      if (indexedNow) wasIndexed = true;
      const set = wire ? pipelines[1] : (isBroken('indexed-flag-stale') ? wasIndexed : indexedNow) ? indexedPipelines : pipelines[0]; // planted break: once drawn indexed, always the indexed pipelines
      pass.setBindGroup(0, f.sceneGroup);
      pass.setBindGroup(1, f.frameGroup);
      if (ix) pass.setIndexBuffer(ix.buffer, 'uint32');
      for (let b = 0; b < 3; b++) {
        if (b === 2 && isBroken('solid-skips-bucket')) continue; // planted break: the double-sided bucket is not drawn
        pass.setPipeline(set[b]);
        pass.setBindGroup(2, lists[b]);
        if (ix) pass.drawIndexedIndirect(ix.args, ix.offset(b)); else pass.drawIndirect(f.draws.args, b * 16);
      }
    }
    pass.end();
  }

  return {
    name: 'solid',
    init,
    ready: () => true, // its pipelines are compiled when `init` resolves
    resize() {},
    setToggles,
    keepDepth: () => false,
    sceneChanged() {},
    ...(reuse ? { cullOptions: () => ({ indexed: !wire || isBroken('solid-overlay-indexed') }) } : {}), // while the overlay is on the draw is non-indexed: the Culler makes no stream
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
      groupCaps = [0, 0];
    },
  };
}
