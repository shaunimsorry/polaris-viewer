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

// Vertex reuse, the core (brief 39): the canonical slot table built at load and the index stream a Culler makes each frame
// (team/notes/vertex-reuse-design.md). Nothing here draws indexed: the renderers still draw non-indexed. The table is compared
// with a CPU reference, the stream with the CPU expansion of the lists the cull read back, and the vertex stage's view of the
// two (the same vertex, the same clipping) is run on the GPU.

import { makeFrame, openBytes, readBuffer } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh, boxData, gridData } from './lib/synth.js';
import { createFlatRenderer } from '../src/render/flat/index.js';
import { loadGlb, readAccessor } from '../src/core/gltf.js';
import { composeShader } from '../src/core/shadertext.js';

const deg = Math.PI / 180;
const SLOTS = 384;

/** Flat, with the view's Culler asked to make the index stream every frame (what VR2's renderers will do). */
function indexedFlat(c) {
  const r = createFlatRenderer(c);
  r.cullOptions = () => ({ indexed: true });
  return r;
}

const material = (w, rgb, extra = {}) => w.material({ pbrMetallicRoughness: { baseColorFactor: [...rgb, 1], metallicFactor: 0 }, ...extra });

function rng(seed) {
  let s = seed >>> 0;
  return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296 * 8 - 4; };
}

/**
 * Meshes that exercise the table: a grid of exactly one cluster (shared vertices), a grid of three clusters with a short last one, a u32 grid, a
 * non-indexed list of 130 triangles (no sharing, a cluster of 2 at the end), a mesh whose triangles repeat an index, and a box (12 triangles, 8
 * vertices, a short only cluster) used by a field of nodes: some mirrored, some with a double-sided material. Spread over a plane in front of a
 * camera that looks at the middle, so that moving the camera brings new items in.
 */
function reuseFile() {
  const w = new GlbWriter();
  const plain = material(w, [0.7, 0.7, 0.2]);
  const two = material(w, [0.2, 0.7, 0.7], { doubleSided: true });
  const box = addMesh(w, boxData(), { material: plain });
  const boxTwo = addMesh(w, boxData(), { material: two });
  const nodes = [];
  const cols = 30;
  const rows = 4;
  for (let k = 0; k < cols * rows; k++) {
    nodes.push(w.node({
      mesh: k % 7 === 3 ? boxTwo : box,
      translation: [((k % cols) - cols / 2) * 3, 0.5, (Math.floor(k / cols) - rows / 2) * 3 - 12],
      scale: k % 5 === 2 ? [-1, 1, 1] : [1, 1, 1],
    }));
  }
  const place = (mesh, x, z, extra = {}) => nodes.push(w.node({ mesh, translation: [x, 0, z], ...extra }));
  place(addMesh(w, gridData(8, 6), { material: plain }), -12, 6); // 128 triangles: one full cluster
  place(addMesh(w, gridData(12, 8, 0.3), { material: plain }), -2, 6); // 288 triangles: 128, 128, 32
  place(addMesh(w, gridData(5, 4), { material: plain, indexArray: Uint32Array }), 8, 6); // u32 indices, 50 triangles
  const r = rng(11);
  const listPositions = new Float32Array(130 * 9);
  for (let i = 0; i < listPositions.length; i++) listPositions[i] = r();
  place(w.mesh([{ attributes: { POSITION: w.accessor(listPositions, 'VEC3') }, material: plain }]), 16, 6); // not indexed: 128 + 2 triangles
  const dupPositions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  place(addMesh(w, { positions: dupPositions, indices: new Uint16Array([0, 0, 1, 2, 2, 1, 0, 1, 2]), min: [0, 0, 0], max: [1, 1, 0] }, { material: plain }), 22, 6); // repeats inside a triangle
  const wedge = addMesh(w, gridData(8, 6), { material: two });
  place(wedge, -22, 6, { scale: [-1, 1, 1] }); // a mirrored double-sided grid
  w.scene(nodes);
  return w.build();
}

/** A file with a node and no mesh: no work items. */
function emptyFile() {
  const w = new GlbWriter();
  w.scene([w.node({})]);
  return w.build();
}

/** The primitives of the scene's plans, in the order of `scene.primSlots` (a mesh counts when a live node uses it, in node order). */
function primitivesInOrder(scene) {
  const model = scene.model;
  const seen = new Set();
  const out = [];
  for (const i of scene.graph.order) {
    const m = model.nodes[i].mesh;
    if (m < 0 || seen.has(m)) continue;
    seen.add(m);
    for (const p of model.meshes[m].primitives) out.push(p);
  }
  return out;
}

/** The canonical slots of one cluster from its index numbers: the first slot with the same vertex; every slot past the triangles gets the dead slot. */
function canonicalOf(idx, first, tri) {
  const out = new Uint16Array(SLOTS);
  const n = tri * 3;
  for (let s = 0; s < SLOTS; s++) {
    if (s >= n) { out[s] = n; continue; }
    let j = 0;
    while (idx[first + j] !== idx[first + s]) j++;
    out[s] = j;
  }
  return out;
}

/** The index numbers of every primitive of the scene by prims-table slot (a non-indexed primitive: 0, 1, 2 ...). */
function indexArrays(scene, bin) {
  const T = scene.tables;
  const prims = primitivesInOrder(scene);
  if (prims.length !== scene.primSlots.length) throw new Error('the test file has a primitive that is not drawn');
  const bySlot = new Map();
  prims.forEach((p, i) => {
    const slot = scene.primSlots[i];
    if (p.indices >= 0) bySlot.set(slot, readAccessor(scene.model, p.indices, bin));
    else bySlot.set(slot, Uint32Array.from({ length: T.prims.u32[slot * 8 + 4] }, (_, k) => k));
  });
  return bySlot;
}

/** The reference rows of clusters [first, first + count): `Map` of cluster slot to its 384 canonical slots, from the CPU mirror of the cluster table. */
function referenceRows(scene, bin, first, count) {
  const T = scene.tables;
  const idx = indexArrays(scene, bin);
  const rows = new Map();
  for (let c = first; c < first + count; c++) {
    rows.set(c, canonicalOf(idx.get(T.clusters.u32[c * 12 + 8]), T.clusters.u32[c * 12 + 3], T.clusters.u32[c * 12 + 7]));
  }
  return rows;
}

/** The table as it is on the GPU: cluster slot -> its 384 canonical slots (two u16 to a word). */
async function readTable(env, scene, slots) {
  const words = new Uint32Array(await readBuffer(env.device, scene.reuse.canon, slots * SLOTS * 2));
  const rows = new Map();
  for (let c = 0; c < slots; c++) {
    const row = new Uint16Array(SLOTS);
    for (let s = 0; s < SLOTS; s++) row[s] = (words[c * (SLOTS / 2) + (s >> 1)] >>> ((s & 1) * 16)) & 0xffff;
    rows.set(c, row);
  }
  return rows;
}

/** Compare the table with the reference rows; reports the first row that differs, and how many. */
function compareRows(ctx, got, want, what) {
  let bad = 0;
  let first = null;
  for (const [c, row] of want) {
    const g = got.get(c);
    for (let s = 0; s < SLOTS; s++) {
      if (g[s] !== row[s]) { bad++; if (!first) first = `cluster ${c} slot ${s}: ${g[s]}, expected ${row[s]}`; break; }
    }
  }
  ctx.assert(bad === 0, `${what}: ${bad} of ${want.size} rows differ (first: ${first})`);
}

/** The camera views of a scenario: the middle of the plane, then moved along it. */
const view = (x) => ({ target: [x, 0, -4], distance: 40, azimuth: 0, elevation: 55 * deg });

/** One frame, drawn and finished. */
async function draw(env) {
  env.frame.renderFrame();
  await env.frame.whenIdle();
}

/**
 * Check the stream and the indexed arguments a Culler wrote against the CPU expansion of its lists: for each phase it ran, the buckets one after
 * the other from the end of the phase before, every listed work item's 384 entries = work item * 384 + canonical slot of its cluster.
 * @returns {{ counts: number[][] }} the bucket counts per phase
 */
async function checkStream(ctx, culler, scene, rows, { phases, what = 'stream' }) {
  const back = await culler.readBack();
  const ix = await culler.readIndex();
  ctx.assert(ix !== null, `${what}: the Culler has written no stream`);
  const T = scene.tables;
  let base = 0;
  let wrong = 0;
  let first = null;
  const counts = [];
  for (let phase = 0; phase < phases; phase++) {
    const ph = back.phases[phase];
    counts.push(ph.counts);
    let run = base;
    for (let b = 0; b < 3; b++) {
      const n = ph.counts[b];
      const at = (phase * 3 + b) * 5;
      const args = Array.from(ix.args.slice(at, at + 5));
      ctx.eq(args.join(','), [n * SLOTS, 1, run * SLOTS, 0, 0].join(','), `${what}: phase ${phase + 1} bucket ${b}: indexed args (count, instances, first index, base vertex, first instance)`);
      for (let i = 0; i < n; i++) {
        const w = ph.lists[b][i];
        const row = rows.get(T.work.u32[w * 2]);
        for (let s = 0; s < SLOTS; s++) {
          const got = ix.stream[(run + i) * SLOTS + s];
          if (got !== w * SLOTS + row[s]) { wrong++; if (!first) first = `phase ${phase + 1} bucket ${b} entry ${i} (work item ${w}) slot ${s}: ${got}, expected ${w * SLOTS + row[s]}`; }
        }
      }
      run += n;
    }
    base = run;
  }
  ctx.assert(wrong === 0, `${what}: ${wrong} stream entries differ from the expansion of the lists (first: ${first})`);
  return { counts, back, ix };
}

/** Load the test file into a frame whose Flat asks for the stream; the table's reference rows come with it. */
async function open(ctx, { occlusion, width = 0, bytes = reuseFile() } = {}) {
  const env = await makeFrame(ctx, { occlusion, sceneOptions: { canonTable: true }, renderers: { flat: indexedFlat } });
  if (width) env.frame.culler.dispatchWidth = width;
  const opened = await openBytes(env.frame, bytes);
  const scene = env.frame.scene;
  const rows = referenceRows(scene, opened.bin, opened.info.firstCluster, opened.info.clusters);
  return { env, scene, rows, ...opened };
}

/** Frames of a scenario with occlusion on: all items in phase 2, then a still view (phase 1), then a move that brings new items into phase 2. */
async function motion(env) {
  env.frame.camera.setView(view(0));
  await draw(env);
  await draw(env);
  env.frame.camera.setView(view(30));
  await draw(env);
}

export const tests = [
  {
    name: 'reuse: the canonical table equals a CPU reference: the first slot with the same vertex, the dead slot past the triangles, in shared, unshared, u32 and short clusters',
    break: 'reuse-canon-wrong',
    rule: async (ctx) => {
      const { env, scene, rows, info } = await open(ctx, { occlusion: true });
      try {
        ctx.assert(scene.reuse !== null, 'the scene has a table');
        ctx.eq(scene.reuse.slots, info.firstCluster + info.clusters, 'cluster slots the table covers');
        ctx.eq(scene.reuse.canon.size, scene.reuse.slots * 768, 'bytes of the table: 768 per cluster');
        let reused = 0;
        for (const row of rows.values()) for (let s = 0; s < SLOTS; s++) if (row[s] < s) reused++;
        ctx.assert(reused > 1000, `the file has vertices that are used more than once (${reused} slots point back)`);
        compareRows(ctx, await readTable(env, scene, scene.reuse.slots), rows, 'the table');
      } finally { env.done(); }
    },
  },
  {
    name: 'reuse: a slot of the table is the same vertex, and clipped alike, as the slot it stands for (the vertex stage run on every slot of every work item)',
    break: 'reuse-dead-slot-drawn',
    rule: async (ctx) => {
      const { env, scene } = await open(ctx, { occlusion: true });
      try {
        const dev = env.device;
        const pages = scene.pages;
        const need = pages + 6 + 1;
        const have = dev.limits.maxStorageBuffersPerShaderStage;
        ctx.assert(have >= need, `a compute stage allows ${have} storage buffers, this test needs ${need}`);
        const C = GPUShaderStage.COMPUTE;
        const ro = (binding) => ({ binding, visibility: C, buffer: { type: 'read-only-storage' } });
        const l0 = dev.createBindGroupLayout({ entries: [...Array.from({ length: pages }, (_, i) => ro(i)), ...[4, 5, 6, 7, 8, 9].map(ro)] });
        const l2 = dev.createBindGroupLayout({ entries: [{ binding: 0, visibility: C, buffer: { type: 'storage' } }, { binding: 1, visibility: C, buffer: { type: 'uniform' } }] });
        const code = composeShader(env.shaders.scene, ['types', 'frame', 'pool', 'pull', 'bindings', 'vertex'], {
          pages,
          extra: `
@group(2) @binding(0) var<storage, read_write> data: array<atomic<u32>>; // a copy of the table, then (one storage binding fewer) the verdict: slots that differ, the first of them (item * 384 + slot)
@group(2) @binding(1) var<uniform> limit: vec4u;                           // x: work items, y: words of the table
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let t = g.x + g.y * 65535u * 64u;
  if (t >= limit.x * DRAW_SLOTS) { return; }
  let w = t / DRAW_SLOTS;
  let s = t % DRAW_SLOTS;
  let word = atomicLoad(&data[work[w].x * (DRAW_SLOTS / 2u) + s / 2u]);
  let a = clusterVertex(w, s);
  let b = clusterVertex(w, (word >> ((s & 1u) * 16u)) & 0xffffu);
  if (a.ok != b.ok || a.vertex != b.vertex || a.prim != b.prim) { atomicAdd(&data[limit.y], 1u); atomicMin(&data[limit.y + 1u], t); }
}`,
        });
        const pipeline = await dev.createComputePipelineAsync({
          layout: dev.createPipelineLayout({ bindGroupLayouts: [l0, env.frame.frameLayout, l2] }),
          compute: { module: dev.createShaderModule({ code }), entryPoint: 'main' },
        });
        const T = scene.tables;
        const g0 = dev.createBindGroup({
          layout: l0,
          entries: [
            ...scene.poolBuffers(pages).map((buffer, i) => ({ binding: i, resource: { buffer } })),
            ...['nodes', 'prims', 'items', 'materials', 'clusters', 'work'].map((name, i) => ({ binding: 4 + i, resource: { buffer: T[name].buffer } })),
          ],
        });
        const tableBytes = scene.reuse.canon.size;
        const data = dev.createBuffer({ size: tableBytes + 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
        dev.queue.writeBuffer(data, tableBytes, new Uint32Array([0, 0xffffffff, 0, 0]));
        const limit = dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        dev.queue.writeBuffer(limit, 0, new Uint32Array([scene.numWork, tableBytes / 4, 0, 0]));
        const g2 = dev.createBindGroup({ layout: l2, entries: [{ binding: 0, resource: { buffer: data } }, { binding: 1, resource: { buffer: limit } }] });
        env.frame.camera.setView(view(0));
        await draw(env); // the frame uniform: no flag that changes what a vertex is
        const enc = dev.createCommandEncoder();
        enc.copyBufferToBuffer(scene.reuse.canon, 0, data, 0, tableBytes);
        const pass = enc.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, g0);
        pass.setBindGroup(1, env.frame.frameGroup);
        pass.setBindGroup(2, g2);
        const groups = Math.ceil((scene.numWork * SLOTS) / 64);
        pass.dispatchWorkgroups(Math.min(groups, 65535), Math.ceil(groups / 65535));
        pass.end();
        dev.queue.submit([enc.finish()]);
        const out = new Uint32Array((await readBuffer(dev, data, tableBytes + 8)).slice(tableBytes));
        data.destroy();
        limit.destroy();
        ctx.eq(out[0], 0, `slots whose canonical slot is not the same vertex or is clipped differently (first: item ${Math.floor(out[1] / SLOTS)}, slot ${out[1] % SLOTS})`);
      } finally { env.done(); }
    },
  },
  {
    name: 'reuse: the table kernel\'s 2D dispatch (a row of 4 workgroups) builds every cluster',
    break: 'reuse-canon-dispatch-1d',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, { occlusion: true, sceneOptions: { canonTable: true }, renderers: { flat: indexedFlat } });
      try {
        env.frame.scene.bounds.dispatchWidth = 4; // more than 4 clusters: the dispatch has several rows
        const opened = await openBytes(env.frame, reuseFile());
        const scene = env.frame.scene;
        ctx.assert(opened.info.clusters > 8, `the file has ${opened.info.clusters} clusters`);
        compareRows(ctx, await readTable(env, scene, scene.reuse.slots), referenceRows(scene, opened.bin, opened.info.firstCluster, opened.info.clusters), 'the table');
      } finally { env.done(); }
    },
  },
  {
    name: 'reuse: the index stream equals the expansion of the lists in both phases, buckets packed, after the camera moved [occlusion on]',
    break: 'reuse-stream-unpacked',
    rule: async (ctx) => {
      const { env, scene, rows } = await open(ctx, { occlusion: true });
      try {
        await motion(env);
        const { counts } = await checkStream(ctx, env.frame.culler, scene, rows, { phases: 2 });
        ctx.assert(counts[0].reduce((a, b) => a + b) > 0 && counts[1].reduce((a, b) => a + b) > 0, `both phases have work items: ${JSON.stringify(counts)}`);
        ctx.assert([0, 1, 2].every((b) => counts[0][b] + counts[1][b] > 0), `every bucket is used: ${JSON.stringify(counts)}`);
        const d1 = env.frame.culler.draws(1);
        const d2 = env.frame.culler.draws(2);
        ctx.assert(d1.index && d2.index, 'both phases offer an indexed draw');
        ctx.assert(d1.index.buffer === scene.reuse.stream && d2.index.buffer === scene.reuse.stream, 'the one stream of the scene');
        ctx.assert(d1.index.args === d2.index.args, 'the arguments of both phases are in one buffer');
        ctx.eq([d1.index.offset(0), d1.index.offset(2), d2.index.offset(0), d2.index.offset(2)].join(','), '0,40,60,100', 'argument offsets (phase, bucket) * 20 bytes');
        ctx.assert(d1.lists && d1.args && d1.listCap > 0 && d2.lists && d2.args, 'the draws still carry lists and args');
      } finally { env.done(); }
    },
  },
  {
    name: 'reuse: the stream of phase 1 is intact after phase 2 has written its own',
    break: 'reuse-phase2-overwrites',
    rule: async (ctx) => {
      const { env, scene, rows } = await open(ctx, { occlusion: true });
      try {
        await motion(env);
        const back = await env.frame.culler.readBack();
        const n1 = back.phases[0].counts.reduce((a, b) => a + b);
        const n2 = back.phases[1].counts.reduce((a, b) => a + b);
        ctx.assert(n1 > 0 && n2 > 0, `phase 1 lists ${n1} work items and phase 2 ${n2}`);
        const ix = await env.frame.culler.readIndex();
        const T = scene.tables;
        let run = 0;
        let wrong = 0;
        for (let b = 0; b < 3; b++) {
          for (let i = 0; i < back.phases[0].counts[b]; i++, run++) {
            const w = back.phases[0].lists[b][i];
            const row = rows.get(T.work.u32[w * 2]);
            for (let s = 0; s < SLOTS; s++) if (ix.stream[run * SLOTS + s] !== w * SLOTS + row[s]) wrong++;
          }
        }
        ctx.eq(wrong, 0, `entries of phase 1's range that phase 2 changed (of ${n1 * SLOTS})`);
        ctx.eq(ix.args[15 + 2], n1 * SLOTS, 'phase 2 starts after the n1 work items of phase 1 (bucket 0)');
      } finally { env.done(); }
    },
  },
  {
    name: 'reuse: with occlusion off the one phase has an index stream, the same as the expansion of its lists',
    break: 'reuse-one-phase-missing',
    rule: async (ctx) => {
      const { env, scene, rows } = await open(ctx, { occlusion: false });
      try {
        env.frame.camera.setView(view(0));
        await draw(env);
        const { counts } = await checkStream(ctx, env.frame.culler, scene, rows, { phases: 1 });
        ctx.assert(counts[0].reduce((a, b) => a + b) > 50, `work items drawn: ${counts[0]}`);
        const d = env.frame.culler.draws(1);
        ctx.assert(d.index && d.index.buffer === scene.reuse.stream, 'the draw offers the stream');
      } finally { env.done(); }
    },
  },
  {
    name: 'reuse: the index pass\'s 2D dispatch (a row of 3 workgroups) fills the whole stream [occlusion on]',
    break: 'reuse-expand-dispatch-1d',
    rule: async (ctx) => {
      const { env, scene, rows } = await open(ctx, { occlusion: true, width: 3 });
      try {
        await motion(env);
        const { counts } = await checkStream(ctx, env.frame.culler, scene, rows, { phases: 2 });
        ctx.assert(counts[0].reduce((a, b) => a + b) + counts[1].reduce((a, b) => a + b) > 12, `work items listed: ${JSON.stringify(counts)}`);
      } finally { env.done(); }
    },
  },
  {
    name: 'reuse: the indexed arguments are cleared where the arguments are: a frame with no work items after one with many',
    break: 'reuse-args-stale',
    rule: async (ctx) => {
      const { env } = await open(ctx, { occlusion: true });
      try {
        const culler = env.frame.culler;
        await motion(env);
        const before = new Uint32Array(await readBuffer(env.device, culler.ixBuf.iargs, 120));
        ctx.assert(before.some((v) => v !== 0), 'the arguments of the busy frames are not empty');
        await openBytes(env.frame, emptyFile()); // the scene is reset: no work items
        ctx.eq(env.frame.scene.numWork, 0, 'work items of the empty file');
        ctx.assert(culler.ixBuf !== null, 'the Culler kept its argument buffer through the reload');
        await draw(env);
        const after = new Uint32Array(await readBuffer(env.device, culler.ixBuf.iargs, 120));
        ctx.eq(Array.from(after).join(','), new Array(30).fill(0).join(','), 'the indexed arguments after a frame with no work items');
        ctx.assert(culler.draws(1).index === null, 'no indexed draw without work items');
      } finally { env.done(); }
    },
  },
  {
    name: 'reuse: one stream per scene, written by every indexed Culler in turn; a Culler\'s draw offers it only while that Culler wrote it last',
    break: 'reuse-stream-stamp-ignored',
    rule: async (ctx) => {
      const { env, scene, rows } = await open(ctx, { occlusion: false });
      try {
        const f = env.frame;
        const made = f.makeCuller({ role: 'shadow0', indexed: true });
        await made.ready;
        f.camera.setView(view(0));
        await draw(env);
        const viewDraw = f.culler.draws(1);
        ctx.assert(viewDraw.index !== null, 'the view\'s draw offers the stream after its own frame');
        await checkStream(ctx, f.culler, scene, rows, { phases: 1, what: 'the view\'s stream' });
        // a made Culler culls and writes the stream: now it is the last writer
        made.write(f.camera, f.look, f.size);
        const enc = env.device.createCommandEncoder();
        made.culler.encode(enc, { scene: f.scene, frameGroup: made.frameGroup, timing: null });
        env.device.queue.submit([enc.finish()]);
        const madeDraw = made.culler.draws(1);
        ctx.assert(madeDraw.index !== null, 'the made Culler\'s draw offers the stream');
        ctx.assert(madeDraw.index.buffer === scene.reuse.stream, 'it is the scene\'s one stream');
        ctx.assert(madeDraw.index.args !== viewDraw.index.args, 'but its arguments are its own');
        ctx.assert(f.culler.draws(1).index === null, 'the view\'s draw offers nothing: another Culler wrote the stream last');
        await checkStream(ctx, made.culler, scene, rows, { phases: 1, what: 'the made Culler\'s stream' });
        // the view draws again and is the last writer again
        await draw(env);
        ctx.assert(f.culler.draws(1).index !== null, 'the view offers the stream again after its next frame');
        ctx.assert(made.culler.draws(1).index === null, 'and the made Culler no longer does');
        // a Culler that is not asked for it makes no stream and offers none
        const plain = f.makeCuller({ role: 'picker' });
        await plain.ready;
        plain.write(f.camera, f.look, f.size);
        const enc2 = env.device.createCommandEncoder();
        plain.culler.encode(enc2, { scene: f.scene, frameGroup: plain.frameGroup, timing: null });
        env.device.queue.submit([enc2.finish()]);
        ctx.assert(plain.culler.draws(1).index === null, 'a Culler without the option has no indexed draw');
        ctx.assert(f.culler.draws(1).index !== null, 'and does not take the stream from the view');
      } finally { env.done(); }
    },
  },
  {
    name: 'reuse: new clusters of an edit get their rows of the table, which grows to reach them, and the old rows stay',
    break: 'reuse-edit-no-table',
    rule: async (ctx) => {
      const { env, scene, bin, info } = await open(ctx, { occlusion: true });
      try {
        const T = scene.tables;
        const oldSlots = scene.reuse.slots;
        // the biggest grid again, cut at triangle 64 into clusters of 128, 128, 5 triangles (cluster records as `load` writes them)
        let big = 0;
        for (let c = info.firstCluster; c < info.firstCluster + info.clusters; c++) if (T.clusters.u32[c * 12 + 7] === 32) big = c; // the short last cluster of the 288-triangle grid
        const prim = T.clusters.u32[big * 12 + 8];
        const added = [[64 * 3, 128], [192 * 3, 96], [250 * 3, 5]];
        const first = T.clusters.alloc(added.length);
        added.forEach(([from, tri], k) => {
          T.clusters.u32[(first + k) * 12 + 3] = from;
          T.clusters.u32[(first + k) * 12 + 7] = tri;
          T.clusters.u32[(first + k) * 12 + 8] = prim;
        });
        scene.flush();
        ctx.assert(first + added.length > oldSlots, 'the new clusters lie past the table');
        await scene.addClusters(first, added.length);
        ctx.eq(scene.reuse.slots, first + added.length, 'cluster slots the table covers after the edit');
        const want = referenceRows(scene, bin, info.firstCluster, first + added.length - info.firstCluster);
        compareRows(ctx, await readTable(env, scene, scene.reuse.slots), want, 'the table after the edit (old rows and new)');
      } finally { env.done(); }
    },
  },
  {
    name: 'reuse: the table goes with its scene: dropped when the scene is reset and when a reload swaps it out, and the new scene has a table of its own file',
    break: 'reuse-table-kept',
    rule: async (ctx) => {
      const { env, scene } = await open(ctx, { occlusion: true });
      try {
        const f = env.frame;
        const watch = (buffer) => { const state = { destroyed: false }; const d = buffer.destroy.bind(buffer); buffer.destroy = () => { state.destroyed = true; d(); }; return state; };
        // an index stream exists after a frame
        f.camera.setView(view(0));
        await draw(env);
        const first = watch(scene.reuse.canon);
        const firstStream = watch(scene.reuse.stream);
        // a first load over a file that is shown resets the scene: at the reset there is no table
        let atReset = 'not seen';
        f.on('reset', ({ scene: s }) => { atReset = s.reuse; });
        const small = await openBytes(f, emptyFile());
        ctx.assert(small.info.work === 0, 'the empty file has no work items');
        ctx.eq(atReset, null, 'the scene\'s table when it is reset');
        ctx.assert(first.destroyed && firstStream.destroyed, 'the table and the stream of the file that was shown are freed');
        ctx.eq(f.scene.reuse, null, 'no table for a file with no clusters');
        // another file, then a reload swaps its scene for a new one
        await openBytes(f, reuseFile());
        const old = f.scene;
        await draw(env);
        const oldBuffer = old.reuse.canon;
        const oldTable = watch(oldBuffer);
        const oldStream = watch(old.reuse.stream);
        const next = await loadGlb(reuseFile(), { readBin: true });
        const staged = await f.stageReload(next.model, next.bin);
        ctx.assert(staged.info.clusters > 0, 'the reload is staged');
        await staged.commit();
        ctx.assert(f.scene !== old, 'the reload swapped the scene');
        ctx.assert(oldTable.destroyed && oldStream.destroyed, 'the table and the stream of the scene that was swapped out are freed');
        ctx.assert(f.scene.reuse && f.scene.reuse.canon !== oldBuffer, 'the new scene has a table of its own');
        compareRows(ctx, await readTable(env, f.scene, f.scene.reuse.slots), referenceRows(f.scene, next.bin, staged.info.firstCluster, staged.info.clusters), 'the new scene\'s table');
      } finally { env.done(); }
    },
  },
  {
    name: 'reuse: a table or a stream that does not fit a storage binding is not built and nothing throws: the scene loads and draws non-indexed',
    break: 'reuse-guard-throws',
    rule: async (ctx) => {
      // sizes of the file with room to spare
      const control = await open(ctx, { occlusion: true });
      const canonBytes = control.scene.reuse.canon.size;
      const streamBytes = control.scene.numWork * 1536;
      control.env.done();
      ctx.assert(streamBytes > canonBytes * 1.5, `the stream (${streamBytes} bytes) is much bigger than the table (${canonBytes})`);
      for (const [name, limit] of [['table and stream too big', canonBytes - 1], ['stream too big', Math.floor(canonBytes * 1.5)]]) {
        const env = await makeFrame(ctx, { occlusion: true, sceneOptions: { canonTable: true }, renderers: { flat: indexedFlat } });
        const dev = env.device;
        const real = dev.limits;
        const fake = { on: false };
        // the limits shrink once the file is in the pool: the guard is what is looked at, not the pool
        Object.defineProperty(dev, 'limits', {
          configurable: true,
          value: new Proxy(real, { get: (t, k) => (fake.on && (k === 'maxStorageBufferBindingSize' || k === 'maxBufferSize') ? limit : Reflect.get(t, k, t)) }),
        });
        try {
          const { model, bin } = await loadGlb(reuseFile(), { readBin: true });
          await env.frame.load(model, bin, (phase) => { if (phase === 'upload') fake.on = true; });
          ctx.eq(env.frame.scene.reuse, null, `${name}: the scene's table`);
          ctx.assert(env.frame.scene.numWork > 0, `${name}: the file is loaded`);
          env.frame.camera.setView(view(0));
          await draw(env);
          ctx.assert(env.frame.culler.draws(1).index === null, `${name}: no indexed draw`);
          ctx.assert(!!env.frame.culler.draws(1).args && !!env.frame.culler.draws(1).lists, `${name}: the non-indexed draw is there`);
        } finally {
          delete dev.limits;
          env.done();
        }
      }
    },
  },
  {
    name: 'reuse: a default load builds no table and no stream, whatever the Culler asks for',
    break: 'reuse-table-default-on',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, { occlusion: true, renderers: { flat: indexedFlat } });
      try {
        await openBytes(env.frame, reuseFile());
        const scene = env.frame.scene;
        ctx.eq(scene.reuse, null, 'the table of the scene after a default load');
        env.frame.camera.setView(view(0));
        await draw(env);
        ctx.eq(scene.reuse, null, 'and after an indexed frame: no stream');
        ctx.assert(env.frame.culler.draws(1).index === null, 'no indexed draw');
      } finally { env.done(); }
    },
  },
  {
    name: 'reuse: with the table turned off in the scene options no table is built and an indexed Culler draws non-indexed',
    break: 'reuse-table-option-ignored',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, { occlusion: true, sceneOptions: { canonTable: false }, renderers: { flat: indexedFlat } });
      try {
        await openBytes(env.frame, reuseFile());
        ctx.eq(env.frame.scene.reuse, null, 'the scene\'s table');
        env.frame.camera.setView(view(0));
        await draw(env);
        ctx.assert(env.frame.culler.draws(1).index === null, 'no indexed draw');
      } finally { env.done(); }
    },
  },
];
