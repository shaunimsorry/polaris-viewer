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
// (team/notes/vertex-reuse-design.md). Almost nothing here draws indexed: Flat is asked for the stream (`indexedFlat`) but draws the plain way;
// the renderers that draw indexed are tests/indexed.test.js's. The table is compared with a CPU reference, the stream with the CPU expansion of
// the lists the cull read back, and the vertex stage's view of the two (the same vertex, the same clipping) is run on the GPU. Brief 40 added the
// rules that make the core safe to switch on: the stream made at load inside an out-of-memory scope, the stamp of phase 1, the guards, the pipelines
// made only when the table is on, the flags of a frame that makes no index pass.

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

/** The triangle list of a strip (mode 5) or a fan (mode 6) of `count` index numbers, `at(k)` the vertex of number k (glTF 2.0, 3.7.2.1; written here again, not taken from scene.js). */
function listOf(mode, count, at) {
  const out = [];
  for (let i = 0; i + 2 < count; i++) {
    if (mode === 5) out.push(...(i % 2 === 0 ? [at(i), at(i + 1), at(i + 2)] : [at(i), at(i + 2), at(i + 1)]));
    else out.push(at(i + 1), at(i + 2), at(0));
  }
  return Uint32Array.from(out);
}

/** The index numbers of every primitive of the scene by prims-table slot, as the draw sees them: a non-indexed list 0, 1, 2 ...; a strip or a fan as its triangle list. */
function indexArrays(scene, bin) {
  const prims = primitivesInOrder(scene);
  if (prims.length !== scene.primSlots.length) throw new Error('the test file has a primitive that is not drawn');
  const bySlot = new Map();
  prims.forEach((p, i) => {
    const raw = p.indices >= 0 ? readAccessor(scene.model, p.indices, bin) : null;
    const at = (k) => (raw ? raw[k] : k);
    const n = p.usableCount;
    bySlot.set(scene.primSlots[i], p.mode === 4 ? Uint32Array.from({ length: n }, (_, k) => at(k)) : listOf(p.mode, n, at));
  });
  return bySlot;
}

/**
 * Primitives that are converted on the CPU or are read in a form the GPU cannot take as it is: a strip of 300 vertices and a fan of 200 (both
 * non-indexed, 298 and 198 triangles: 3 and 2 clusters), a strip with 8-bit indices that repeat vertices, a fan with 16-bit indices, and a grid of
 * triangles with 8-bit indices (200 triangles). Every vertex of a strip or a fan is used by several triangles.
 */
function convertedFile() {
  const w = new GlbWriter();
  const mat = material(w, [0.6, 0.6, 0.3]);
  const box = (pos) => { const min = [Infinity, Infinity, Infinity]; const max = [-Infinity, -Infinity, -Infinity]; for (let k = 0; k < pos.length; k += 3) for (let c = 0; c < 3; c++) { min[c] = Math.min(min[c], pos[k + c]); max[c] = Math.max(max[c], pos[k + c]); } return { min, max }; };
  const prim = (pos, mode, indices) => {
    const attributes = { POSITION: w.accessor(pos, 'VEC3', { ...box(pos), target: 34962 }) };
    return w.mesh([{ attributes, mode, material: mat, ...(indices ? { indices: w.accessor(indices, 'SCALAR', { target: 34963 }) } : {}) }]);
  };
  const nodes = [];
  const place = (mesh, x) => nodes.push(w.node({ mesh, translation: [x, 0, 0] }));
  const strip = new Float32Array(300 * 3);
  for (let i = 0; i < 300; i++) strip.set([(i >> 1) * 0.5, i & 1, 0.2 * Math.sin(i)], i * 3);
  place(prim(strip, 5), 0);
  const fan = new Float32Array(200 * 3);
  for (let i = 1; i < 200; i++) fan.set([Math.cos(i * 0.03), Math.sin(i * 0.03), 0], i * 3);
  place(prim(fan, 6), 200);
  const small = new Float32Array(40 * 3);
  for (let i = 0; i < 40; i++) small.set([(i >> 1) * 0.5, i & 1, 0.1 * (i % 5)], i * 3);
  const zig = [];
  for (let i = 0; i < 40; i++) zig.push(i);
  zig.splice(10, 0, 9, 8); // repeats vertices: a restart-like shuffle inside the strip
  place(prim(small, 5, Uint8Array.from(zig)), 400);
  place(prim(fan.subarray(0, 60 * 3), 6, Uint16Array.from([0, 5, 9, 12, 15, 20, 21, 22, 40, 41, 59])), 600);
  place(addMesh(w, gridData(10, 5), { material: mat, indexArray: Uint8Array }), 800);
  w.scene(nodes);
  return w.build();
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

/** The out-of-memory case: the GPU fails the scope of the table and the stream (and no other); nothing may be made outside that scope. */
const oomRule = async (ctx) => {
  const env = await makeFrame(ctx, { occlusion: true, sceneOptions: { canonTable: true }, renderers: { flat: indexedFlat } });
  const dev = env.device;
  const fake = { on: false };
  const scopes = []; // for each scope open: is it one that the test makes fail
  const made = []; // the buffers of the table and the stream
  const outside = []; // buffers of the table or the stream made while no scope that the test makes fail is open
  const push = dev.pushErrorScope.bind(dev);
  const pop = dev.popErrorScope.bind(dev);
  const create = dev.createBuffer.bind(dev);
  dev.pushErrorScope = (filter) => { scopes.push(fake.on && filter === 'out-of-memory'); return push(filter); };
  dev.popErrorScope = async () => { const injected = scopes.pop(); const real = await pop(); return injected ? { message: 'injected: out of memory' } : real; };
  dev.createBuffer = (desc) => {
    const b = create(desc);
    if (desc.label === 'canonical slot table' || desc.label === 'index stream') {
      if (fake.on && !scopes.includes(true)) outside.push(desc.label);
      const state = { label: desc.label, destroyed: false };
      const d = b.destroy.bind(b);
      b.destroy = () => { state.destroyed = true; d(); };
      made.push(state);
    }
    return b;
  };
  try {
    const { model, bin } = await loadGlb(reuseFile(), { readBin: true });
    await env.frame.load(model, bin, (phase) => { fake.on = phase === 'upload'; }); // the scope of the table and the stream is the next one pushed
    const scene = env.frame.scene;
    ctx.assert(scene.numWork > 0, 'the file is loaded');
    ctx.eq(made.map((m) => m.label).join(', '), 'canonical slot table, index stream', 'both buffers were made');
    ctx.eq(scene.reuse, null, 'the scene\'s table after an out-of-memory error');
    ctx.assert(made.every((m) => m.destroyed), 'the buffers that were made are freed');
    ctx.eq(outside.join(', '), '', 'buffers made outside the out-of-memory scope');
    env.frame.camera.setView(view(0));
    await draw(env);
    ctx.assert(env.frame.culler.draws(1).index === null, 'no indexed draw');
    ctx.assert(!!env.frame.culler.draws(1).args, 'the non-indexed draw is there');
  } finally {
    delete dev.pushErrorScope;
    delete dev.popErrorScope;
    delete dev.createBuffer;
    env.done();
  }
};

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
  {
    name: 'reuse: the index stream is made at load with the table, sized for every work item, and a frame does not make another',
    break: 'reuse-stream-lazy',
    rule: async (ctx) => {
      const { env, scene } = await open(ctx, { occlusion: true });
      try {
        const stream = scene.reuse.stream;
        ctx.assert(stream !== null, 'the stream exists after the load, before any frame');
        ctx.eq(stream.size, scene.numWork * 1536, 'bytes of the stream: 1,536 per work item');
        ctx.eq(scene.reuse.writer, null, 'nobody has written it yet');
        env.frame.camera.setView(view(0));
        await draw(env);
        ctx.assert(scene.reuse.stream === stream, 'the frame wrote the stream of the load');
        ctx.assert(env.frame.culler.draws(1).index !== null, 'and offers it');
      } finally { env.done(); }
    },
  },
  {
    name: 'reuse: when the GPU runs out of memory making the table or the stream the scene loads without them and draws non-indexed, and what was made is freed',
    break: 'reuse-oom-kept',
    rule: oomRule,
  },
  {
    name: 'reuse: the table and the stream are both made inside the out-of-memory scope, so a stream made after it closes fails the test',
    break: 'reuse-stream-outside-scope',
    rule: oomRule,
  },
  {
    name: 'reuse: a made Culler that culls between the view\'s two phases overwrites the start of phase 1\'s indices, so after phase 2 the view offers phase 2 and not phase 1',
    break: 'reuse-phase1-stamp-ignored',
    rule: async (ctx) => {
      const { env } = await open(ctx, { occlusion: true });
      try {
        const f = env.frame;
        const culler = f.culler;
        const made = f.makeCuller({ role: 'shadow0', indexed: true });
        await made.ready;
        await motion(env); // the history (phase 1 is not empty) and the frame uniform
        const cull = { scene: f.scene, frameGroup: f.frameGroup, timing: null };
        const encodeFrame = (between) => {
          const enc = env.device.createCommandEncoder();
          culler.encodeFirst(enc, cull);
          culler.buildPyramid(enc);
          if (between) {
            made.write(f.camera, f.look, f.size);
            made.culler.encode(enc, { scene: f.scene, frameGroup: made.frameGroup, timing: null });
          }
          culler.encodeSecond(enc, cull);
          env.device.queue.submit([enc.finish()]);
        };
        encodeFrame(false);
        ctx.assert(culler.draws(1).index !== null && culler.draws(2).index !== null, 'with nobody in between both phases offer the stream');
        encodeFrame(true);
        ctx.assert(culler.draws(2).index !== null, 'phase 2 was written last by the view: it offers the stream');
        ctx.assert(culler.draws(1).index === null, 'phase 1\'s range was overwritten by the other Culler: the view does not offer it');
        ctx.assert(made.culler.draws(1).index === null, 'and the made Culler, which is not the last writer, offers nothing either');
      } finally { env.done(); }
    },
  },
  {
    name: 'reuse: a scene without the table compiles no table kernel and no index pass; with it a Culler that never asks indexed (the probe, a made Culler) builds neither, and the view builds both after its first indexed frame',
    break: 'reuse-pipelines-always',
    rule: async (ctx) => {
      const dev = (await ctx.gpu()).device;
      const labelsOf = async (canonTable) => {
        const labels = [];
        const hook = (name) => { const real = dev[name].bind(dev); dev[name] = (desc) => { labels.push(desc.label || ''); return real(desc); }; };
        hook('createComputePipelineAsync');
        hook('createComputePipeline');
        let env = null;
        let before = null;
        try {
          env = await makeFrame(ctx, { device: dev, occlusion: true, sceneOptions: { canonTable }, renderers: { flat: indexedFlat } });
          await openBytes(env.frame, reuseFile());
          await env.frame.ensureProbe();
          const made = env.frame.makeCuller({ role: 'shadow0', indexed: true });
          await made.ready;
          before = labels.slice();
          env.frame.camera.setView(view(0));
          await draw(env);
          if (canonTable) ctx.assert(env.frame.culler.draws(1).index !== null, 'the view\'s frame is drawn indexed');
        } finally {
          delete dev.createComputePipelineAsync;
          delete dev.createComputePipeline;
          if (env) env.done();
        }
        return { before, after: labels };
      };
      const reuseOnly = ['cull indexArgs', 'cull expand', 'cluster canonical slots'];
      const count = (list, name) => list.filter((l) => l === name).length;
      const off = await labelsOf(false);
      for (const name of ['cluster bounds', 'cull flag', 'cull compact']) ctx.assert(off.after.includes(name), `without the table "${name}" is still compiled (${off.after.join(', ')})`);
      for (const name of reuseOnly) ctx.assert(!off.after.includes(name), `without the table "${name}" is not compiled (${count(off.after, name)} times)`);
      const on = await labelsOf(true);
      ctx.assert(on.before.includes('cluster canonical slots'), 'with the table the table kernel is compiled at load');
      for (const name of ['cull indexArgs', 'cull expand']) {
        ctx.eq(count(on.before, name), 0, `"${name}" before any indexed frame (the view, the probe and the made Culler have not asked)`);
        ctx.eq(count(on.after, name), 1, `"${name}" after the view's first indexed frame (the view only)`);
      }
    },
  },
  {
    name: 'reuse: a work count that would put an index at the restart value gets no table, at plan time and when the work has grown; the largest one that fits still has one',
    break: 'reuse-restart-guard-off',
    rule: async (ctx) => {
      const { env, scene } = await open(ctx, { occlusion: true });
      const dev = env.device;
      const real = dev.createBuffer.bind(dev);
      const huge = (k) => (k === 'maxBufferSize' || k === 'maxStorageBufferBindingSize' ? 2 ** 50 : undefined);
      // the buffers a work count that big would ask for are made 16 bytes: the guard is what is looked at, not the memory
      dev.createBuffer = (desc) => real(desc.label === 'index stream' || desc.label === 'canonical slot table' ? { ...desc, size: 16 } : desc);
      Object.defineProperty(dev, 'limits', { configurable: true, value: new Proxy(dev.limits, { get: (t, k) => huge(k) ?? Reflect.get(t, k, t) }) });
      const work = scene.info.work;
      try {
        const largest = Math.floor(0xffffffff / SLOTS); // numWork * 384 - 1 < 0xffffffff
        await scene._planReuse(10, largest);
        ctx.assert(scene.reuse !== null, `${largest} work items: the largest index is ${largest * SLOTS - 1}, below the restart value`);
        await scene._planReuse(10, largest + 1);
        ctx.eq(scene.reuse, null, `${largest + 1} work items: the largest index is the restart value`);
        await scene._planReuse(10, 100);
        ctx.assert(scene.reuse !== null, 'a small work count has a table again');
        scene.info.work = largest + 1; // the work grew past it since the load
        ctx.eq(scene.indexStream(), null, 'the stream of a scene that grew past the guard');
      } finally {
        scene.info.work = work;
        delete dev.createBuffer;
        delete dev.limits;
        env.done();
      }
    },
  },
  {
    name: 'reuse: a stream that the work has outgrown is not touched by a frame: no indexed draw that frame, the stream is not destroyed, and no validation error',
    break: 'reuse-stream-remade-midframe',
    rule: async (ctx) => {
      const { env, scene } = await open(ctx, { occlusion: true });
      const dev = env.device;
      try {
        const r = scene.reuse;
        const old = r.stream;
        const state = { destroyed: false };
        const d = old.destroy.bind(old);
        old.destroy = () => { state.destroyed = true; d(); };
        const work = scene.info.work;
        ctx.assert(scene.indexStream() === r, 'a stream that is big enough is offered');
        scene.info.work = work + 5; // fake: a job grew the work and did not remake the stream
        ctx.eq(scene.indexStream(), null, 'a stream that is too small is not offered');
        ctx.assert(r.stream === old && !state.destroyed, 'and it is neither destroyed nor remade there');
        dev.pushErrorScope('validation');
        env.frame.camera.setView(view(0));
        await draw(env);
        await draw(env);
        const error = await dev.popErrorScope();
        ctx.eq(error ? error.message : null, null, 'the validation error of the frames');
        ctx.assert(state.destroyed === false && r.stream === old, 'the frames left the stream alone');
        ctx.assert(env.frame.culler.draws(1).index === null && !!env.frame.culler.draws(1).args, 'the frame is drawn non-indexed');
        scene.info.work = work;
      } finally { env.done(); }
    },
  },
  {
    name: 'reuse: an edit whose table no longer fits a storage binding drops the table and the stream, and the scene goes on non-indexed',
    break: 'reuse-table-grown-past-limit',
    rule: async (ctx) => {
      const { env, scene, info } = await open(ctx, { occlusion: true });
      const dev = env.device;
      try {
        const T = scene.tables;
        const old = scene.reuse;
        const watch = (buffer) => { const state = { destroyed: false }; const d = buffer.destroy.bind(buffer); buffer.destroy = () => { state.destroyed = true; d(); }; return state; };
        const canon = watch(old.canon);
        const stream = watch(old.stream);
        const prim = T.clusters.u32[info.firstCluster * 12 + 8];
        const first = T.clusters.alloc(3);
        for (let k = 0; k < 3; k++) { T.clusters.u32[(first + k) * 12 + 3] = 0; T.clusters.u32[(first + k) * 12 + 7] = 4; T.clusters.u32[(first + k) * 12 + 8] = prim; }
        scene.flush();
        ctx.assert((first + 3) * 768 > old.canon.size, 'the new clusters lie past the table');
        const limit = old.canon.size + 1; // room for the table as it is, not for the grown one
        Object.defineProperty(dev, 'limits', { configurable: true, value: new Proxy(dev.limits, { get: (t, k) => (k === 'maxBufferSize' || k === 'maxStorageBufferBindingSize' ? limit : Reflect.get(t, k, t)) }) });
        await scene.addClusters(first, 3);
        ctx.eq(scene.reuse, null, 'the scene\'s table after the edit');
        ctx.assert(canon.destroyed && stream.destroyed, 'the table and the stream are freed');
        delete dev.limits;
        env.frame.camera.setView(view(0));
        await draw(env);
        ctx.assert(env.frame.culler.draws(1).index === null, 'the next frame is drawn non-indexed');
      } finally {
        delete dev.limits;
        env.done();
      }
    },
  },
  {
    name: 'reuse: the table of strips, fans, 8-bit and 16-bit indices that the load converts or reads in another form equals the CPU reference',
    break: 'reuse-canon-wrong',
    rule: async (ctx) => {
      const { env, scene, rows, info } = await open(ctx, { occlusion: true, bytes: convertedFile() });
      try {
        ctx.eq(scene.info.skipped.length, 0, `nothing of the file is skipped (${scene.info.skipped.join('; ')})`);
        ctx.assert(info.clusters >= 9, `the file has ${info.clusters} clusters (3 + 2 + 1 + 1 + 2)`);
        let reused = 0;
        for (const row of rows.values()) for (let s = 0; s < SLOTS; s++) if (row[s] < s) reused++;
        ctx.assert(reused > 600, `strips and fans use a vertex in several triangles (${reused} slots point back)`);
        compareRows(ctx, await readTable(env, scene, scene.reuse.slots), rows, 'the table');
        // and the stream built from it is what the draw expects
        env.frame.camera.setView({ target: [400, 0, 0], distance: 900, azimuth: 0, elevation: 60 * deg });
        await draw(env);
        await draw(env);
        await checkStream(ctx, env.frame.culler, scene, rows, { phases: 2, what: 'the stream of converted primitives' });
      } finally { env.done(); }
    },
  },
  ...[true, false].map((occlusion) => ({
    name: `reuse: a frame that makes no index pass offers no indexed draw, whatever the frame before made [occlusion ${occlusion ? 'on' : 'off'}]`,
    break: 'reuse-ready-not-reset',
    rule: async (ctx) => {
      const state = { indexed: true };
      const switchable = () => { const r = createFlatRenderer(); r.cullOptions = () => (state.indexed ? { indexed: true } : undefined); return r; };
      const env = await makeFrame(ctx, { occlusion, sceneOptions: { canonTable: true }, renderers: { flat: switchable } });
      try {
        await openBytes(env.frame, reuseFile());
        const culler = env.frame.culler;
        env.frame.camera.setView(view(0));
        await draw(env);
        await draw(env);
        ctx.assert(culler.draws(1).index !== null, 'an indexed frame offers an indexed draw');
        state.indexed = false; // the renderer no longer asks: no index pass in the next frame
        await draw(env);
        ctx.assert(culler.draws(1).index === null, 'the frame after it offers none (phase 1)');
        if (occlusion) ctx.assert(culler.draws(2).index === null, 'and none in phase 2');
        state.indexed = true;
        await draw(env);
        ctx.assert(culler.draws(1).index !== null, 'asking again brings it back');
      } finally { env.done(); }
    },
  })),
  {
    name: 'reuse: a table buffer given to the bounds run without the table kernel is an error, not a silent skip that leaves the table zero',
    break: 'clusters-table-without-kernel-skipped',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, { occlusion: false, sceneOptions: { canonTable: false } });
      let table = null;
      try {
        const { info } = await openBytes(env.frame, reuseFile());
        const scene = env.frame.scene;
        ctx.eq(scene.bounds.canonPipeline, null, 'the scene has no table kernel');
        table = env.device.createBuffer({ label: 'test table', size: (info.firstCluster + info.clusters) * 768, usage: GPUBufferUsage.STORAGE });
        let message = null;
        try { await scene.bounds.run(scene, info.firstCluster, info.clusters, table); } catch (e) { message = e.message; }
        ctx.assert(message !== null && /canonical/.test(message), `the run says why (${message})`);
      } finally {
        if (table) table.destroy();
        env.done();
      }
    },
  },
  {
    name: 'reuse: a file that cannot have the table (too many work items, a table that does not fit a storage buffer, out of memory) gives one notice line saying so',
    break: 'reuse-fallback-silent',
    rule: async (ctx) => {
      const notes = [];
      const env = await makeFrame(ctx, { occlusion: true, sceneOptions: { canonTable: true, onReuseOff: (text) => notes.push(text) } });
      const dev = env.device;
      const pop = dev.popErrorScope.bind(dev);
      const real = dev.createBuffer.bind(dev);
      let limit = 2 ** 50;
      dev.createBuffer = (desc) => real(desc.label === 'index stream' || desc.label === 'canonical slot table' ? { ...desc, size: 16 } : desc);
      Object.defineProperty(dev, 'limits', { configurable: true, value: new Proxy(dev.limits, { get: (t, k) => (k === 'maxBufferSize' || k === 'maxStorageBufferBindingSize' ? limit : Reflect.get(t, k, t)) }) });
      try {
        const { scene } = { scene: env.frame.scene };
        await scene._planReuse(10, 100);
        ctx.eq(notes.length, 0, 'a file that gets the table says nothing');
        await scene._planReuse(10, Math.floor(0xffffffff / SLOTS) + 1);
        ctx.assert(scene.reuse === null && notes.length === 1 && /^Vertex reuse is off for this file: .*work items/.test(notes[0]), `too many work items (${notes.join(' | ')})`);
        limit = 1000;
        await scene._planReuse(10, 100);
        ctx.assert(scene.reuse === null && notes.length === 2 && /^Vertex reuse is off for this file: .*storage buffer/.test(notes[1]), `a table that does not fit (${notes[1]})`);
        limit = 2 ** 50;
        dev.popErrorScope = async () => { await pop(); return { message: 'injected: out of memory' }; };
        await scene._planReuse(10, 100);
        ctx.assert(scene.reuse === null && notes.length === 3 && /^Vertex reuse is off for this file: .*out of memory/.test(notes[2]), `out of memory (${notes[2]})`);
      } finally {
        delete dev.popErrorScope;
        delete dev.createBuffer;
        delete dev.limits;
        env.done();
      }
    },
  },
];
