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

// Vertex attributes (brief 23, view-modes design 3.1): the attribute rows of the prims table, the `attrs` section of
// scene.wgsl and the world normal. Each test writes a small GLB with tests/lib/glbwriter.js, loads it into the
// engine, and runs one compute pass that calls clusterVertex, the fetch functions and worldNormal for every index
// slot of every drawn primitive. The values it reads back are compared with what the file says, read on the CPU by
// the reader's own accessor code (readAccessorFloat) and, for the world normal, with a matrix inverse done here.

import { makeFrame, openBytes, readBuffer } from './lib/engine.js';
import { GlbWriter, layout } from './lib/glbwriter.js';
import { boxData } from './lib/synth.js';
import { loadGlb, readAccessor, readAccessorFloat } from '../src/core/gltf.js';
import { composeShader } from '../src/core/scene.js';

const MAX_QUERIES = 2048;
const ROWS = 8; // vec4f per query in the output

const QUERY_WGSL = `
@group(2) @binding(0) var<uniform> qs: array<vec4u, ${MAX_QUERIES}>;
@group(2) @binding(1) var<storage, read_write> outv: array<vec4f>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let q = gid.x;
  if (q >= ${MAX_QUERIES}u || qs[q].z == 0u) { return; }
  let cv = clusterVertex(qs[q].x, qs[q].y);
  let p = prims[cv.prim];
  let nd = nodes[cv.node];
  let ln = fetchNormal(p, cv.vertex);
  var mask = 0u;
  if (hasAttr(p, SEM_NORMAL, 0u)) { mask |= 1u; }
  if (hasAttr(p, SEM_TANGENT, 0u)) { mask |= 2u; }
  if (hasAttr(p, SEM_TEXCOORD, 0u)) { mask |= 4u; }
  if (hasAttr(p, SEM_TEXCOORD, 1u)) { mask |= 8u; }
  if (hasAttr(p, SEM_COLOR, 0u)) { mask |= 16u; }
  if (hasAttr(p, SEM_COLOR, 1u)) { mask |= 32u; }
  if (hasAttr(p, SEM_TEXCOORD, 2u)) { mask |= 64u; }
  let o = q * ${ROWS}u;
  outv[o] = vec4f(cv.rel, select(0.0, 1.0, cv.ok));
  outv[o + 1u] = vec4f(worldNormal(nd, ln), f32(mask));
  outv[o + 2u] = vec4f(ln, f32(cv.vertex));
  outv[o + 3u] = vec4f(fetchUv(p, 0u, cv.vertex), fetchUv(p, 1u, cv.vertex));
  outv[o + 4u] = fetchTangent(p, cv.vertex);
  outv[o + 5u] = fetchColour(p, cv.vertex);
  outv[o + 6u] = fetchAttr(p, SEM_COLOR, 1u, cv.vertex, vec4f(0.0));
  outv[o + 7u] = vec4f(fetchUv(p, 2u, cv.vertex), 0.0, 0.0);
}
`;

/**
 * The fetch of every attribute record of the primitive (up to 8), by the fast path and by the general path, for one
 * index slot: output row 2 * i is `fetchAttrRow` of record i, row 2 * i + 1 `fetchAttrRowGeneric`. Row 16 is the count of
 * records and the presence mask of `fmt` (bits 16 and up).
 */
const PATHS_ROWS = 17;
const PATHS_WGSL = `
@group(2) @binding(0) var<uniform> qs: array<vec4u, ${MAX_QUERIES}>;
@group(2) @binding(1) var<storage, read_write> outv: array<vec4f>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let q = gid.x;
  if (q >= ${MAX_QUERIES}u || qs[q].z == 0u) { return; }
  let cv = clusterVertex(qs[q].x, qs[q].y);
  let p = prims[cv.prim];
  let n = min((p.fmt >> 8u) & 255u, 8u);
  let o = q * ${PATHS_ROWS}u;
  for (var i = 0u; i < n; i++) {
    outv[o + 2u * i] = fetchAttrRow(p, i, cv.vertex);
    outv[o + 2u * i + 1u] = fetchAttrRowGeneric(p, i, cv.vertex);
  }
  outv[o + 16u] = vec4f(f32((p.fmt >> 8u) & 255u), f32(p.fmt >> 16u), 0.0, 0.0);
}
`;

const ATTR_NAMES = ['NORMAL', 'TANGENT', 'TEXCOORD_0', 'TEXCOORD_1', 'COLOR_0', 'COLOR_1', 'TEXCOORD_2']; // bit k of the mask

// ------------------------------------------------------------------------ small maths (doubles, no engine code)

function rng(seed) {
  let s = seed >>> 0;
  return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
}

/** Rotation matrix (rows) of the quaternion [x, y, z, w]. */
function rotation([x, y, z, w]) {
  return [
    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
  ];
}

const axisQuat = (axis, angle) => {
  const l = Math.hypot(...axis);
  const s = Math.sin(angle / 2) / l;
  return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(angle / 2)];
};

/** The 3x3 (rows) of translation-rotation-scale: R * S. */
const linear = (q, s) => rotation(q).map((row) => row.map((v, c) => v * s[c]));

/** The inverse of a 3x3 by Gauss-Jordan elimination. */
function inverse3(m) {
  const a = m.map((row, i) => [...row, ...[0, 1, 2].map((j) => (i === j ? 1 : 0))]);
  for (let c = 0; c < 3; c++) {
    let best = c;
    for (let r = c + 1; r < 3; r++) if (Math.abs(a[r][c]) > Math.abs(a[best][c])) best = r;
    [a[c], a[best]] = [a[best], a[c]];
    const d = a[c][c];
    for (let k = 0; k < 6; k++) a[c][k] /= d;
    for (let r = 0; r < 3; r++) {
      if (r === c) continue;
      const f = a[r][c];
      for (let k = 0; k < 6; k++) a[r][k] -= f * a[c][k];
    }
  }
  return a.map((row) => row.slice(3));
}

const mulVec = (m, v) => m.map((row) => row[0] * v[0] + row[1] * v[1] + row[2] * v[2]);
const normalise = (v) => { const l = Math.hypot(...v); return l > 0 ? v.map((x) => x / l) : v; };

/** What the world normal is: the local normal times the inverse transpose of the node's 3x3, normalised. */
function expectedWorldNormal(lin, n) {
  const inv = inverse3(lin);
  const t = [0, 1, 2].map((r) => [inv[0][r], inv[1][r], inv[2][r]]);
  return normalise(mulVec(t, n));
}

/** A unit vector per vertex that is not along an axis. */
function unitVectors(count, seed) {
  const r = rng(seed);
  const out = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    const v = normalise([r() * 2 - 1, r() * 2 - 1, r() * 2 - 1]);
    out.set(v, i * 3);
  }
  return out;
}

// ------------------------------------------------------------------------ files

/** The box of tests/lib/synth.js (8 vertices, 36 index slots) as the data of one primitive. */
const box = () => boxData();

function randomFloats(count, seed, lo = 0, hi = 1) {
  const r = rng(seed);
  return Float32Array.from({ length: count }, () => lo + (hi - lo) * r());
}

function randomBytes(Ctor, count, seed) {
  const r = rng(seed);
  const max = Ctor === Uint8Array ? 256 : 65536;
  const out = Ctor.from({ length: count }, () => Math.floor(r() * max));
  out[0] = 0; // the ends of the range are in the data
  out[1] = max - 1;
  return out;
}

/**
 * Interleaved POSITION, NORMAL, TEXCOORD_0 and a normalized unsigned-byte VEC3 COLOR_0 padded to 4 bytes, in one view of
 * stride 36, the view starting at an offset that is not 0.
 */
function interleavedFile() {
  const w = new GlbWriter();
  const b = box();
  w.accessor(new Float32Array([9, 9, 9, 8, 8, 8]), 'VEC3'); // something before the view, so its offset is not 0
  const il = w.interleaved([
    { name: 'POSITION', data: b.positions, type: 'VEC3', min: b.min, max: b.max },
    { name: 'NORMAL', data: unitVectors(8, 5), type: 'VEC3' },
    { name: 'TEXCOORD_0', data: randomFloats(16, 6), type: 'VEC2' },
    { name: 'COLOR_0', data: randomBytes(Uint8Array, 24, 8), type: 'VEC3', normalized: true },
  ]);
  const ind = w.accessor(b.indices, 'SCALAR', { target: 34963 });
  const mesh = w.mesh([{ attributes: il.attributes, indices: ind }]);
  const node = w.node({ mesh, translation: [1, 2, 3] });
  w.scene([node]);
  return { bytes: w.build(), nodes: [node] };
}

/** TEXCOORD_0 as normalized unsigned 16-bit, values from 0 to 65535. */
function unormUvFile() {
  const w = new GlbWriter();
  const b = box();
  const pos = w.accessor(b.positions, 'VEC3', { min: b.min, max: b.max, target: 34962 });
  const uv = w.accessor(randomBytes(Uint16Array, 16, 7), 'VEC2', { normalized: true, target: 34962 });
  const ind = w.accessor(b.indices, 'SCALAR', { target: 34963 });
  const mesh = w.mesh([{ attributes: { POSITION: pos, TEXCOORD_0: uv }, indices: ind }]);
  const node = w.node({ mesh });
  w.scene([node]);
  return { bytes: w.build(), nodes: [node] };
}

/**
 * Seven attributes on one primitive, in every layout the GPU reads in place: tight float views, an accessor with a byte
 * offset into a shared view, unorm8 and unorm16. A second primitive has attributes in layouts the GPU cannot read in
 * place (three bytes per colour, two per texture coordinate): the engine converts them. A third has none but its position.
 */
function sevenFile() {
  const w = new GlbWriter();
  const b = box();
  const r = (seed, n) => randomFloats(n, seed, -1, 1);
  const pos = w.accessor(b.positions, 'VEC3', { min: b.min, max: b.max, target: 34962 });
  const normal = w.accessor(unitVectors(8, 11), 'VEC3', { target: 34962 });
  const tangentData = r(12, 32);
  for (let i = 3; i < 32; i += 4) tangentData[i] = i % 8 === 3 ? 1 : -1; // the handedness
  const tangent = w.accessor(tangentData, 'VEC4', { target: 34962 });
  // TEXCOORD_0: an accessor that starts 8 bytes into its view
  const shared = w.bufferView(Float32Array.from([-5, -6, ...randomFloats(16, 13)]), { target: 34962 });
  const uv0 = w.accessor(new Float32Array(0), 'VEC2', { bufferView: shared, byteOffset: 8, count: 8 });
  const uv1 = w.accessor(randomBytes(Uint16Array, 16, 14), 'VEC2', { normalized: true, target: 34962 });
  const uv2 = w.accessor(randomFloats(16, 19), 'VEC2', { target: 34962 });
  const col0 = w.accessor(randomBytes(Uint8Array, 32, 15), 'VEC4', { normalized: true, target: 34962 });
  const col1 = w.accessor(randomBytes(Uint16Array, 32, 16), 'VEC4', { normalized: true, target: 34962 });
  const ind = w.accessor(b.indices, 'SCALAR', { target: 34963 });
  const full = w.mesh([{ attributes: { POSITION: pos, NORMAL: normal, TANGENT: tangent, TEXCOORD_0: uv0, TEXCOORD_1: uv1, TEXCOORD_2: uv2, COLOR_0: col0, COLOR_1: col1 }, indices: ind }]);

  const pos2 = w.accessor(b.positions, 'VEC3', { min: b.min, max: b.max, target: 34962 });
  const col3 = w.accessor(randomBytes(Uint8Array, 24, 17), 'VEC3', { normalized: true, target: 34962 }); // 3 bytes per element
  const uv8 = w.accessor(randomBytes(Uint8Array, 16, 18), 'VEC2', { normalized: true, target: 34962 }); // 2 bytes per element
  const ind2 = w.accessor(b.indices, 'SCALAR', { target: 34963 });
  const converted = w.mesh([{ attributes: { POSITION: pos2, COLOR_0: col3, TEXCOORD_0: uv8 }, indices: ind2 }]);

  const pos3 = w.accessor(b.positions, 'VEC3', { min: b.min, max: b.max, target: 34962 });
  const ind3 = w.accessor(b.indices, 'SCALAR', { target: 34963 });
  const bare = w.mesh([{ attributes: { POSITION: pos3 }, indices: ind3 }]);

  const nodes = [
    w.node({ mesh: full, translation: [0, 0, 0] }),
    w.node({ mesh: converted, translation: [3, 0, 0] }),
    w.node({ mesh: bare, translation: [6, 0, 0] }),
  ];
  w.scene(nodes);
  return { bytes: w.build(), nodes };
}

/**
 * Attributes that always go through the CPU: a sparse COLOR_0 over a dense base, a TEXCOORD_0 with no bufferView (all
 * zeros), a sparse TEXCOORD_1 with no base, and a tight normalized unsigned-byte COLOR_1. NORMAL is read in place.
 */
function convertedFile() {
  const w = new GlbWriter();
  const b = box();
  const pos = w.accessor(b.positions, 'VEC3', { min: b.min, max: b.max, target: 34962 });
  const normal = w.accessor(unitVectors(8, 41), 'VEC3', { target: 34962 });
  const sparseColour = w.sparseAccessor({ base: randomFloats(24, 42), type: 'VEC3', indices: [1, 5], values: Float32Array.from([0.9, 0.8, 0.7, 0.1, 0.2, 0.3]) });
  w._list('accessors').push({ componentType: 5126, count: 8, type: 'VEC2' }); // no bufferView: zeros
  const noView = w.json.accessors.length - 1;
  const sparseUv = w.sparseAccessor({ ctor: Float32Array, type: 'VEC2', count: 8, indices: [2, 3], values: Float32Array.from([0.5, 0.25, 0.75, 0.125]) });
  const col1 = w.accessor(randomBytes(Uint8Array, 24, 43), 'VEC3', { normalized: true, target: 34962 });
  const ind = w.accessor(b.indices, 'SCALAR', { target: 34963 });
  const mesh = w.mesh([{ attributes: { POSITION: pos, NORMAL: normal, COLOR_0: sparseColour, TEXCOORD_0: noView, TEXCOORD_1: sparseUv, COLOR_1: col1 }, indices: ind }]);
  const node = w.node({ mesh });
  w.scene([node]);
  return { bytes: w.build(), nodes: [node] };
}

/** `copies` nodes, each with a primitive of `vertices` vertices that shares one sparse COLOR_0 (and the position) with the others. */
function sharedSparseFile(copies, vertices) {
  const w = new GlbWriter();
  const p = new Float32Array(vertices * 3);
  const r = rng(51);
  for (let i = 0; i < p.length; i++) p[i] = r();
  const pos = w.accessor(p, 'VEC3', { min: [0, 0, 0], max: [1, 1, 1], target: 34962 });
  const colour = w.sparseAccessor({ ctor: Float32Array, type: 'VEC4', count: vertices, indices: [3, 100, 2000], values: Float32Array.from([1, 0.5, 0.25, 1, 0.1, 0.2, 0.3, 0.4, 0.9, 0.8, 0.7, 0.6]) });
  const nodes = [];
  for (let i = 0; i < copies; i++) nodes.push(w.node({ mesh: w.mesh([{ attributes: { POSITION: pos, COLOR_0: colour } }]), translation: [i, 0, 0] }));
  w.scene(nodes);
  return { bytes: w.build(), nodes };
}

/**
 * Attributes the engine leaves out, and the ones it keeps: the first mesh has NORMAL, a bare COLOR of MAT4 (not a
 * semantic of glTF: a name only), _BATCHID, COLOR_0, JOINTS_0 and WEIGHTS_0; the second has JOINTS_0 too; the third
 * has NORMAL and TEXCOORD_0 .. TEXCOORD_255 (257 attributes, 255 of which fit).
 */
function droppedFile() {
  const w = new GlbWriter();
  const b = box();
  const posOf = () => w.accessor(b.positions, 'VEC3', { min: b.min, max: b.max, target: 34962 });
  const ind = () => w.accessor(b.indices, 'SCALAR', { target: 34963 });
  const normal = w.accessor(unitVectors(8, 61), 'VEC3', { target: 34962 });
  const bare = w.accessor(randomFloats(8 * 16, 62), 'MAT4', { target: 34962 });
  const batch = w.accessor(randomFloats(8, 63), 'SCALAR', { target: 34962 });
  const col0 = w.accessor(randomBytes(Uint8Array, 32, 64), 'VEC4', { normalized: true, target: 34962 });
  const joints = w.accessor(Uint8Array.from({ length: 32 }, (_, i) => i % 5), 'VEC4', { target: 34962 });
  const weights = w.accessor(randomFloats(32, 65), 'VEC4', { target: 34962 });
  const first = w.mesh([{ attributes: { POSITION: posOf(), NORMAL: normal, COLOR: bare, _BATCHID: batch, COLOR_0: col0, JOINTS_0: joints, WEIGHTS_0: weights }, indices: ind() }]);
  const second = w.mesh([{ attributes: { POSITION: posOf(), JOINTS_0: joints }, indices: ind() }]);
  const uv = w.accessor(randomFloats(16, 66), 'VEC2', { target: 34962 });
  const many = { POSITION: posOf(), NORMAL: normal };
  for (let i = 0; i <= 255; i++) many[`TEXCOORD_${i}`] = uv;
  const third = w.mesh([{ attributes: many, indices: ind() }]);
  const nodes = [w.node({ mesh: first }), w.node({ mesh: second, translation: [3, 0, 0] }), w.node({ mesh: third, translation: [6, 0, 0] })];
  w.scene(nodes);
  return { bytes: w.build(), nodes, queryNodes: [nodes[0]] };
}

/**
 * Every attribute the engine reads, written in an order no exporter uses: COLOR_0, TEXCOORD_2, TEXCOORD_1, TANGENT,
 * TEXCOORD_0, COLOR_1 and NORMAL last. The records of the presence mask must still be found.
 */
function unusualOrderFile() {
  const w = new GlbWriter();
  const b = box();
  const pos = w.accessor(b.positions, 'VEC3', { min: b.min, max: b.max, target: 34962 });
  const col0 = w.accessor(randomBytes(Uint8Array, 32, 71), 'VEC4', { normalized: true, target: 34962 });
  const uv2 = w.accessor(randomFloats(16, 72), 'VEC2', { target: 34962 });
  const uv1 = w.accessor(randomFloats(16, 73), 'VEC2', { target: 34962 });
  const tangentData = randomFloats(32, 74, -1, 1);
  for (let i = 3; i < 32; i += 4) tangentData[i] = 1;
  const tangent = w.accessor(tangentData, 'VEC4', { target: 34962 });
  const uv0 = w.accessor(randomFloats(16, 75), 'VEC2', { target: 34962 });
  const col1 = w.accessor(randomBytes(Uint16Array, 32, 76), 'VEC4', { normalized: true, target: 34962 });
  const normal = w.accessor(unitVectors(8, 77), 'VEC3', { target: 34962 });
  const ind = w.accessor(b.indices, 'SCALAR', { target: 34963 });
  const mesh = w.mesh([{ attributes: { POSITION: pos, COLOR_0: col0, TEXCOORD_2: uv2, TEXCOORD_1: uv1, TANGENT: tangent, TEXCOORD_0: uv0, COLOR_1: col1, NORMAL: normal }, indices: ind }]);
  const node = w.node({ mesh, translation: [0, 1, 0], scale: [1, 2, 1] });
  w.scene([node]);
  return { bytes: w.build(), nodes: [node] };
}

/**
 * A primitive that lists 255 colours (COLOR_1 .. COLOR_255) before its NORMAL and TEXCOORD_0: 257 attributes, 255 of which fit.
 * The five attributes of the presence mask are the ones that must be kept; the two colours past the cap are named in `skipped`.
 */
function capFile() {
  const w = new GlbWriter();
  const b = box();
  const pos = w.accessor(b.positions, 'VEC3', { min: b.min, max: b.max, target: 34962 });
  const colour = w.accessor(randomBytes(Uint8Array, 32, 81), 'VEC4', { normalized: true, target: 34962 });
  const normal = w.accessor(unitVectors(8, 82), 'VEC3', { target: 34962 });
  const uv = w.accessor(randomFloats(16, 83), 'VEC2', { target: 34962 });
  const ind = w.accessor(b.indices, 'SCALAR', { target: 34963 });
  const attributes = { POSITION: pos };
  for (let i = 1; i <= 255; i++) attributes[`COLOR_${i}`] = colour;
  attributes.NORMAL = normal;
  attributes.TEXCOORD_0 = uv;
  const node = w.node({ mesh: w.mesh([{ attributes, indices: ind }]), translation: [0, 1, 0], scale: [1, 2, 1] });
  w.scene([node]);
  return { bytes: w.build(), nodes: [node] };
}

/** A box with TEXCOORD_0 and no NORMAL. */
function noNormalFile() {
  const w = new GlbWriter();
  const b = box();
  const pos = w.accessor(b.positions, 'VEC3', { min: b.min, max: b.max, target: 34962 });
  const uv = w.accessor(randomFloats(16, 21), 'VEC2', { target: 34962 });
  const ind = w.accessor(b.indices, 'SCALAR', { target: 34963 });
  const mesh = w.mesh([{ attributes: { POSITION: pos, TEXCOORD_0: uv }, indices: ind }]);
  const node = w.node({ mesh, scale: [2, 1, 1] });
  w.scene([node]);
  return { bytes: w.build(), nodes: [node] };
}

/** One box with a normal per vertex, instanced under the given nodes ({ translation, rotation, scale }). */
function normalsFile(nodeSpecs) {
  const w = new GlbWriter();
  const b = box();
  const pos = w.accessor(b.positions, 'VEC3', { min: b.min, max: b.max, target: 34962 });
  const normal = w.accessor(unitVectors(8, 31), 'VEC3', { target: 34962 });
  const ind = w.accessor(b.indices, 'SCALAR', { target: 34963 });
  const mesh = w.mesh([{ attributes: { POSITION: pos, NORMAL: normal }, indices: ind }]);
  const nodes = nodeSpecs.map((spec) => w.node({ mesh, ...spec }));
  w.scene(nodes);
  return { bytes: w.build(), nodes, specs: nodeSpecs };
}

// ------------------------------------------------------------------------ the compute pass

/** Run the query shader for every index slot of the (single primitive of the) mesh of each node in `nodes`. */
async function fetchAll(env, opened, nodes, maxSlots = Infinity, query = { wgsl: QUERY_WGSL, rows: ROWS }) {
  const { model, info } = opened;
  const { device } = env;
  const scene = env.frame.scene;
  const T = scene.tables;
  const work = new Uint32Array(await readBuffer(device, T.work.buffer, (info.firstWork + info.work) * 8));
  const items = new Uint32Array(await readBuffer(device, T.items.buffer, (info.firstItem + info.items) * 16));
  const queries = [];
  for (const n of nodes) {
    const prim = model.meshes[model.nodes[n].mesh].primitives[0];
    const slot = scene.nodeSlot[n];
    let found = -1;
    for (let wi = info.firstWork; wi < info.firstWork + info.work; wi++) {
      if (items[work[wi * 2 + 1] * 4] === slot) { found = wi; break; }
    }
    if (found < 0) throw new Error(`node ${n} has no work item`);
    for (let vi = 0; vi < Math.min(prim.usableCount, maxSlots); vi++) queries.push({ node: n, work: found, vi });
  }
  if (queries.length > MAX_QUERIES) throw new Error(`${queries.length} queries; the shader takes ${MAX_QUERIES}`);

  const pages = scene.pool.pages.length;
  const code = composeShader(env.shaders.scene, ['types', 'frame', 'pool', 'pull', 'bindings', 'attrs', 'vertex'], { pages, extra: query.wgsl });
  const module = device.createShaderModule({ label: 'attrs test', code });
  const ro = (binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } });
  const l0 = [];
  for (let i = 0; i < pages; i++) l0.push(ro(i));
  for (let b = 4; b <= 9; b++) l0.push(ro(b));
  const layout0 = device.createBindGroupLayout({ entries: l0 });
  const layout1 = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }] });
  const layout2 = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
    ],
  });
  const pipeline = await device.createComputePipelineAsync({
    layout: device.createPipelineLayout({ bindGroupLayouts: [layout0, layout1, layout2] }),
    compute: { module, entryPoint: 'main' },
  });

  const frameBuf = device.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM }); // all zero: the eye is at the origin, nothing hidden is looked at
  const qBuf = device.createBuffer({ size: MAX_QUERIES * 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const qData = new Uint32Array(MAX_QUERIES * 4);
  queries.forEach((q, i) => { qData.set([q.work, q.vi, 1, 0], i * 4); });
  device.queue.writeBuffer(qBuf, 0, qData);
  const outBuf = device.createBuffer({ size: MAX_QUERIES * query.rows * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

  const e0 = [];
  for (let i = 0; i < pages; i++) e0.push({ binding: i, resource: { buffer: scene.pool.pages[i].buffer } });
  const bindingOf = { nodes: 4, prims: 5, items: 6, materials: 7, clusters: 8, work: 9 };
  for (const [name, binding] of Object.entries(bindingOf)) e0.push({ binding, resource: { buffer: T[name].buffer } });
  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, device.createBindGroup({ layout: layout0, entries: e0 }));
  pass.setBindGroup(1, device.createBindGroup({ layout: layout1, entries: [{ binding: 0, resource: { buffer: frameBuf } }] }));
  pass.setBindGroup(2, device.createBindGroup({ layout: layout2, entries: [{ binding: 0, resource: { buffer: qBuf } }, { binding: 1, resource: { buffer: outBuf } }] }));
  pass.dispatchWorkgroups(Math.ceil(queries.length / 64));
  pass.end();
  device.queue.submit([enc.finish()]);
  const out = new Float32Array(await readBuffer(device, outBuf, queries.length * query.rows * 16));
  frameBuf.destroy();
  qBuf.destroy();
  outBuf.destroy();
  return queries.map((q, i) => ({ ...q, row: (k) => Array.from(out.subarray((i * query.rows + k) * 4, (i * query.rows + k) * 4 + 4)) }));
}

// ------------------------------------------------------------------------ the comparison

/** The attribute `name` of the primitive as a function vertex -> [x, y, z, w] (missing components 0, 0, 0, 1), or null. */
function cpuAttribute(model, bin, prim, name) {
  const idx = prim.attributes[name];
  if (idx === undefined) return null;
  const n = model.accessors[idx].numComponents;
  const data = readAccessorFloat(model, idx, bin);
  return (v) => {
    const o = [0, 0, 0, 1];
    for (let c = 0; c < n; c++) o[c] = data[v * n + c];
    return o;
  };
}

function expectVec(ctx, got, want, eps, what) {
  want.forEach((x, c) => ctx.near(got[c], x, eps, `${what}[${c}]`));
}

/**
 * Compare the GPU's values with the file's for every index slot of every node. `matrices[n]` is the 3x3 (rows) and
 * `translations[n]` the translation of node n, both worked out here from the node's own numbers.
 */
function compareAll(ctx, opened, results, { linears, translations }) {
  const { model, bin } = opened;
  let slots = 0;
  const seen = new Set();
  for (const r of results) {
    const prim = model.meshes[model.nodes[r.node].mesh].primitives[0];
    const index = prim.indices >= 0 ? readAccessor(model, prim.indices, bin) : null;
    const at = `node ${r.node} slot ${r.vi}`;
    const v = index ? index[r.vi] : r.vi;
    const a = {};
    for (const name of ['POSITION', ...ATTR_NAMES]) a[name] = cpuAttribute(model, bin, prim, name);
    const pos = a.POSITION(v);
    const lin = linears[r.node];
    const world = mulVec(lin, pos).map((x, c) => x + translations[r.node][c]);
    const ok = r.row(0);
    ctx.eq(ok[3], 1, `${at}: clusterVertex ok`);
    expectVec(ctx, ok, world, 1e-5, `${at}: world position`);
    ctx.eq(r.row(2)[3], v, `${at}: the vertex number`);
    let mask = 0;
    ATTR_NAMES.forEach((name, k) => { if (a[name]) mask |= 1 << k; });
    ctx.eq(r.row(1)[3], mask, `${at}: attributes present (bit mask)`);
    const n = a.NORMAL ? a.NORMAL(v).slice(0, 3) : [0, 0, 0];
    expectVec(ctx, r.row(2), n, 1e-6, `${at}: local normal`);
    expectVec(ctx, r.row(1), a.NORMAL ? expectedWorldNormal(lin, n) : [0, 0, 0], 1e-5, `${at}: world normal`);
    const uv0 = a.TEXCOORD_0 ? a.TEXCOORD_0(v) : [0, 0];
    const uv1 = a.TEXCOORD_1 ? a.TEXCOORD_1(v) : [0, 0];
    expectVec(ctx, r.row(3), [uv0[0], uv0[1], uv1[0], uv1[1]], 1e-6, `${at}: texture coordinates`);
    expectVec(ctx, r.row(4), a.TANGENT ? a.TANGENT(v) : [0, 0, 0, 0], 1e-6, `${at}: tangent`);
    expectVec(ctx, r.row(5), a.COLOR_0 ? a.COLOR_0(v) : [1, 1, 1, 1], 1e-6, `${at}: colour`);
    expectVec(ctx, r.row(6), a.COLOR_1 ? a.COLOR_1(v) : [0, 0, 0, 0], 1e-6, `${at}: second colour`);
    const uv2 = a.TEXCOORD_2 ? a.TEXCOORD_2(v) : [0, 0];
    expectVec(ctx, r.row(7), [uv2[0], uv2[1], 0, 0], 1e-6, `${at}: third texture coordinates`);
    seen.add(`${r.node}:${v}`);
    slots++;
  }
  return { slots, vertices: seen.size };
}

/** The 3x3 and the translation of each node of a file, from its translation, rotation and scale. */
function nodeMatrices(model, nodes) {
  const linears = {};
  const translations = {};
  for (const n of nodes) {
    const nd = model.nodes[n];
    linears[n] = linear(nd.rotation || [0, 0, 0, 1], nd.scale || [1, 1, 1]);
    translations[n] = nd.translation || [0, 0, 0];
  }
  return { linears, translations };
}

/** Open `file` (streamed, when asked), fetch every slot of its `queryNodes` (or all its nodes) and compare with the file. */
async function check(ctx, file, { expectRows, maxSlots, stream, inspect, query } = {}) {
  const env = await makeFrame(ctx);
  try {
    const opened = stream ? await openStreamed(env.frame, file.bytes) : await openBytes(env.frame, file.bytes);
    const nodes = file.queryNodes || file.nodes;
    const results = await fetchAll(env, opened, nodes, maxSlots, query);
    const mats = nodeMatrices(opened.model, nodes);
    const done = query ? { slots: results.length, vertices: 0 } : compareAll(ctx, opened, results, mats); // another query shader: the test itself compares
    ctx.assert(done.slots > 0, 'no index slot was compared');
    ctx.eq(env.frame.scene.tables.prims.used, opened.info.prims + opened.info.attrRows, 'prims-table slots in use: prim records plus attribute rows');
    if (expectRows !== undefined) ctx.eq(opened.info.attrRows, expectRows, 'attribute rows');
    const out = { env, opened, results, mats, ...done };
    if (inspect) await inspect(out); // while the frame is still alive
    return out;
  } finally { env.done(); }
}

/** A byte source over `bytes` whose reads of the BIN take a few ms each, as a slow disk does. */
function slowSource(bytes, head) {
  return {
    size: bytes.byteLength,
    async read(offset, length) {
      if (offset < head) return bytes.subarray(offset, offset + length);
      await new Promise((resolve) => setTimeout(resolve, 3));
      return bytes.slice(offset, offset + length);
    },
  };
}

/** Load `bytes` as the viewer loads a big file: the BIN read in small parts while the load goes on. */
async function openStreamed(frame, bytes) {
  const source = slowSource(bytes, layout(bytes).binData);
  const { model, bin } = await loadGlb(source, { readBin: true, streamBin: true, binPartBytes: 256 });
  const info = await frame.load(model, bin);
  await bin.done;
  return { model, bin: bin.bytes, info };
}

// ------------------------------------------------------------------------ tests

/** The prims table as the GPU holds it: the third primitive of droppedFile keeps 255 attributes: NORMAL and TEXCOORD_0 .. TEXCOORD_253. */
async function inspectDropped(ctx, r) {
  const T = r.env.frame.scene.tables;
  const words = new Uint32Array(await readBuffer(r.env.device, T.prims.buffer, T.prims.capacity * 32));
  const slot = r.env.frame.scene.primSlots[2];
  ctx.eq((words[slot * 8 + 5] >> 8) & 255, 255, 'the attribute count of the third primitive');
  const last = words[(words[slot * 8 + 6] + 127) * 8]; // record 254 is the first record of row 127
  ctx.eq(last, 3 | (253 << 8) | (2 << 20), 'the last record kept is TEXCOORD_253, two floats');
}


/** The attribute records of every primitive of the open file as the GPU holds them: { fmt, records: [{ w0, page, byte, stride }] }, by prim slot order. */
async function readRecords(env) {
  const scene = env.frame.scene;
  const T = scene.tables;
  const words = new Uint32Array(await readBuffer(env.device, T.prims.buffer, T.prims.capacity * 32));
  return scene.primSlots.map((slot) => {
    const fmt = words[slot * 8 + 5];
    const count = (fmt >> 8) & 255;
    const first = words[slot * 8 + 6];
    const records = [];
    for (let i = 0; i < count; i++) {
      const at = (first + (i >> 1)) * 8 + (i & 1) * 4;
      records.push({ w0: words[at], page: words[at + 1], byte: words[at + 2], stride: words[at + 3] });
    }
    return { fmt, records };
  });
}

export const tests = [
  {
    name: 'attrs: normal, texture coordinates and a u8 VEC3 colour padded in an interleaved view (stride 36, view offset not 0) are the file\'s values',
    break: 'attr-stride-ignored',
    rule: async (ctx) => {
      const r = await check(ctx, interleavedFile(), { expectRows: 2 }); // three attributes: two rows
      ctx.eq(r.vertices, 8, 'vertices compared');
    },
  },
  {
    name: 'attrs: a normalized unsigned 16-bit texture coordinate is scaled to 0..1',
    break: 'attr-unorm-scale',
    rule: async (ctx) => {
      const r = await check(ctx, unormUvFile(), { expectRows: 1 });
      ctx.eq(r.vertices, 8, 'vertices compared');
    },
  },
  {
    name: 'attrs: seven attributes on one primitive (float, accessor offset, unorm8, unorm16, converted data) are all read, and a primitive with none has none',
    break: 'attr-row-offset',
    rule: async (ctx) => {
      // rows: 7 attributes -> 4 slots; the converted primitive has 2 attributes -> 1 slot; the bare one none
      const r = await check(ctx, sevenFile(), { expectRows: 5 });
      ctx.eq(r.vertices, 24, 'vertices compared (8 on each of 3 primitives)');
      const first = r.results[0].row(1)[3];
      ctx.eq(first, 127, 'the first primitive has all seven attributes'); // bits 0..6
      ctx.eq(r.results[36 * 2].row(1)[3], 0, 'the bare primitive has no attribute');
    },
  },
  {
    name: 'attrs: a file without NORMAL says so (the has-attribute test is false, the fetch is zero) and has its other attributes',
    break: 'attr-normal-invented',
    rule: async (ctx) => {
      const r = await check(ctx, noNormalFile(), { expectRows: 1 });
      ctx.eq(r.results[0].row(1)[3], 4, 'only TEXCOORD_0 is present');
    },
  },
  {
    name: 'attrs: the world normal under a non-uniform scale is the inverse transpose of the node\'s matrix, not the matrix',
    break: 'normal-plain-matrix',
    rule: async (ctx) => {
      const file = normalsFile([
        { translation: [2, -1, 5], rotation: axisQuat([1, 2, 3], 0.7), scale: [1, 3, 0.4] },
        { translation: [-4, 0, 1], rotation: axisQuat([0, 1, 0], 0.4), scale: [0.25, 1, 2] },
      ]);
      const r = await check(ctx, file);
      // the planted defect must make a difference on this file: the plain matrix turns some normal by more than 5 degrees
      const opened = r.opened;
      const nrm = readAccessorFloat(opened.model, opened.model.meshes[0].primitives[0].attributes.NORMAL, opened.bin);
      let worst = 0;
      for (const n of file.nodes) {
        const lin = r.mats.linears[n];
        for (let v = 0; v < 8; v++) {
          const local = [nrm[v * 3], nrm[v * 3 + 1], nrm[v * 3 + 2]];
          const good = expectedWorldNormal(lin, local);
          const plain = normalise(mulVec(lin, local));
          worst = Math.max(worst, Math.hypot(good[0] - plain[0], good[1] - plain[1], good[2] - plain[2]));
        }
      }
      ctx.assert(worst > 0.1, `the scales do not tell the matrix from its inverse transpose (largest difference ${worst})`);
    },
  },
  {
    name: 'attrs: the world normal under a mirror (negative determinant) points out of the surface, the other way from the cofactor alone',
    break: 'normal-mirror-sign',
    rule: async (ctx) => {
      const file = normalsFile([
        { translation: [0, 1, 0], rotation: axisQuat([0, 1, 0], 0.5), scale: [-1, 1, 1] },
        { translation: [5, 0, 2], rotation: axisQuat([1, 0, 1], 1.1), scale: [-2, 1, 0.5] },
        { translation: [-5, 0, 2], rotation: axisQuat([0, 0, 1], 0.3), scale: [1, 2, -1] },
      ]);
      const r = await check(ctx, file);
      for (const n of file.nodes) {
        const m = r.mats.linears[n];
        const det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        ctx.assert(det < 0, `node ${n} is not mirrored (determinant ${det})`);
      }
    },
  },
  {
    name: 'attrs: attributes the GPU cannot read in place (sparse, no bufferView, 3-byte colour) are converted once and read at the right stride',
    break: 'attr-converted-stride',
    rule: async (ctx) => {
      const r = await check(ctx, convertedFile(), { expectRows: 3 }); // five attributes: three rows
      ctx.eq(r.vertices, 8, 'vertices compared');
    },
  },
  {
    name: 'attrs: a streamed load with converted attributes waits for the BIN before it plans, and the attributes are the file\'s',
    break: 'binstream-plans-early',
    rule: async (ctx) => {
      const r = await check(ctx, sevenFile(), { stream: true, expectRows: 5 });
      ctx.eq(r.vertices, 24, 'vertices compared');
    },
  },
  {
    name: 'attrs: forty primitives that share one converted accessor use the pool for it once',
    break: 'attr-convert-per-prim',
    rule: async (ctx) => {
      const vertices = 3000;
      const file = sharedSparseFile(40, vertices);
      const r = await check(ctx, { ...file, queryNodes: [file.nodes[0], file.nodes[39]] }, { maxSlots: 300, expectRows: 40 });
      const copy = vertices * 16; // bytes of the float copy of the colours
      const room = r.opened.model.binLength + 2 * copy + 65536;
      ctx.assert(r.opened.info.pool.used < room, `the pool holds ${r.opened.info.pool.used} bytes: the BIN (${r.opened.model.binLength}) and one copy of ${copy} should fit in ${room}`);
    },
  },
  {
    name: 'attrs: an attribute that is left out is named in skipped (bad name, past 255, JOINTS and WEIGHTS once per file) and the ones kept are right',
    break: 'attr-drop-silent',
    rule: async (ctx) => {
      const file = droppedFile();
      const r = await check(ctx, file, { inspect: (x) => inspectDropped(ctx, x) }); // the first mesh: NORMAL and COLOR_0 are read, the others are not
      const lines = r.opened.info.skipped;
      const about = (re) => lines.filter((l) => re.test(l));
      ctx.eq(about(/attribute COLOR is not read/).length, 1, 'the bare COLOR');
      ctx.eq(about(/attribute _BATCHID is not read/).length, 1, 'the application-specific attribute');
      ctx.eq(about(/JOINTS_n and WEIGHTS_n/).length, 1, 'the joints and weights of two primitives');
      ctx.eq(about(/attribute TEXCOORD_(254|255) is not read/).length, 2, 'the two attributes past 255');
      ctx.eq(lines.length, 5, `skipped lines: ${lines.join(' | ')}`);
    },
  },
  {
    name: 'attrs: float attributes are read as words and give the general path\'s values and the file\'s, in tight, interleaved and offset layouts; integer ones keep the general path',
    break: 'attr-fastpath-stride',
    rule: async (ctx) => {
      for (const [label, file] of [['seven attributes', sevenFile()], ['interleaved', interleavedFile()]]) {
        const r = await check(ctx, file, { query: { wgsl: PATHS_WGSL, rows: PATHS_ROWS } });
        let compared = 0;
        for (const q of r.results) {
          const records = Math.min(q.row(16)[0], 8);
          for (let i = 0; i < records; i++) {
            const fast = q.row(2 * i);
            const general = q.row(2 * i + 1);
            general.forEach((x, c) => ctx.eq(fast[c], x, `${label}: node ${q.node} slot ${q.vi} record ${i} [${c}]: the fast path gives the general path's value`));
            compared++;
          }
        }
        ctx.assert(compared > 0, `${label}: no record was compared`);
        await check(ctx, file); // and both are the file's values (the CPU-read accessors)
      }
    },
  },
  {
    name: 'attrs: a file that writes its attributes in an unusual order (COLOR_0, TEXCOORD_2, TEXCOORD_1, TANGENT, TEXCOORD_0, COLOR_1, NORMAL) is fetched right',
    break: 'attr-order-unsorted',
    rule: async (ctx) => {
      const r = await check(ctx, unusualOrderFile(), { expectRows: 4 }); // seven attributes: four rows
      ctx.eq(r.vertices, 8, 'vertices compared');
      ctx.eq(r.results[0].row(1)[3], 127, 'all seven attributes are present');
    },
  },
  {
    name: 'attrs: a primitive with 257 attributes keeps NORMAL, TEXCOORD_0 and the first colours; the cap takes the others, last, and names them',
    break: 'attr-cap-before-sort',
    rule: async (ctx) => {
      const r = await check(ctx, capFile(), { expectRows: 128, inspect: async (x) => { // 255 attributes: 128 rows
        const prims = await readRecords(x.env);
        const keys = prims[0].records.map((rec) => `${rec.w0 & 255}:${(rec.w0 >> 8) & 255}`);
        ctx.eq(prims[0].records.length, 255, 'the attributes kept');
        ctx.eq(keys.slice(0, 3).join(' '), '1:0 3:0 4:1', 'NORMAL, TEXCOORD_0 and COLOR_1 come first');
        ctx.eq(keys[254], '4:253', 'the last record kept is COLOR_253, not COLOR_255');
      } });
      const lines = r.opened.info.skipped;
      ctx.eq(lines.filter((l) => /attribute COLOR_(254|255) is not read/.test(l)).length, 2, `the two colours past the cap are named: ${lines.join(' | ')}`);
      ctx.eq(lines.length, 2, 'nothing else is skipped');
      ctx.eq(r.results[0].row(1)[3] & 5, 5, 'NORMAL and TEXCOORD_0 are present'); // bits 0 and 2
    },
  },
  {
    name: 'attrs: the presence mask in fmt is the set of NORMAL, TANGENT, TEXCOORD_0, TEXCOORD_1 and COLOR_0 the primitive\'s records hold, and those records come first in that order',
    break: 'attr-mask-mismatch',
    rule: async (ctx) => {
      const order = ['1:0', '2:0', '3:0', '3:1', '4:0']; // bits 0..4
      for (const [label, file] of [['unusual order', unusualOrderFile()], ['seven attributes', sevenFile()], ['no normal', noNormalFile()]]) {
        await check(ctx, file, {
          inspect: async (x) => {
            const prims = await readRecords(x.env);
            prims.forEach((p, k) => {
              const keys = p.records.map((rec) => `${rec.w0 & 255}:${(rec.w0 >> 8) & 255}`);
              const want = order.filter((o) => keys.includes(o));
              let mask = 0;
              for (const o of want) mask |= 1 << order.indexOf(o);
              ctx.eq((p.fmt >>> 16) & 31, mask, `${label}, primitive ${k}: the presence mask (bits 16..20 of fmt) says which of the five are there`);
              ctx.eq(p.fmt >>> 21, 0, `${label}, primitive ${k}: bits 21..31 of fmt are 0 (bit 31 is the planted break's)`);
              ctx.eq(keys.slice(0, want.length).join(' '), want.join(' '), `${label}, primitive ${k}: those records come first, in the fixed order`);
              ctx.assert(keys.slice(want.length).every((o) => !order.includes(o)), `${label}, primitive ${k}: the records after them are none of the five`);
            });
          },
        });
      }
    },
  },
];
