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

// The scene graph of a loaded glTF model: which nodes are shown, their world matrices
// (f64, column-major), mirrored nodes, bounds of mesh nodes, and the counts the stats page
// and the viewer share. It reads the model of src/core/gltf.js and keeps no geometry.
//
//   buildGraph(model)                 world matrices and the order of the live nodes
//   meshNodeBox(model, graph, node)   world box of a node's mesh, or null
//   coreBox(model, graph)             the 5-95 % box of mesh-node centres (architecture note, section 10)
//   totals(model, graph)              counts for the stats page
//   groupTotals(model, graph)         the same, per root node
//
// Only nodes reachable from the scene to show (sceneRoots) are "live".

import { nodeLocalMatrix, sceneRoots } from './gltf.js';
import { isBroken } from './testhooks.js';

/** out = a * b for column-major 4x4 matrices (a and b may not alias out). */
export function mul4(a, b, out = new Float64Array(16)) {
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    }
  }
  return out;
}

/** Determinant of the upper 3x3 of a column-major matrix: negative means the node mirrors. */
export function det3(m) {
  return m[0] * (m[5] * m[10] - m[9] * m[6]) - m[4] * (m[1] * m[10] - m[9] * m[2]) + m[8] * (m[1] * m[6] - m[5] * m[2]);
}

/**
 * @param {object} model from buildModel / loadGlb
 * @returns {{ roots: number[], order: number[], live: Uint8Array, world: Float64Array, mirrored: Uint8Array, depth: Int32Array }}
 *   `order` lists the live nodes parents-first (depth-first). `world[16 * i ..]` is node i's matrix.
 */
export function buildGraph(model) {
  const n = model.nodes.length;
  const world = new Float64Array(16 * n);
  const live = new Uint8Array(n);
  const mirrored = new Uint8Array(n);
  const depth = new Int32Array(n);
  const order = [];
  const roots = sceneRoots(model).slice();
  const local = new Float64Array(16);
  const tmp = new Float64Array(16);
  const stack = [];
  for (let k = roots.length - 1; k >= 0; k--) stack.push(roots[k]);
  while (stack.length) {
    const i = stack.pop();
    if (live[i]) continue; // a node reached twice is drawn once
    live[i] = 1;
    order.push(i);
    const node = model.nodes[i];
    nodeLocalMatrix(node, local);
    const w = world.subarray(16 * i, 16 * i + 16);
    if (node.parent < 0 || !live[node.parent]) {
      w.set(local);
      depth[i] = 0;
    } else {
      const p = world.subarray(16 * node.parent, 16 * node.parent + 16);
      // world = parent * local; the planted break multiplies the other way round
      mul4(isBroken('scenegraph-parent-order-swapped') ? local : p, isBroken('scenegraph-parent-order-swapped') ? p : local, tmp);
      w.set(tmp);
      depth[i] = depth[node.parent] + 1;
    }
    mirrored[i] = det3(isBroken('scenegraph-mirror-ignores-parent') ? local : w) < 0 ? 1 : 0;
    for (let k = node.children.length - 1; k >= 0; k--) stack.push(node.children[k]);
  }
  return { roots, order, live, world, mirrored, depth };
}

/** The local-space box (min, max) of a mesh: the union of its primitives' POSITION min/max, or null. */
export function meshBox(model, meshIndex) {
  const mesh = model.meshes[meshIndex];
  let min = null;
  let max = null;
  for (const p of mesh.primitives) {
    if (p.attributes.POSITION === undefined) continue;
    const a = model.accessors[p.attributes.POSITION];
    if (a.min === null || a.max === null) continue;
    if (min === null) { min = a.min.slice(0, 3); max = a.max.slice(0, 3); continue; }
    for (let c = 0; c < 3; c++) { min[c] = Math.min(min[c], a.min[c]); max[c] = Math.max(max[c], a.max[c]); }
  }
  return min === null ? null : { min, max };
}

/** The world-space axis-aligned box of node `i`'s mesh, or null (no mesh, or no bounds known). */
export function meshNodeBox(model, graph, i, cache = null) {
  const node = model.nodes[i];
  if (node.mesh < 0) return null;
  let b = cache ? cache.get(node.mesh) : undefined;
  if (b === undefined) {
    b = meshBox(model, node.mesh);
    if (cache) cache.set(node.mesh, b);
  }
  if (b === null) return null;
  const m = graph.world.subarray(16 * i, 16 * i + 16);
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (let k = 0; k < 8; k++) {
    const x = k & 1 ? b.max[0] : b.min[0];
    const y = k & 2 ? b.max[1] : b.min[1];
    const z = k & 4 ? b.max[2] : b.min[2];
    for (let c = 0; c < 3; c++) {
      const v = m[c] * x + m[4 + c] * y + m[8 + c] * z + m[12 + c];
      if (v < min[c]) min[c] = v;
      if (v > max[c]) max[c] = v;
    }
  }
  return { min, max };
}

/**
 * The "core box": per axis, the 5th to 95th percentile of the world box centres of all live
 * mesh nodes (architecture note, section 10). It follows where the objects are, not how big
 * they are, so one huge ground plane or a far ring does not stretch the start view.
 * @returns {{ min: number[], max: number[], count: number, all: { min: number[], max: number[] } } | null}
 */
export function coreBox(model, graph) {
  const centres = [[], [], []];
  const all = { min: [Infinity, Infinity, Infinity], max: [-Infinity, -Infinity, -Infinity] };
  const cache = new Map();
  for (const i of graph.order) {
    const b = meshNodeBox(model, graph, i, cache);
    if (b === null) continue;
    for (let c = 0; c < 3; c++) {
      centres[c].push((b.min[c] + b.max[c]) / 2);
      all.min[c] = Math.min(all.min[c], b.min[c]);
      all.max[c] = Math.max(all.max[c], b.max[c]);
    }
  }
  const count = centres[0].length;
  if (count === 0) return null;
  const lo = isBroken('startview-uses-minmax') ? 0 : 0.05;
  const hi = isBroken('startview-uses-minmax') ? 1 : 0.95;
  const min = [0, 0, 0];
  const max = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    const s = Float64Array.from(centres[c]).sort();
    min[c] = s[Math.floor(lo * (count - 1))];
    max[c] = s[Math.ceil(hi * (count - 1))];
  }
  return { min, max, count, all };
}

/** Triangles, vertices and instance counts of one mesh primitive list (shapes drawn as triangles only). */
function meshCounts(model) {
  const out = new Array(model.meshes.length);
  for (let m = 0; m < out.length; m++) {
    let triangles = 0;
    let vertices = 0;
    let primitives = 0;
    for (const p of model.meshes[m].primitives) {
      primitives++;
      vertices += p.vertexCount;
      if (p.mode >= 4) triangles += p.shapeCount;
    }
    out[m] = { triangles, vertices, primitives };
  }
  return out;
}

/** How many live nodes use each mesh. */
function meshUsers(model, graph) {
  const users = new Int32Array(model.meshes.length);
  for (const i of graph.order) if (model.nodes[i].mesh >= 0) users[model.nodes[i].mesh]++;
  return users;
}

function addNode(t, model, graph, mc, users, i) {
  t.nodes++;
  const node = model.nodes[i];
  if (node.mesh < 0) return;
  t.meshNodes++;
  t.primitives += mc[node.mesh].primitives;
  t.triangles += mc[node.mesh].triangles;
  t.vertices += mc[node.mesh].vertices;
  const shared = users[node.mesh] > 1 && !isBroken('stats-instances-miscount');
  if (shared) t.instances++;
}

const empty = () => ({ nodes: 0, meshNodes: 0, primitives: 0, triangles: 0, vertices: 0, instances: 0 });

/**
 * Counts over the live part of the file. Triangles and vertices count every use of a mesh
 * (an instanced mesh counts once per node). `instances` is the number of nodes whose mesh is
 * used by more than one node.
 */
export function totals(model, graph) {
  const mc = meshCounts(model);
  const users = meshUsers(model, graph);
  const t = empty();
  for (const i of graph.order) addNode(t, model, graph, mc, users, i);
  t.sharedMeshes = users.reduce((n, u) => n + (u > 1 ? 1 : 0), 0);
  return t;
}

/** Counts per root node: [{ node, name, depth1: child count, ...totals }]. */
export function groupTotals(model, graph) {
  const mc = meshCounts(model);
  const users = meshUsers(model, graph);
  const out = [];
  for (const root of graph.roots) {
    const t = empty();
    const stack = [root];
    const seen = new Set();
    while (stack.length) {
      const i = stack.pop();
      if (seen.has(i)) continue;
      seen.add(i);
      addNode(t, model, graph, mc, users, i);
      for (const c of model.nodes[i].children) stack.push(c);
    }
    out.push({ node: root, name: model.nodes[root].name, children: model.nodes[root].children.length, ...t });
  }
  return out;
}

/**
 * A node name as it is written in a key: a backslash before each `/`, `[`, `]` and `\`, and before a `#` at the start, so that the
 * separator, the `[k]` suffix and the `#k` of an unnamed node can only come from the rule below. A root "a/b" and a child "b" of the
 * root "a" are `a\/b` and `a/b`; the siblings "x", "x" and "x[0]" are `x[0]`, `x[1]` and `x\[0\]`; a node named "#2" is `\#2` and an
 * unnamed one at position 2 is `#2`. A name without those characters (and not starting with `#`) is written as it is.
 */
export function escapeName(name) {
  if (isBroken('nodekey-unescaped')) return name; // planted break: names are written as they are, so keys can collide
  const escaped = name.replace(/[\\/[\]]/g, '\\$&');
  return escaped[0] === '#' ? `\\${escaped}` : escaped;
}

/**
 * The identity key of node `i` (architecture note, section 3.4): the names from the scene root down,
 * joined with "/", each name written with `escapeName` (a backslash before `/`, `[`, `]`, `\` and a leading `#`). An unnamed node is
 * `#<its position among its siblings>`; siblings that share a name are `name[k]`, k counting from 0 in order.
 * The keys of the nodes of a file are all distinct.
 */
export function nodeKey(model, graph, i) {
  const parts = [];
  for (let at = i; at >= 0; at = model.nodes[at].parent) {
    const parent = model.nodes[at].parent;
    const siblings = parent < 0 || !graph.live[parent] ? graph.roots : model.nodes[parent].children;
    const name = model.nodes[at].name;
    if (name === '') {
      parts.push(`#${siblings.indexOf(at)}`);
    } else {
      const same = siblings.filter((s) => model.nodes[s].name === name);
      parts.push(same.length > 1 && !isBroken('nodekey-ignores-duplicates') ? `${escapeName(name)}[${same.indexOf(at)}]` : escapeName(name));
    }
    if (siblings === graph.roots) break;
  }
  return parts.reverse().join('/');
}
