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

// What the selection UI asks of a loaded scene (view modes design, sections 5.1 and 6.2): the key of a node and the node of a key, the
// live nodes below a node, the box of a subtree, and the facts of one node for the Info panel (name, path, materials, triangles, size,
// extras). Pure data: no page, no GPU. The keys are the ones of src/core/selection.js (`keyIndex`, made once per load).

import { keyIndex } from './selection.js';
import { meshNodeBox } from './scenegraph.js';

const KEY_MAPS = new WeakMap(); // a scene's graph -> Map(node index -> key)

/**
 * The key of every live node of `scene`, as a Map from node index to key: the reverse of `keyIndex`, made once per load.
 * @returns {Map<number, string>} empty when no file is shown
 */
export function keyMap(scene) {
  const graph = scene.graph;
  if (!graph || !scene.model) return new Map();
  let m = KEY_MAPS.get(graph);
  if (m) return m;
  m = new Map();
  for (const [key, node] of keyIndex(scene)) m.set(node, key);
  KEY_MAPS.set(graph, m);
  return m;
}

/** The live children of node `i` (a node of the file that is not reached from the scene is not drawn and not listed). */
export function liveChildren(scene, i) {
  const live = scene.graph.live;
  return scene.model.nodes[i].children.filter((c) => live[c]);
}

/**
 * Append node `i` and every live node below it to `out` (parents first). Each node once, however the list came to name it twice.
 * @param {object} scene @param {number} i @param {number[]} [out] @param {Uint8Array} [seen] a mark per node: nodes already marked are skipped, and marked
 * @returns {number[]} `out`
 */
export function subtreeOf(scene, i, out = [], seen = null) {
  const nodes = scene.model.nodes;
  const live = scene.graph.live;
  const stack = [i];
  while (stack.length) {
    const n = stack.pop();
    if (!live[n]) continue;
    if (seen) { if (seen[n]) continue; seen[n] = 1; }
    out.push(n);
    const kids = nodes[n].children;
    for (let k = kids.length - 1; k >= 0; k--) stack.push(kids[k]);
  }
  return out;
}

/** The world box of the meshes in the subtree of `node` (every node in `nodes`), or null when none has bounds. */
export function boxOfNodes(scene, nodes) {
  const cache = new Map();
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  let any = false;
  for (const i of nodes) {
    const b = meshNodeBox(scene.model, scene.graph, i, cache);
    if (b === null) continue;
    any = true;
    for (let c = 0; c < 3; c++) {
      if (b.min[c] < min[c]) min[c] = b.min[c];
      if (b.max[c] > max[c]) max[c] = b.max[c];
    }
  }
  return any ? { min, max } : null;
}

/** The box of the subtrees of `nodes` (glTF node indices) together. */
export function boxOfSubtrees(scene, nodes) {
  const seen = new Uint8Array(scene.model.nodes.length);
  const all = [];
  for (const n of nodes) subtreeOf(scene, n, all, seen);
  return boxOfNodes(scene, all);
}

const toSrgb = (c) => {
  const x = Math.min(1, Math.max(0, c));
  return Math.round(255 * (x <= 0.0031308 ? x * 12.92 : 1.055 * Math.pow(x, 1 / 2.4) - 0.055));
};

/** A material's name and base colour as the page shows it: `css` is `rgb(r, g, b)` in sRGB. `index` -1 is the default material (no material in the file). */
function materialFacts(model, index) {
  if (index < 0 || !model.materials[index]) return { index: -1, name: 'default', colour: [0.8, 0.8, 0.8, 1], css: `rgb(${toSrgb(0.8)}, ${toSrgb(0.8)}, ${toSrgb(0.8)})` };
  const m = model.materials[index];
  const c = m.pbrMetallicRoughness.baseColorFactor;
  return { index, name: m.name, colour: c.slice(0, 4), css: `rgb(${toSrgb(c[0])}, ${toSrgb(c[1])}, ${toSrgb(c[2])})` };
}

/** The primitives of a mesh that are drawn (triangle shapes with positions). */
function drawable(model, mesh) {
  return model.meshes[mesh].primitives.filter((p) => p.mode >= 4 && p.attributes.POSITION !== undefined && p.usableCount !== 0);
}

/** How many materials the Info panel lists for a group before it says "and more". */
export const MAX_MATERIALS = 12;

/**
 * The facts of node `node` for the Info panel.
 * `triangles`: the triangles of the node's own mesh (0 for a group); `subtreeTriangles`: with everything below it.
 * `materials`: those of the node's own mesh, or of the subtree for a group, at most MAX_MATERIALS (`moreMaterials` counts the rest).
 * `box`: the world box of the subtree, `{ min, max, size }`, or null when no mesh has bounds.
 * @returns {{ node: number, key: string, name: string, path: string[], children: number, hasMesh: boolean, triangles: number,
 *   subtreeTriangles: number, materials: object[], moreMaterials: number, box: object | null, extras: unknown } | null} null when `node` is not in the scene shown
 */
export function describeNode(scene, node) {
  const model = scene.model;
  const graph = scene.graph;
  if (!model || !graph || !(node >= 0) || !graph.live[node]) return null;
  const n = model.nodes[node];
  const path = [];
  for (let at = node; at >= 0; at = model.nodes[at].parent) {
    path.push(model.nodes[at].name);
    const parent = model.nodes[at].parent;
    if (parent < 0 || !graph.live[parent]) break;
  }
  path.reverse();
  const nodes = subtreeOf(scene, node);
  let own = 0;
  let total = 0;
  const seen = new Map(); // material index -> facts
  const hasMesh = n.mesh >= 0;
  for (const i of nodes) {
    const mesh = model.nodes[i].mesh;
    if (mesh < 0) continue;
    for (const p of drawable(model, mesh)) {
      total += p.shapeCount;
      if (i === node) own += p.shapeCount;
      if ((i === node || !hasMesh) && !seen.has(p.material)) seen.set(p.material, materialFacts(model, p.material));
    }
  }
  const list = [...seen.values()];
  const box = boxOfNodes(scene, nodes);
  return {
    node,
    key: keyMap(scene).get(node),
    name: n.name,
    path,
    children: liveChildren(scene, node).length,
    hasMesh,
    triangles: own,
    subtreeTriangles: total,
    materials: list.slice(0, MAX_MATERIALS),
    moreMaterials: Math.max(0, list.length - MAX_MATERIALS),
    box: box && { ...box, size: [0, 1, 2].map((c) => box.max[c] - box.min[c]) },
    extras: n.extras,
  };
}
