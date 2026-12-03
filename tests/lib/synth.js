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

// Synthetic GLB files for the picture tests, written with tests/lib/glbwriter.js. Every
// scene is made of simple shapes so that a picture means something: a box is a box.

import { GlbWriter } from './glbwriter.js';

const TRI = 4;

/** A box of side 1 centred on the origin: 8 shared vertices, 12 triangles, counter-clockwise from outside. */
export function boxData() {
  const p = [];
  for (let i = 0; i < 8; i++) p.push((i & 1 ? 0.5 : -0.5), (i & 2 ? 0.5 : -0.5), (i & 4 ? 0.5 : -0.5));
  // corner index = x + 2y + 4z (bit set = positive side)
  const quads = [
    [1, 3, 7, 5], [0, 4, 6, 2], // +x, -x
    [2, 6, 7, 3], [0, 1, 5, 4], // +y, -y
    [4, 5, 7, 6], [0, 2, 3, 1], // +z, -z
  ];
  const idx = [];
  for (const [a, b, c, d] of quads) idx.push(a, b, c, a, c, d);
  return { positions: new Float32Array(p), indices: new Uint16Array(idx), min: [-0.5, -0.5, -0.5], max: [0.5, 0.5, 0.5] };
}

/** A grid of n x n squares in the XZ plane, size x size metres, centred; counter-clockwise seen from +Y. */
export function gridData(n, size, wave = 0) {
  const p = [];
  for (let j = 0; j <= n; j++) {
    for (let i = 0; i <= n; i++) {
      const x = (i / n - 0.5) * size;
      const z = (j / n - 0.5) * size;
      p.push(x, wave * Math.sin(i * 0.7) * Math.cos(j * 0.9), z);
    }
  }
  const idx = [];
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const a = j * (n + 1) + i;
      const b = a + 1;
      const c = a + n + 1;
      const d = c + 1;
      idx.push(a, c, d, a, d, b);
    }
  }
  let min = [Infinity, Infinity, Infinity];
  let max = [-Infinity, -Infinity, -Infinity];
  for (let k = 0; k < p.length; k += 3) for (let c = 0; c < 3; c++) { min[c] = Math.min(min[c], p[k + c]); max[c] = Math.max(max[c], p[k + c]); }
  return { positions: new Float32Array(p), indices: n * n * 2 * 3 > 65535 ? new Uint32Array(idx) : new Uint16Array(idx), min, max };
}

/** A tetrahedron-like wedge that is not mirror-symmetric (so a mirrored copy looks different). */
export function wedgeData() {
  const positions = new Float32Array([0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 1]);
  // outward faces, counter-clockwise from outside
  const indices = new Uint16Array([0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]);
  return { positions, indices, min: [0, 0, 0], max: [2, 1, 1] };
}

/** Add a mesh from `data` ({ positions, indices }) and return the mesh index. */
export function addMesh(w, data, { material, indexArray } = {}) {
  const pos = w.accessor(data.positions, 'VEC3', { min: data.min, max: data.max, target: 34962 });
  const ind = data.indices ? w.accessor(indexArray ? indexArray.from(data.indices) : data.indices, 'SCALAR', { target: 34963 }) : undefined;
  const prim = { attributes: { POSITION: pos } };
  if (ind !== undefined) prim.indices = ind;
  if (material !== undefined) prim.material = material;
  return w.mesh([prim]);
}

const mat = (w, rgb, extra = {}) => w.material({ pbrMetallicRoughness: { baseColorFactor: [rgb[0], rgb[1], rgb[2], 1], metallicFactor: 0 }, ...extra });

/**
 * A scene that uses everything the draw path has to get right: instancing (one box mesh,
 * four nodes), a mirrored node, a double-sided triangle under a rotated parent, a node to hide,
 * 8-, 16- and 32-bit indices, a non-indexed list, a strip, a fan, interleaved positions, and
 * grids with several clusters (over 128 triangles).
 * @returns {{ bytes: Uint8Array, nodes: { [name: string]: number }, hidden: string }}
 */
export function mixedScene() {
  const w = new GlbWriter();
  const red = mat(w, [0.9, 0.15, 0.15]);
  const green = mat(w, [0.2, 0.7, 0.25]);
  const blue = mat(w, [0.2, 0.3, 0.9]);
  const yellow = mat(w, [0.9, 0.8, 0.2]);
  const grey = mat(w, [0.55, 0.55, 0.55]);
  const two = mat(w, [0.8, 0.3, 0.8], { doubleSided: true });
  const nodes = {};
  const list = [];
  const add = (name, node) => { nodes[name] = w.node({ name, ...node }); list.push(nodes[name]); return nodes[name]; };

  const box = addMesh(w, boxData(), { material: red });
  add('box a', { mesh: box, translation: [-6, 0.5, 0] });
  add('box b', { mesh: box, translation: [0, 1, 0], scale: [1, 2, 1] });
  add('box c', { mesh: box, translation: [6, 0.5, 3], rotation: [0, 0.3826834, 0, 0.9238795] });
  add('hidden box', { mesh: box, translation: [-12, 0.5, 6], scale: [2, 2, 2] });

  const wedge = addMesh(w, wedgeData(), { material: blue });
  add('wedge', { mesh: wedge, translation: [-6, 0, -8] });
  add('wedge mirrored', { mesh: wedge, translation: [6, 0, -8], scale: [-1, 1, 1] });

  const ground = addMesh(w, gridData(1, 40), { material: grey });
  add('ground', { mesh: ground });

  // a double-sided triangle under a rotated, moved parent
  const tri = addMesh(w, { positions: new Float32Array([0, 0, 0, 3, 0, 0, 0, 3, 0]), indices: new Uint16Array([0, 1, 2]), min: [0, 0, 0], max: [3, 3, 0] }, { material: two });
  const child = w.node({ name: 'double sided', mesh: tri, translation: [1, 0, 0] });
  nodes['double sided'] = child;
  add('parent', { children: [child], translation: [10, 0, -8], rotation: [0, 0.7071068, 0, 0.7071068] });

  // index types and primitive modes
  const quadPos = new Float32Array([0, 0, 0, 2, 0, 0, 2, 2, 0, 0, 2, 0]);
  const quadBox = { min: [0, 0, 0], max: [2, 2, 0], positions: quadPos };
  const u8 = addMesh(w, { ...quadBox, indices: new Uint8Array([0, 1, 2, 0, 2, 3]) }, { material: green });
  add('u8 quad', { mesh: u8, translation: [12, 0, 0] });
  const u32 = addMesh(w, gridData(12, 6, 0.4), { material: yellow, indexArray: Uint32Array });
  add('u32 grid', { mesh: u32, translation: [-14, 0.2, 12] });
  const u16 = addMesh(w, gridData(20, 8, 0.5), { material: green });
  add('u16 grid', { mesh: u16, translation: [2, 0.2, 12] });

  const stripPos = w.accessor(new Float32Array([0, 0, 0, 2, 0, 0, 0, 2, 0, 2, 2, 0]), 'VEC3', { min: [0, 0, 0], max: [2, 2, 0] });
  add('strip', { mesh: w.mesh([{ attributes: { POSITION: stripPos }, mode: 5, material: yellow }]), translation: [-12, 0, -4] });
  const fanPos = w.accessor(new Float32Array([1, 1, 0, 2, 0, 0, 2, 2, 0, 0, 2, 0, 0, 0, 0]), 'VEC3', { min: [0, 0, 0], max: [2, 2, 0] });
  add('fan', { mesh: w.mesh([{ attributes: { POSITION: fanPos }, mode: 6, material: red }]), translation: [12, 0, 6] });
  const listPos = w.accessor(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0]), 'VEC3', { min: [0, 0, 0], max: [1, 1, 0] });
  add('list', { mesh: w.mesh([{ attributes: { POSITION: listPos }, material: blue }]), translation: [-12, 0, 2] });

  // interleaved: position and a normal share a buffer view with stride 24
  const b = boxData();
  const normals = new Float32Array(b.positions.length).fill(0);
  const il = w.interleaved([
    { name: 'POSITION', data: b.positions, type: 'VEC3', min: b.min, max: b.max },
    { name: 'NORMAL', data: normals, type: 'VEC3' },
  ]);
  const ind = w.accessor(b.indices, 'SCALAR', { target: 34963 });
  add('interleaved', { mesh: w.mesh([{ attributes: il.attributes, indices: ind, material: green }]), translation: [14, 0.5, -10] });

  w.scene(list);
  return { bytes: w.build(), nodes, hidden: 'hidden box' };
}

/**
 * Two horizontal squares for the depth test: a ground square at y = 0 and a plate `step` metres
 * above it, both `size` metres wide. The plate is listed after the ground, or before it.
 */
export function stepScene({ step = 0.02, size = 40, plateFirst = false } = {}) {
  const w = new GlbWriter();
  const lower = mat(w, [0.8, 0.1, 0.1]);
  const upper = mat(w, [0.1, 0.8, 0.1]);
  const sq = (h) => ({ positions: new Float32Array([-1, h, -1, -1, h, 1, 1, h, 1, 1, h, -1]), indices: new Uint16Array([0, 1, 2, 0, 2, 3]), min: [-1, h, -1], max: [1, h, 1] });
  const g = addMesh(w, sq(0), { material: lower });
  const p = addMesh(w, sq(step), { material: upper });
  const a = w.node({ name: 'ground', mesh: g, scale: [size / 2, 1, size / 2] });
  const b = w.node({ name: 'plate', mesh: p, scale: [size / 2, 1, size / 2] });
  w.scene(plateFirst ? [b, a] : [a, b]);
  return { bytes: w.build() };
}

/** `count` boxes of one colour in a row along x, `spacing` metres apart, centred on the origin. */
export function boxRow(count, rgb, { spacing = 2, y = 0.5 } = {}) {
  const w = new GlbWriter();
  const mesh = addMesh(w, boxData(), { material: mat(w, rgb) });
  const nodes = [];
  for (let i = 0; i < count; i++) nodes.push(w.node({ mesh, translation: [(i - (count - 1) / 2) * spacing, y, 0] }));
  w.scene(nodes);
  return w.build();
}
