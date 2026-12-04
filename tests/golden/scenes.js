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

// The five synthetic files behind the pinned pictures, written with tests/lib/glbwriter.js.
// `makeScene(name)` builds one. The bytes it makes are committed in tests/golden/scenes/ and the
// pin test reads those files, so a later edit of tests/lib/ cannot move them; this module is only
// how the files were made (python -I tools/golden.py scenes writes them again).
//
//   ground-boxes   a flat ground and boxes of several sizes and turns
//   mirrored       instances with negative scales, alone and under a mirrored parent
//   double-sided   double-sided and single-sided faces, open boxes seen from inside
//   far            the same kind of scene 14 km east and 11 km north of the origin
//   clusters       a wall in front of many small clusters (what occlusion culling has to hide)

import { GlbWriter } from '../lib/glbwriter.js';
import { boxData, gridData, wedgeData, addMesh } from '../lib/synth.js';

export const SCENE_NAMES = ['ground-boxes', 'mirrored', 'double-sided', 'far', 'clusters'];

const material = (w, rgb, extra = {}) => w.material({ pbrMetallicRoughness: { baseColorFactor: [rgb[0], rgb[1], rgb[2], 1], metallicFactor: 0 }, ...extra });
const turnY = (deg) => [0, Math.sin((deg * Math.PI) / 360), 0, Math.cos((deg * Math.PI) / 360)];

const GROUND = [0.45, 0.5, 0.4];
const PALETTE = [[0.85, 0.2, 0.2], [0.2, 0.6, 0.85], [0.9, 0.75, 0.2], [0.3, 0.75, 0.35], [0.7, 0.4, 0.8], [0.9, 0.5, 0.15]];

/** A box without one of its six faces (0: +x, 1: -x, 2: +y, 3: -y, 4: +z, 5: -z). */
function openBox(skip) {
  const b = boxData();
  const idx = [];
  for (let f = 0; f < 6; f++) if (f !== skip) idx.push(...b.indices.slice(f * 6, f * 6 + 6));
  return { ...b, indices: new Uint16Array(idx) };
}

/** A quad in the XY plane, `w` wide and `h` high, standing on y = 0, facing +z. */
const panel = (w, h) => ({
  positions: new Float32Array([-w / 2, 0, 0, w / 2, 0, 0, w / 2, h, 0, -w / 2, h, 0]),
  indices: new Uint16Array([0, 1, 2, 0, 2, 3]),
  min: [-w / 2, 0, 0], max: [w / 2, h, 0],
});

/** A small deterministic number generator (a linear congruential one), so the files are the same every time. */
function sequence(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

const round6 = (v) => Number(v.toFixed(6));

/**
 * Build the file with every number of the JSON text rounded to 6 decimals (so the text holds short numbers only).
 * Accessor bounds are rounded outwards, so they still hold the data; a rotation must stay a unit quaternion
 * within the reader's tolerance.
 */
function finish(w) {
  const walk = (value, key) => {
    if (typeof value === 'number') return round6(value);
    if (Array.isArray(value)) return value.map((v) => walk(v, key));
    if (value && typeof value === 'object') return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, walk(v, k)]));
    return value;
  };
  const json = walk(w.json, '');
  for (const acc of json.accessors || []) {
    const source = w.json.accessors[json.accessors.indexOf(acc)];
    if (source.min) acc.min = source.min.map((v) => (round6(v) > v ? round6(round6(v) - 1e-6) : round6(v)));
    if (source.max) acc.max = source.max.map((v) => (round6(v) < v ? round6(round6(v) + 1e-6) : round6(v)));
  }
  for (const node of json.nodes || []) {
    if (node.rotation && Math.abs(node.rotation.reduce((a, c) => a + c * c, 0) - 1) > 1e-5) throw new Error('a rounded rotation is not a unit quaternion');
  }
  w.json = json;
  return w.build();
}

function groundBoxes() {
  const w = new GlbWriter();
  const nodes = [w.node({ name: 'ground', mesh: addMesh(w, gridData(8, 60), { material: material(w, GROUND) }) })];
  const meshes = PALETTE.map((c) => addMesh(w, boxData(), { material: material(w, c) }));
  const boxes = [
    [0, [-14, 1, -6], [2, 2, 2], 0], [1, [-7, 2, 4], [3, 4, 3], 25], [2, [0, 0.5, 0], [1, 1, 1], 0],
    [3, [6, 1.5, -5], [2, 3, 2], 60], [4, [12, 0.75, 3], [4, 1.5, 1.5], -20], [5, [-3, 3, -12], [2, 6, 2], 10],
    [0, [9, 2.5, 9], [1.5, 5, 1.5], 0], [1, [-12, 0.5, 11], [6, 1, 2], 80], [2, [3, 1, 12], [2, 2, 2], 45],
    [3, [16, 0.5, -10], [3, 1, 3], 0],
  ];
  for (const [m, t, s, yaw] of boxes) nodes.push(w.node({ mesh: meshes[m], translation: t, scale: s, rotation: turnY(yaw) }));
  w.scene(nodes);
  return finish(w);
}

function mirrored() {
  const w = new GlbWriter();
  const nodes = [w.node({ name: 'ground', mesh: addMesh(w, gridData(4, 50), { material: material(w, GROUND) }) })];
  const wedge = addMesh(w, wedgeData(), { material: material(w, PALETTE[1]) });
  const box = addMesh(w, boxData(), { material: material(w, PALETTE[0]) });
  const variants = [
    [[-12, 0, 0], [1, 1, 1], 0], [[-6, 0, 0], [-1, 1, 1], 0], [[0, 0, 0], [1, 1, -1], 0], [[6, 0, 0], [-1, 1, -1], 0],
    [[12, 0, 0], [1, 2, 0.5], 0], [[-12, 0, -8], [-2, 1, 1], 0], [[-6, 1, -8], [1, -1, 1], 0], [[0, 0, -8], [-1, 1, 1], 45],
  ];
  for (const [t, s, yaw] of variants) nodes.push(w.node({ mesh: wedge, translation: t, scale: s, rotation: turnY(yaw) }));
  // a mirrored parent: its first child is mirrored in the end, its second (mirrored again) is not
  const inside = w.node({ mesh: wedge, translation: [1, 0, 0] });
  const again = w.node({ mesh: box, translation: [-2, 0.5, 0], scale: [-1, 1, 1] });
  const plain = w.node({ mesh: box, translation: [-4.5, 0.5, 0] });
  nodes.push(w.node({ name: 'mirrored parent', children: [inside, again, plain], translation: [10, 0, -8], scale: [-1, 1, 1] }));
  nodes.push(w.node({ mesh: box, translation: [3, 0.5, 7], scale: [-2, 1, 1] }));
  w.scene(nodes);
  return finish(w);
}

function doubleSided() {
  const w = new GlbWriter();
  const nodes = [w.node({ name: 'ground', mesh: addMesh(w, gridData(4, 40), { material: material(w, GROUND) }) })];
  const two = (c) => material(w, c, { doubleSided: true });
  const one = (c) => material(w, c);
  nodes.push(w.node({ mesh: addMesh(w, panel(6, 4), { material: two(PALETTE[4]) }), translation: [-8, 0, 0], rotation: turnY(30) }));
  nodes.push(w.node({ mesh: addMesh(w, panel(6, 4), { material: one(PALETTE[2]) }), translation: [-1, 0, 0] }));
  nodes.push(w.node({ mesh: addMesh(w, openBox(2), { material: one(PALETTE[0]) }), translation: [6, 1.5, 0], scale: [3, 3, 3] }));
  nodes.push(w.node({ mesh: addMesh(w, openBox(2), { material: two(PALETTE[1]) }), translation: [12, 1.5, 0], scale: [3, 3, 3] }));
  nodes.push(w.node({ mesh: addMesh(w, openBox(4), { material: two(PALETTE[3]) }), translation: [6, 1.5, 7], scale: [3, 3, 3], rotation: turnY(30) }));
  // a double-sided triangle under a rotated, moved parent
  const tri = addMesh(w, { positions: new Float32Array([0, 0, 0, 3, 0, 0, 0, 3, 0]), indices: new Uint16Array([0, 1, 2]), min: [0, 0, 0], max: [3, 3, 0] }, { material: two(PALETTE[5]) });
  nodes.push(w.node({ name: 'parent', children: [w.node({ mesh: tri, translation: [1, 0, 0] })], translation: [-6, 0, 8], rotation: turnY(90) }));
  w.scene(nodes);
  return finish(w);
}

function far() {
  const w = new GlbWriter();
  const meshes = PALETTE.map((c) => addMesh(w, boxData(), { material: material(w, c) }));
  const wedge = addMesh(w, wedgeData(), { material: material(w, PALETTE[1]) });
  const two = addMesh(w, panel(5, 3), { material: material(w, PALETTE[4], { doubleSided: true }) });
  const kids = [w.node({ name: 'ground', mesh: addMesh(w, gridData(10, 120), { material: material(w, GROUND) }) })];
  const boxes = [
    [0, [0, 0.5, 0], [1, 1, 1], 0], [1, [-6, 1, -3], [2, 2, 2], 20], [2, [5, 1.5, 2], [2, 3, 2], 0],
    [3, [-3, 0.5, 7], [4, 1, 1], 70], [4, [9, 2, -6], [3, 4, 3], 35], [5, [0, 0.25, -9], [6, 0.5, 2], 0],
  ];
  for (const [m, t, s, yaw] of boxes) kids.push(w.node({ mesh: meshes[m], translation: t, scale: s, rotation: turnY(yaw) }));
  kids.push(w.node({ mesh: wedge, translation: [12, 0, 4], scale: [-1.5, 1.5, 1.5] }));
  kids.push(w.node({ mesh: two, translation: [-10, 0, 6], rotation: turnY(-40) }));
  w.scene([w.node({ name: 'far', children: kids, translation: [14000, 0, -11000] })]);
  return finish(w);
}

function clusters() {
  const w = new GlbWriter();
  const next = sequence(7351);
  const nodes = [w.node({ name: 'ground', mesh: addMesh(w, gridData(8, 90), { material: material(w, GROUND) }) })];
  const meshes = PALETTE.map((c) => addMesh(w, boxData(), { material: material(w, c) }));
  nodes.push(w.node({ name: 'wall', mesh: meshes[0], translation: [0, 4, 4], scale: [26, 8, 1] }));
  // sixty buildings behind the wall; some are taller than it
  for (let j = 0; j < 6; j++) {
    for (let i = 0; i < 10; i++) {
      const h = 1 + next() * 10;
      nodes.push(w.node({ mesh: meshes[1 + ((i + j) % 5)], translation: [-19.8 + i * 4.4 + (next() - 0.5), h / 2, -6 - j * 5 + (next() - 0.5)], scale: [2.5, h, 2.5], rotation: turnY(next() * 90) }));
    }
  }
  // twelve small wavy patches, three clusters each, on the ground among them
  const patch = addMesh(w, gridData(12, 3, 0.2), { material: material(w, PALETTE[3]) });
  for (let k = 0; k < 12; k++) nodes.push(w.node({ mesh: patch, translation: [-18 + (k % 6) * 7, 0.25, -8.5 - Math.floor(k / 6) * 10] }));
  w.scene(nodes);
  return finish(w);
}

const BUILDERS = { 'ground-boxes': groundBoxes, mirrored, 'double-sided': doubleSided, far, clusters };

/** The bytes of scene `name` (a GLB file). */
export function makeScene(name) {
  if (!BUILDERS[name]) throw new Error(`no scene named ${name}`);
  return BUILDERS[name]();
}
