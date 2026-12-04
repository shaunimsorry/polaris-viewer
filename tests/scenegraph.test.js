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

// The scene graph: world matrices, mirrored nodes, and the counts the stats page shows.

import { loadGlb } from '../src/core/gltf.js';
import { buildGraph, nodeKey, totals, groupTotals } from '../src/core/scenegraph.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh, boxData } from './lib/synth.js';

async function open(bytes) {
  const { model } = await loadGlb(bytes);
  return { model, graph: buildGraph(model) };
}

export const tests = [
  {
    name: 'scenegraph: a child is placed by its parent first (world = parent * local)',
    break: 'scenegraph-parent-order-swapped',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const mesh = addMesh(w, boxData());
      const child = w.node({ mesh, translation: [1, 0, 0], name: 'child' });
      const parent = w.node({ children: [child], translation: [10, 0, 0], rotation: [0, 0, 0.7071068, 0.7071068] }); // 90 degrees about z
      w.scene([parent]);
      const { graph } = await open(w.build());
      const m = graph.world.subarray(16 * child, 16 * child + 16);
      // (1,0,0) turned 90 degrees about z is (0,1,0); then moved by (10,0,0)
      ctx.near(m[12], 10, 1e-6, 'x');
      ctx.near(m[13], 1, 1e-6, 'y');
      ctx.near(m[14], 0, 1e-6, 'z');
      ctx.eq(graph.depth[child], 1, 'depth');
      ctx.eq(graph.mirrored[child], 0, 'not mirrored');
    },
  },
  {
    name: 'scenegraph: a node with a negative scale is mirrored, two negative scales are not',
    break: 'scenegraph-mirror-ignores-parent',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const mesh = addMesh(w, boxData());
      const a = w.node({ mesh, scale: [-1, 1, 1] });
      const b = w.node({ mesh, scale: [-1, -1, 1] });
      const inner = w.node({ mesh, scale: [-1, 1, 1] });
      const c = w.node({ children: [inner], scale: [-1, 1, 1] }); // mirrored twice: not mirrored
      w.scene([a, b, c]);
      const { graph } = await open(w.build());
      ctx.eq(graph.mirrored[a], 1, 'one negative scale');
      ctx.eq(graph.mirrored[b], 0, 'two negative scales');
      ctx.eq(graph.mirrored[inner], 0, 'mirrored in a mirrored parent');
      ctx.eq(graph.mirrored[c], 1, 'the mirrored parent');
    },
  },
  {
    name: 'stats: counts of nodes, triangles, vertices and instances, in total and per top-level group',
    break: 'stats-instances-miscount',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const box = addMesh(w, boxData()); // 8 vertices, 12 triangles
      const lone = addMesh(w, { positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), indices: new Uint16Array([0, 1, 2]), min: [0, 0, 0], max: [1, 1, 0] });
      const a1 = w.node({ mesh: box });
      const a2 = w.node({ mesh: box });
      const b1 = w.node({ mesh: lone });
      const unused = w.node({ mesh: lone }); // not in the scene
      const groupA = w.node({ name: 'A', children: [a1, a2] });
      const groupB = w.node({ name: 'B', children: [b1] });
      w.scene([groupA, groupB]);
      const { model, graph } = await open(w.build());
      const t = totals(model, graph);
      ctx.eq(t.nodes, 5, 'live nodes (the unused node is not counted)');
      ctx.eq(t.meshNodes, 3, 'mesh nodes');
      ctx.eq(t.triangles, 12 + 12 + 1, 'triangles, every use counted');
      ctx.eq(t.vertices, 8 + 8 + 3, 'vertices, every use counted');
      ctx.eq(t.instances, 2, 'nodes whose mesh is shared');
      ctx.eq(t.sharedMeshes, 1, 'shared meshes');
      const g = groupTotals(model, graph);
      ctx.eq(g.length, 2, 'top-level groups');
      ctx.eq(g[0].name, 'A');
      ctx.eq(g[0].triangles, 24, 'triangles in A');
      ctx.eq(g[0].instances, 2, 'instances in A');
      ctx.eq(g[1].triangles, 1, 'triangles in B');
      ctx.eq(g[1].children, 1, 'children of B');
      ctx.assert(unused >= 0);
    },
  },
  {
    name: 'scenegraph: names with a slash, brackets or a backslash are escaped in a key, so siblings x, x and x[0], and the root "a/b" against the child "b" of "a", all have different keys; other names keep theirs',
    break: 'nodekey-unescaped',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const mesh = addMesh(w, boxData());
      const x0 = w.node({ name: 'x', mesh });
      const x1 = w.node({ name: 'x', mesh });
      const xs = w.node({ name: 'x[0]', mesh });
      const slash = w.node({ name: 'a/b', mesh });
      const b = w.node({ name: 'b', mesh });
      const a = w.node({ name: 'a', children: [b] });
      const back = w.node({ name: 'p\\q', mesh });
      const close = w.node({ name: 'x]', mesh });
      const both = w.node({ name: 'x\\[0\\]', mesh }); // a name that already looks like an escaped key
      const plain = w.node({ name: 'Hall 2-A_b.c (1)', mesh });
      const inner = w.node({ name: 'in/ner[1]', mesh });
      const holder = w.node({ name: 'h[', children: [inner] });
      const unnamed = w.node({ mesh }); // position 10 among the roots
      const hashed = w.node({ name: '#10', mesh }); // named like the key of the node before it
      const hashInner = w.node({ name: 'k#1', mesh }); // a # that is not at the start stays
      const all = [x0, x1, xs, slash, a, back, close, both, plain, holder, unnamed, hashed, hashInner];
      w.scene(all);
      const { model } = await loadGlb(w.build());
      const graph = buildGraph(model);
      const key = (i) => nodeKey(model, graph, i);
      ctx.eq(key(x0), 'x[0]', 'the first sibling called x');
      ctx.eq(key(x1), 'x[1]', 'the second');
      ctx.eq(key(xs), 'x\\[0\\]', 'the sibling called x[0]: its brackets are escaped');
      ctx.eq(key(slash), 'a\\/b', 'a root called a/b: its slash is escaped');
      ctx.eq(key(b), 'a/b', 'the child b of the root a: a real separator');
      ctx.eq(key(back), 'p\\\\q', 'a backslash is escaped');
      ctx.eq(key(close), 'x\\]', 'a closing bracket is escaped');
      ctx.eq(key(both), 'x\\\\\\[0\\\\\\]', 'a name that already has backslashes and brackets');
      ctx.eq(key(plain), 'Hall 2-A_b.c (1)', 'a name without those characters is as it was');
      ctx.eq(key(inner), 'h\\[/in\\/ner\\[1\\]', 'escaped names below an escaped name');
      ctx.eq(key(unnamed), '#10', 'an unnamed root: its position');
      ctx.eq(key(hashed), '\\#10', 'a root named #10: its leading # is escaped, so it is not the unnamed one');
      ctx.eq(key(hashInner), 'k#1', 'a # inside a name stays');
      const keys = [x0, x1, xs, slash, a, b, back, close, both, plain, holder, inner, unnamed, hashed, hashInner].map(key);
      ctx.eq(new Set(keys).size, keys.length, 'every node has a key of its own');
    },
  },
];
