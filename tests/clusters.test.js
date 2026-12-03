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

// Clusters: the ranges of 128 triangles per primitive, and their bounds computed on the GPU.

import { makeFrame, openBytes, readBuffer } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { readAccessorFloat, readAccessor } from '../src/core/gltf.js';

const TRI_COUNTS = [1, 127, 128, 129, 256, 300];

function rng(seed) {
  let s = seed >>> 0;
  return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296 * 10 - 5; };
}

/** One primitive per triangle count, each triangle somewhere else (so the last triangle matters), and one instanced. */
function fileWithClusters() {
  const w = new GlbWriter();
  const r = rng(3);
  const nodes = [];
  const meshes = [];
  for (const tris of TRI_COUNTS) {
    const p = new Float32Array(tris * 9);
    for (let i = 0; i < p.length; i++) p[i] = r();
    const idx = new Uint16Array(tris * 3);
    for (let i = 0; i < idx.length; i++) idx[i] = i;
    const pos = w.accessor(p, 'VEC3');
    const ind = w.accessor(idx, 'SCALAR');
    meshes.push(w.mesh([{ attributes: { POSITION: pos }, indices: ind }]));
  }
  meshes.forEach((m, i) => nodes.push(w.node({ mesh: m, translation: [i * 20, 0, 0] })));
  nodes.push(w.node({ mesh: meshes[3], translation: [0, 20, 0] })); // the 129-triangle mesh twice
  w.scene(nodes);
  return w.build();
}

async function load(ctx) {
  const env = await makeFrame(ctx);
  const opened = await openBytes(env.frame, fileWithClusters());
  return { env, ...opened };
}

const words = (buf) => new Uint32Array(buf);

export const tests = [
  {
    name: 'clusters: every primitive is cut into runs of 128 triangles, and each item gets a work item per cluster',
    break: 'clusters-range-floor',
    rule: async (ctx) => {
      const { env, info, model } = await load(ctx);
      try {
        const T = env.frame.scene.tables;
        const expectClusters = TRI_COUNTS.reduce((n, t) => n + Math.ceil(t / 128), 0);
        ctx.eq(info.clusters, expectClusters, 'clusters in the table');
        const cl = words(await readBuffer(env.device, T.clusters.buffer, (info.firstCluster + info.clusters) * 48));
        const wk = words(await readBuffer(env.device, T.work.buffer, (info.firstWork + info.work) * 8));
        const pr = words(await readBuffer(env.device, T.prims.buffer, T.prims.capacity * 32));
        let at = info.firstCluster;
        const firstOfPrim = [];
        TRI_COUNTS.forEach((tris, k) => {
          firstOfPrim.push(at);
          const n = Math.ceil(tris / 128);
          let sum = 0;
          for (let j = 0; j < n; j++, at++) {
            ctx.eq(cl[at * 12 + 3], j * 128 * 3, `mesh ${k} cluster ${j}: first index number`);
            const tri = cl[at * 12 + 7];
            ctx.eq(tri, Math.min(128, tris - j * 128), `mesh ${k} cluster ${j}: triangles`);
            sum += tri;
            ctx.eq(pr[cl[at * 12 + 8] * 8 + 4], tris * 3, `mesh ${k} cluster ${j}: the primitive's index count`);
          }
          ctx.eq(sum, tris, `mesh ${k}: triangles over its clusters`);
        });
        // work items: item i draws every cluster of its primitive; the 129-triangle mesh is used twice
        const expectWork = TRI_COUNTS.reduce((n, t) => n + Math.ceil(t / 128), 0) + 2;
        ctx.eq(info.work, expectWork, 'work items');
        const seen = new Map();
        for (let i = 0; i < info.work; i++) {
          const key = wk[(info.firstWork + i) * 2];
          seen.set(key, (seen.get(key) || 0) + 1);
        }
        ctx.eq(seen.get(firstOfPrim[3]), 2, 'the first cluster of the instanced mesh has two work items');
        ctx.eq(seen.get(firstOfPrim[3] + 1), 2, 'the second cluster of the instanced mesh has two work items');
        ctx.eq(model.nodes.length, TRI_COUNTS.length + 1, 'nodes in the file');
      } finally { env.done(); }
    },
  },
  {
    name: 'clusters: the GPU bounds equal the box of the cluster\'s triangles, last triangle included',
    break: 'clusters-bounds-short',
    rule: async (ctx) => {
      const { env, info, model, bin } = await load(ctx);
      try {
        const T = env.frame.scene.tables;
        const cl = await readBuffer(env.device, T.clusters.buffer, (info.firstCluster + info.clusters) * 48);
        const u = words(cl);
        const f = new Float32Array(cl);
        let at = info.firstCluster;
        model.meshes.forEach((mesh, m) => {
          if (m >= TRI_COUNTS.length) return;
          const p = mesh.primitives[0];
          const pos = readAccessorFloat(model, p.attributes.POSITION, bin);
          const idx = readAccessor(model, p.indices, bin);
          for (let j = 0; j < Math.ceil(TRI_COUNTS[m] / 128); j++, at++) {
            const first = j * 384;
            const n = u[at * 12 + 7] * 3;
            const mn = [Infinity, Infinity, Infinity];
            const mx = [-Infinity, -Infinity, -Infinity];
            for (let k = 0; k < n; k++) {
              for (let c = 0; c < 3; c++) {
                const v = pos[idx[first + k] * 3 + c];
                mn[c] = Math.min(mn[c], v);
                mx[c] = Math.max(mx[c], v);
              }
            }
            for (let c = 0; c < 3; c++) {
              ctx.eq(f[at * 12 + c], mn[c], `mesh ${m} cluster ${j}: min[${c}]`);
              ctx.eq(f[at * 12 + 4 + c], mx[c], `mesh ${m} cluster ${j}: max[${c}]`);
            }
          }
        });
      } finally { env.done(); }
    },
  },
];
