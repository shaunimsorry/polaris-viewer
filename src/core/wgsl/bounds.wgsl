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

// Cluster bounds: one thread per cluster takes the box of the cluster's positions (local
// space, from the pool) and writes it into the cluster table. Run once after upload, and for
// new clusters after an edit. A shader module is: the `types`, `pool` and `pull` sections of
// scene.wgsl (see composeShader in src/core/scene.js), then this file.

@group(0) @binding(5) var<storage, read> prims: array<Prim>;
@group(1) @binding(0) var<storage, read_write> clusters: array<Cluster>;
// x: first cluster, y: number of clusters, z: triangles to leave out at the end of each cluster (0 in production),
// w: for `canonical` only, the dispatch width (bits 0..15, workgroups per row) and planted-break bits (see clusters.js)
@group(1) @binding(1) var<uniform> range: vec4u;

@compute @workgroup_size(64)
fn bounds(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x + g.y * 65535u * 64u;
  if (i >= range.y) { return; }
  let ci = range.x + i;
  let c = clusters[ci];
  let p = prims[c.prim];
  let tris = select(c.tri - range.z, 0u, c.tri < range.z);
  var mn = vec3f(3.0e38);
  var mx = vec3f(-3.0e38);
  for (var k = 0u; k < tris * 3u; k++) {
    let v = fetchPosition(p, indexAt(p, c.first + k));
    mn = min(mn, v);
    mx = max(mx, v);
  }
  clusters[ci].mn = mn;
  clusters[ci].mx = mx;
}

// Canonical slots (vertex reuse, team/notes/vertex-reuse-design.md section 2.1). A cluster draws CANON_SLOTS = 384 vertex
// slots, three per triangle. For every slot this pass writes the number of the first slot of the same cluster that has the
// same vertex (the same index value): the slot itself when no earlier slot has it. Every slot past the cluster's triangles
// gets one dead slot, 3 * tri, which `clusterVertex` clips (slot / 3 >= tri). Two u16 to a word, 192 words per cluster, at the
// cluster's own slot number. One workgroup of 128 threads per cluster (3 slots each), the vertex numbers hashed in workgroup
// memory: open addressing, `atomicCompareExchangeWeak` to claim a place and `atomicMin` for the first slot.
// Bits of range.w beyond the width, for planted breaks only: 16 the 2D dispatch is read as 1D, 17 the last slot is kept instead
// of the first, 18 the dead slots point at slot 0, which is a real vertex.
@group(1) @binding(2) var<storage, read_write> canon: array<u32>;

const CANON_SLOTS: u32 = 3u * CLUSTER_TRIS;
const CANON_EMPTY: u32 = 0xffffffffu;
var<workgroup> hashKey: array<atomic<u32>, 1024>;
var<workgroup> hashSlot: array<atomic<u32>, 1024>;
var<workgroup> canonOf: array<u32, CANON_SLOTS>;

fn hashPlace(key: u32) -> u32 { return (key * 0x9e3779b1u) >> 22u; }

@compute @workgroup_size(128)
fn canonical(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  var ci = wg.x + wg.y * max(range.w & 0xffffu, 1u);
  if ((range.w & 0x10000u) != 0u) { ci = wg.x; }
  if (ci >= range.y) { return; }
  let last = (range.w & 0x20000u) != 0u;
  let c = range.x + ci;
  for (var i = li; i < 1024u; i += 128u) { atomicStore(&hashKey[i], CANON_EMPTY); atomicStore(&hashSlot[i], CANON_EMPTY); }
  let cl = clusters[c];
  let p = prims[cl.prim];
  let n = cl.tri * 3u;
  var keys: array<u32, 3>;
  for (var h = 0u; h < 3u; h++) {
    var k = CANON_EMPTY;
    if (li * 3u + h < n) { k = min(indexAt(p, cl.first + li * 3u + h), CANON_EMPTY - 1u); }
    keys[h] = k;
  }
  workgroupBarrier();
  for (var h = 0u; h < 3u; h++) {
    let k = keys[h];
    if (k == CANON_EMPTY) { continue; }
    let s = li * 3u + h;
    var at = hashPlace(k);
    loop {
      let r = atomicCompareExchangeWeak(&hashKey[at], CANON_EMPTY, k);
      if (r.exchanged || r.old_value == k) { atomicMin(&hashSlot[at], select(s, ~s, last)); break; }
      if (r.old_value != CANON_EMPTY) { at = (at + 1u) & 1023u; } // a place taken by another key: the next one (a failure with the place still empty is retried)
    }
  }
  workgroupBarrier();
  for (var h = 0u; h < 3u; h++) {
    let k = keys[h];
    var cs = select(n, 0u, (range.w & 0x40000u) != 0u);
    if (k != CANON_EMPTY) {
      var at = hashPlace(k);
      loop {
        if (atomicLoad(&hashKey[at]) == k) { let v = atomicLoad(&hashSlot[at]); cs = select(v, ~v, last); break; }
        at = (at + 1u) & 1023u;
      }
    }
    canonOf[li * 3u + h] = cs;
  }
  workgroupBarrier();
  for (var t = li; t < CANON_SLOTS / 2u; t += 128u) {
    canon[c * (CANON_SLOTS / 2u) + t] = canonOf[2u * t] | (canonOf[2u * t + 1u] << 16u);
  }
}
