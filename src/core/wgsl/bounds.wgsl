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
// x: first cluster, y: number of clusters, z: triangles to leave out at the end of each cluster (0 in production)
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
