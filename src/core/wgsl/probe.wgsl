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

// The id and depth pass of the core (architecture note, sections 9 and 13): the work items the cull
// listed are drawn into a small target that holds, per texel, the work item and the triangle inside its
// cluster (both plus one, so 0 means nothing was drawn) and the depth. The work item gives the item and so
// the node by a table lookup at read time. The ground probe looks straight down with it; the picker
// (src/core/pick.js) uses the same pass with a one-texel view. A shader module is the sections `types`, `frame`, `pool`,
// `pull`, `bindings` and `vertex` of scene.wgsl followed by this file; the vertex is pulled by the same
// `clusterVertex` as the picture's. One drawIndirect per raster bucket: instance i
// is the work item lists[bucket.x + i], and each instance has 3 * CLUSTER_TRIS vertices.
//
// frame.info.w bits 29 and 30 are planted breaks (src/core/cull.js): the hidden flags are not looked at
// (the check is in `clusterVertex`), the id is not written.

@group(2) @binding(0) var<storage, read> lists: array<u32>;
@group(2) @binding(1) var<uniform> bucket: vec4u; // x: first entry of this bucket's list

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) @interpolate(flat) id: vec2u,
}

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  var o: VOut;
  o.pos = vec4f(2.0, 2.0, 2.0, 1.0); // outside the clip volume: the triangle is dropped
  o.id = vec2u(0u);
  let workIndex = lists[bucket.x + ii];
  let cv = clusterVertex(workIndex, vi); // the same vertex pull as the picture (a hidden node is skipped there)
  if (!cv.ok) { return o; }
  o.pos = frame.vp * vec4f(cv.rel, 1.0);
  // the work item and the triangle in its cluster, both plus one; bit 30: planted break
  o.id = select(vec2u(workIndex + 1u, vi / 3u + 1u), vec2u(0u), (frame.info.w & (1u << 30u)) != 0u);
  return o;
}

@fragment
fn fs(i: VOut) -> @location(0) vec2u {
  return i.id;
}
