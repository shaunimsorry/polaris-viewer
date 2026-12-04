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

// Renderer 1, forward flat shading. A shader module is the sections `types`, `frame`,
// `shade`, `pool`, `pull`, `bindings` and `vertex` of src/core/wgsl/scene.wgsl, then this
// file. One drawIndirect per raster bucket draws the cull's list for that bucket: instance i
// is the work item lists[bucket.x + i], and each instance has 3 * CLUSTER_TRIS vertices.
// An indexed draw (vertex reuse, `INDEXED`, a pipeline constant: the renderer compiles a second set of pipelines for it) is one instance whose
// vertex index is the culler's index stream entry: the work item is vi / DRAW_SLOTS and the slot (the cluster's canonical slot) vi % DRAW_SLOTS.
// An output depends on the work item and the vertex only, never on the slot: a vertex is shared by several triangles.

override INDEXED: bool = false;

@group(2) @binding(0) var<storage, read> lists: array<u32>;
@group(2) @binding(1) var<uniform> bucket: vec4u; // x: first entry of this bucket's list

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) rel: vec3f,
  @location(1) @interpolate(flat) colour: vec3f,
}

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  var wi = 0u;
  var slot = vi;
  if (INDEXED) { wi = vi / DRAW_SLOTS; slot = vi % DRAW_SLOTS; } else { wi = lists[bucket.x + ii]; }
  let cv = clusterVertex(wi, slot);
  var o: VOut;
  if (!cv.ok) {
    o.pos = vec4f(2.0, 2.0, 2.0, 1.0); // outside the clip volume: the triangle is dropped
    o.rel = vec3f(0.0);
    o.colour = vec3f(0.0);
    return o;
  }
  o.pos = frame.vp * vec4f(cv.rel, 1.0);
  o.rel = cv.rel;
  o.colour = cv.colour;
  return o;
}

@fragment
fn fs(i: VOut) -> @location(0) vec4f {
  return vec4f(shadeFlat(i.rel, i.colour), 1.0);
}
