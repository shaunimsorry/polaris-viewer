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

// The depth-only pass of the sun's shadow maps (view modes design, section 3.4). A shader module is the sections `types`, `frame`, `pool`, `pull`,
// `bindings` and `vertex` of src/core/wgsl/scene.wgsl followed by this file; the vertex is pulled by the same `clusterVertex` as the picture's (a hidden
// node is skipped there), so a hidden caster casts nothing. The frame uniform is the cascade's own (a made Culler's: `vp` is the orthographic matrix of
// the sun's view, src/render/lit/sunview.js; `eyeHi` and `eyeLo` the light's eye), and the lists are the ones that Culler wrote for the map.
// Depth only: no fragment stage; the pipeline does no face culling (a single-sided wall must not leak light on its back), so one pipeline serves the
// three raster buckets of the cull and `shadows.js` draws each bucket with it. One drawIndirect per bucket: instance i is the work item
// lists[bucket.x + i], and each instance has 3 * CLUSTER_TRIS vertices.

@group(2) @binding(0) var<storage, read> lists: array<u32>;
@group(2) @binding(1) var<uniform> bucket: vec4u; // x: first entry of this bucket's list

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> @builtin(position) vec4f {
  let cv = clusterVertex(lists[bucket.x + ii], vi);
  if (!cv.ok) { return vec4f(2.0, 2.0, 2.0, 1.0); } // outside the clip volume: the triangle is dropped
  return frame.vp * vec4f(cv.rel, 1.0);
}
