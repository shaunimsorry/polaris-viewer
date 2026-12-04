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

// Wire mode. A shader module is the sections `types`, `frame`, `shade`, `pool`, `pull`, `bindings` and `vertex` of
// src/core/wgsl/scene.wgsl, then src/core/wgsl/edges.wgsl (wireBary, wireEdge, wireInk), then this file. The draws are Flat's:
// one drawIndirect per raster bucket, instance i is the work item lists[bucket.x + i], 3 * CLUSTER_TRIS vertices each.
// The fill is the background colour (hidden-line: only the edges of the faces that are seen) or, with OVER_FLAT, Flat's
// own shading; the edges are drawn over it. Both write the depth of the fill, so what lies behind a face is hidden.

override OVER_FLAT: bool = false;

struct WireParams {
  fill: vec4f,   // rgb: the colour the clear leaves behind, as written to the target (the fill of hidden-line)
  width: vec4f,  // x: the width of a line in pixels
}

@group(2) @binding(0) var<storage, read> lists: array<u32>;
@group(2) @binding(1) var<uniform> bucket: vec4u; // x: first entry of this bucket's list
@group(2) @binding(2) var<uniform> wire: WireParams;

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) rel: vec3f,
  @location(1) @interpolate(flat) colour: vec3f,
  @location(2) bary: vec3f,
}

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  let cv = clusterVertex(lists[bucket.x + ii], vi);
  var o: VOut;
  o.bary = wireBary(vi);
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
  let e = wireEdge(i.bary, wire.width.x);
  var fill = wire.fill.rgb; // the background, as the clear leaves it (already output-encoded)
  if (OVER_FLAT) { fill = shadeFlat(i.rel, i.colour); }
  return vec4f(mix(fill, wireInk(fill), e), 1.0); // the one ink rule of edges.wgsl, in both variants
}
