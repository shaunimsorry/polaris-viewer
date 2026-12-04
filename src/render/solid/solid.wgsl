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

// Solid mode (view modes design, sections 1.1 and 3.1). A shader module is the sections `types`, `frame`, `shade`, `pool`,
// `pull`, `bindings`, `attrs` and `vertex` of src/core/wgsl/scene.wgsl, then src/core/wgsl/edges.wgsl (wireBary, wireEdge, wireInk),
// then this file. The draws are Flat's: one drawIndirect per raster bucket, instance i is the work item lists[bucket.x + i],
// 3 * CLUSTER_TRIS vertices each.
//
// The normal: where the primitive has NORMAL, the world normal of each vertex (`worldNormal`: inverse transpose of the node's matrix,
// the sign of a mirror kept), interpolated and renormalised per pixel, turned to face the viewer on a double-sided face. Where it has
// none (or the interpolated normal has no length) the colour is `shadeFlat`'s own, so a file without normals looks the same in Flat and
// Solid to the bit. The light is Flat's: one sun and a uniform sky term from the frame uniform, then `outputTransform`.
// The wire overlay is `wireEdge` / `wireInk` of edges.wgsl mixed into the output-encoded colour. The lines that end in `// @wire` are the
// overlay's (its uniform, the barycentric corner that is one more interpolant): the renderer keeps them in the module of the overlay's
// pipelines and strips them from the other, so that the interpolants cost nothing while the overlay is off (measured on the built-in
// GPU, where the vertex stage is the limit: brief 31).

override DOUBLE: bool = false; // the pipeline of the double-sided bucket (no culling, front faces are the counter-clockwise ones)
override INDEXED: bool = false; // vertex reuse: one instance whose vertex index is the culler's index stream entry (work item vi / DRAW_SLOTS, canonical slot vi % DRAW_SLOTS); the overlay's pipelines are never indexed (wireBary(vi) needs the corner)

struct SolidParams {   // @wire
  wire: vec4f, // x: the width of a line in pixels   // @wire
}   // @wire

@group(2) @binding(0) var<storage, read> lists: array<u32>;
@group(2) @binding(1) var<uniform> bucket: vec4u; // x: first entry of this bucket's list
@group(2) @binding(2) var<uniform> solid: SolidParams;   // @wire

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) rel: vec3f,
  @location(1) @interpolate(flat) colour: vec3f,
  @location(2) @interpolate(perspective, centroid) wn: vec3f,   // the world normal of the vertex, turned for the double-sided bucket (see `vs`); zero when the primitive has no NORMAL; at the centroid, so that an MSAA edge pixel is not extrapolated (`rel` and `bary` stay at the pixel centre: edges.wgsl rule 3)
  @location(3) bary: vec3f,   // @wire
}

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  var wi = 0u;
  var slot = vi;
  if (INDEXED) { wi = vi / DRAW_SLOTS; slot = vi % DRAW_SLOTS; } else { wi = lists[bucket.x + ii]; }
  let cv = clusterVertex(wi, slot);
  var o: VOut;
  o.bary = wireBary(vi);   // @wire
  if (!cv.ok) {
    o.pos = vec4f(2.0, 2.0, 2.0, 1.0); // outside the clip volume: the triangle is dropped
    o.rel = vec3f(0.0);
    o.colour = vec3f(0.0);
    o.wn = vec3f(0.0);
    return o;
  }
  o.pos = frame.vp * vec4f(cv.rel, 1.0);
  o.rel = cv.rel;
  o.colour = cv.colour;
  o.wn = vec3f(0.0); // no NORMAL: nothing is fetched, the fragment lights it with Flat's normal
  let p = prims[cv.prim];
  let row = attrRow(p, SEM_NORMAL, 0u);
  if (row != NO_ROW) {
    let nd = nodes[cv.node];
    o.wn = worldNormal(nd, fetchAttrRow(p, row, cv.vertex).xyz);
    // the double-sided bucket takes counter-clockwise for the front, so the front of a mirrored node (clockwise on the screen) reads as the back
    // there: the normal is turned here, and `front_facing` in `fs` then turns it back where it is the back
    if (DOUBLE && (nd.flags & NODE_MIRRORED) != 0u) { o.wn = -o.wn; }
  }
  return o;
}

/** Flat's light (one sun, a uniform sky term, the output transform) for a unit normal `n`. */
fn lightN(n: vec3f, base: vec3f) -> vec3f {
  let sun = frame.sun.w * max(dot(n, frame.sun.xyz), 0.0);
  let sky = frame.sky.w * frame.sky.xyz * (0.5 + 0.5 * n.y);
  let radiance = base / PI * (vec3f(sun) + sky);
  return outputTransform(radiance, frame.look.x);
}

@fragment
fn fs(i: VOut, @builtin(front_facing) front: bool) -> @location(0) vec4f {
  // Flat's normal (the derivatives are taken in uniform control flow, so always): what a primitive without NORMAL is lit with
  var n = cross(dpdx(i.rel), dpdy(i.rel));
  let len = length(n);
  if (len > 0.0) { n = n / len; } else { n = vec3f(0.0, 1.0, 0.0); }
  if (dot(n, i.rel) > 0.0) { n = -n; }
  let len2 = dot(i.wn, i.wn);
  if (len2 > 1e-12) { // the stored normal, interpolated, a unit vector again, turned to face the viewer on the back of a double-sided face
    n = i.wn * inverseSqrt(len2);
    if (!front) { n = -n; }
  }
  var col = lightN(n, i.colour);
  let e = wireEdge(i.bary, solid.wire.x);   // @wire: in uniform control flow, like every line of the overlay
  col = mix(col, wireInk(col), e);   // @wire: in output-encoded colour, the one ink rule of edges.wgsl
  return vec4f(col, 1.0);
}
